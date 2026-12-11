#pragma once

// Primal-dual interior-point solver for the engine's Model (the same input
// the ADMM engine takes): Nesterov-Todd scaling, Mehrotra predictor-
// corrector, in the CVXOPT coneqp form (P = 0). Cones: nonnegative scalars,
// zero cones (equality rows) and PSD blocks.
//
//   min c^T x + c0   s.t.   A x = b,   s_k = C_k + L_k(x) in K_k.
//
// Where it differs from a general-purpose IPM (MOSEK, Clarabel):
//  - Schur complement assembly exploits the coefficient sparsity of each
//    PSD block. Variable i touches a few entries of block k, so
//    H_ij += tr(A_i M A_j M) costs O(nnz_i * d^2 + nnz_i * nnz_j) instead of
//    O(d^3 + d^2).
//  - All structure (per-block variable lists, entry lists, H pattern) is
//    built once in setup(). solve() allocates nothing large, so MPC loops
//    and extra rows (learned route cuts) reuse it.
//  - The KKT system is solved by a regularized Schur complement on the
//    equalities with iterative refinement. It is dense, meant for the small
//    subproblems of the planners (tens to a few hundred variables).
//
// Extra rows (route cuts) are scalar cones added with set_extra_rows().

#include <continuous/plan_clock.hpp>
#include <continuous/engine/engine.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#ifdef TINYSDP_ACCELERATE
extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda, double* b, const int* ldb, int* info);
}
#endif

#include <continuous/engine/reusable_ldlt.hpp>
#include <continuous/engine/arrow_ldlt.hpp>

namespace tinysdp::continuous::engine {

// Global solver configuration, one switch for every IPM solve of every robot (the drone's
// engine_closed_loop incl. its adaptive / hybrid paths, ipm_server for all requests, the arm):
//   TINYSDP_IPM_MODE=baseline (or unset)  the solver as before (checks off, standard start);
//   TINYSDP_IPM_MODE=A                    Stage A: infeasibility checks in the standard solve;
//   TINYSDP_IPM_MODE=B                    Stage B: Stage A + start with the warm-started embedding.
// It sets the defaults of IpmSettings below (infeasibility_checks, start_hsde), so every Ipm set up
// with default settings follows it; per-request options (ipm_server infeas / hsde0) can only add to
// it. The remaining Stage A / B settings keep their defaults (the values the stages were measured
// with: cert_confirm 2, no suspect refine2, blend 0.9, refinement 2, interior backtracking).
// Read once per process; any other value aborts.
// Default (unset) = baseline: the configuration selected for both robots in SELECTION.md (rev. 2,
// 2026-10-06); A and B stay selectable for ablations. To make another stage the default, change the
// return value for v.empty() below (A: 1, B: 2) and keep "baseline" mapping to 0.
inline int ipm_mode() {
    static const int mode = [] {
        const char* e = std::getenv("TINYSDP_IPM_MODE");
        const std::string v = e ? e : "";
        if (v.empty() || v == "baseline") return 0;
        if (v == "A") return 1;
        if (v == "B") return 2;
        std::fprintf(stderr, "TINYSDP_IPM_MODE must be baseline, A or B (got '%s')\n", v.c_str());
        std::abort();
    }();
    return mode;
}
inline const char* ipm_mode_name() { static const char* names[] = {"baseline", "A", "B"}; return names[ipm_mode()]; }

struct IpmSettings {
    bool verbose = false;
    bool profile = false;  // E1 diagnostic accounting only; off by default
    bool reuse_structure = false;  // E1: cache identical symbolic traversal; arithmetic and iterates unchanged
    bool arrow = false;  // E1b: explicit arm local-block / shared Schur elimination, off by default
    double feastol = 1e-7;
    double dual_feastol = 1e-6;
    bool equilibrate = false;  // Ruiz equilibration (off: refinement + best iterate handle the arm; it hurt pushing warm starts)
    double equilibrate_spread = 1e8;
    double abstol = 1e-7;
    double reltol = 1e-6;
    int max_iterations = 60;
    double step = 0.99;
    double regularization = 1e-10;
    int refinement = 0;
    // Homogeneous self-dual fallback: if the (warm-started) standard solve fails, re-solve
    // cold with the homogeneous self-dual embedding, which either converges or returns an
    // infeasibility certificate. The common path is unchanged.
    bool hsde_fallback = true;
    // Infeasibility detection in the standard (tau = 1) solve, per request and off by default
    // (off: the arithmetic path is the one above, bit for bit). On: the certificate tests run on
    // every live iterate (guarded: consecutive passes, an absolute floor, and a re-check on the
    // projected, unscaled certificate before declaring, including the scale-free radius test below),
    // and a diverging iterate whose certificate ratio keeps falling may run past the 15-iteration
    // stall exit to finish the certificate (cap 30). Without a certificate the solve returns exactly
    // what it returns with the checks off: the state at the stall exit is kept and restored, so
    // feasible solves are untouched by construction (only a certificate changes an answer).
    bool infeasibility_checks = ipm_mode() >= 1;  // TINYSDP_IPM_MODE A or B
    int cert_confirm = 2;               // consecutive passing iterates required
    bool ray_hold = true;               // ray signal holds the stall exit (env IPM_NO_RAY_HOLD: off)
    // Radius test (scale-free). A projected primal certificate (y, z) with residual r = A^T y - L^* z
    // and value d > 0 proves that no feasible x has ||x|| < d / ||r|| (Farkas: d <= ||x|| ||r|| for
    // every feasible x); a dual certificate x proves the same for the dual feasible (y, z). Declare
    // only when that radius exceeds cert_radius x the largest iterate norm seen in the solve (the
    // warm start included). Invariant to scaling the cost, the data b / C, or the solution, unlike
    // the relative test (which alone declares feasible problems with |p*| >~ 1e7 infeasible).
    double cert_radius = 100;
    bool suspect_hsde_refine2 = false;  // embedding entered on suspicion of infeasibility: refinement 2 (escalates to 4)
    // Stage B, per request and off by default: start with the self-dual embedding (it solves or
    // certifies in one run), warm-started from the previous solution blended with the cold point,
    // refinement 2 (escalating), and the guarded certificate tests. Unsettled (no convergence, no certificate): the standard solve and its fallbacks follow.
    bool start_hsde = ipm_mode() == 2;  // TINYSDP_IPM_MODE B
    double hsde_warm_blend = 0.9;     // lambda: (x, s, z)0 = lambda warm + (1 - lambda) cold (0: cold)
    bool hsde_first_refine2 = true;   // false: refinement 4 as the fallback embedding
    int hsde_first_refine = 2;        // starting refinement level (escalates one level per failed KKT residual check, up to 4)
    // true: step 0.99 x step-to-boundary without the interior backtracking (the outline's choice); measured
    // slower on the pushing set (feasible hard 7.99 vs 7.41 ms, infeasible 6.17 vs 5.96 ms median), so off.
    bool hsde_first_std_step = false;
};

struct IpmInfo {
    double t_scaling = 0, t_factor = 0, t_kkt = 0, t_step = 0;  // ms per phase
    bool converged = false;
    // Separate caller interruption and nominal-tolerance convergence from the
    // existing native status, which may also accept a relaxed best iterate.
    bool stopped = false;
    bool strict_converged = false;
    int iterations = 0;
    double objective = 0, pres = 0, dres = 0, gap = 0;
    double rel_gap = 0;  // |pcost - dcost| / max(1, |pcost|) at the returned iterate
    std::string status;
    bool primal_infeasible = false, dual_infeasible = false;  // certificates from the self-dual embedding
    // Infeasibility checks only (IpmSettings::infeasibility_checks): certificates rejected by the
    // projected re-check, and the smallest certificate ratio rho / ptol seen (how close a feasible
    // solve came to a certificate; 1 = would pass the relative test).
    int cert_rejects = 0;
    int radius_rejects = 0;  // of those, rejected by the radius test
    double min_cert_ratio = 1e300;
    int held_iterations = 0;  // iterations run past the stall exit and discarded (no certificate)
    std::string exit_path;  // std-cert | ray-cert | stall15 | held+stall15 (checks on)
};

class Ipm {
public:
    // x is in the caller's physical variable scaling (HSDE x/tau included).
    // The residuals and strict_converged flag describe this exact iterate.
    // A true result stops an unconverged solve, preserves x(), and bypasses
    // HSDE fallback. Empty callbacks leave the native algorithm unchanged.
    using IterateCallback = std::function<bool(const Eigen::VectorXd&, const IpmInfo&, bool hsde)>;
    void set_iteration_callback(IterateCallback callback) { iteration_callback_ = std::move(callback); }
    // Diagnostic only (off unless set): per-iterate eigen-check of one PSD block, computed just before the iteration
    // callback. x-based = C_k + L_k(x/tau) (what a decoded iterate implies); slack-based = S_k/tau (the IPM's interior
    // slack). Schur = trailing block minus the coupling through the leading d0 x d0 block (W - Y^T Y for the moment block).
    struct BlockDiagnostic {
        double lmin_x = 0, lmin_s = 0, schur_trace_x = 0, schur_lmin_x = 0, schur_lmax_x = 0, schur_trace_s = 0, schur_lmin_s = 0;
        int dimension = 0;
    };
    void set_block_diagnostic(int block, int leading) { diag_block_ = block; diag_leading_ = leading; }
    const BlockDiagnostic& block_diagnostic() const { return diag_; }
    int block_dimension(int k) const { return k >= 0 && k < static_cast<int>(blocks_.size()) ? blocks_[k].d : -1; }
    // Per request (a persistent solver serves hard and soft attempts alike).
    void set_infeasibility_checks(bool on) { settings_.infeasibility_checks = on; }
    // Termination tolerances (ipm_server request option tol8; nothing else calls this).
    void set_tolerances(double feas, double dual_feas, double abs_gap, double rel_gap) {
        settings_.feastol = feas; settings_.dual_feastol = dual_feas; settings_.abstol = abs_gap; settings_.reltol = rel_gap;
    }
    void set_start_hsde(bool on) { settings_.start_hsde = on; }
    void set_start_hsde_options(double blend, bool refine2, bool std_step, int refine_level = 2) {
        settings_.hsde_warm_blend = blend; settings_.hsde_first_refine2 = refine2; settings_.hsde_first_std_step = std_step;
        settings_.hsde_first_refine = refine_level;
    }
    bool start_hsde_active() const {
        return (settings_.start_hsde || std::getenv("IPM_HSDE_FIRST_FORCE")) && !std::getenv("IPM_NO_HSDE_FIRST");
    }
    void set_infeasibility_options(int cert_confirm, bool suspect_hsde_refine2) {
        settings_.cert_confirm = cert_confirm; settings_.suspect_hsde_refine2 = suspect_hsde_refine2;
    }
    bool infeasibility_checks_active() const {
        return (settings_.infeasibility_checks || std::getenv("IPM_INFEAS_CHECK_FORCE")) && !std::getenv("IPM_NO_INFEAS_CHECK");
    }
    bool setup(const Model<double>& m, const IpmSettings& s = {}) {
        profile_symbolic_ms_ = 0; profile_factor_ms_ = 0; profile_factorizations_ = 0;
        arrow_factorizations_ = arrow_fallbacks_ = arrow_dense_factors_ = 0; arrow_fallback_reasons_.clear();
        const bool keep_pattern = s.reuse_structure && pattern_ready_ && extra_.empty() && s.arrow == settings_.arrow;
        const auto old_signature = signature_;
        settings_ = s;
        n_ = m.num_variables;
        c_ = Eigen::Map<const Eigen::VectorXd>(m.objective.data(), n_);
        c0_ = m.objective_constant;
        // Equalities: Aeq (dense or sparse) + zero cones.
        std::vector<std::map<int, double>> rows;
        std::vector<double> rhs;
        if (!m.Aeq.empty()) {
            for (int r = 0; r < m.num_equalities; ++r) {
                std::map<int, double> row;
                for (int j = 0; j < n_; ++j) if (m.Aeq[std::size_t(r) * n_ + j] != 0) row[j] = m.Aeq[std::size_t(r) * n_ + j];
                rows.push_back(row); rhs.push_back(m.beq[r]);
            }
        } else if (m.num_equalities) {
            rows.resize(m.num_equalities);
            for (const auto& e : m.aeq_entries) rows[e.row][e.col] += e.value;
            rhs.assign(m.beq.begin(), m.beq.end());
        }
        scalars_.clear(); blocks_.clear(); soc_rows_.clear(); socs_.clear();
        std::size_t off = 0;
        for (const auto& cone : m.cones) {
            const int d = cone.dimension;
            if (d == 1) {
                std::map<int, double> row;
                for (int e = cone.begin; e < cone.end; ++e) row[m.entries[e].variable] += m.entries[e].value;
                if (cone.zero) { rows.push_back(row); rhs.push_back(-m.constants[off]); }
                else {
                    Scalar sc; sc.constant = m.constants[off];
                    for (const auto& [v, w] : row) if (w != 0) sc.terms.push_back({v, w});
                    scalars_.push_back(sc);
                }
            } else if (auto soc = as_soc(m, cone, off); !soc.empty()) {
                // 2x2 PSD blocks and epigraphs [a b^T; b I] are second-order cones.
                socs_.push_back({static_cast<int>(soc_rows_.size()), static_cast<int>(soc.size())});
                for (auto& r : soc) soc_rows_.push_back(std::move(r));
            } else {
                Block b; b.d = d;
                b.C = Eigen::Map<const Eigen::MatrixXd>(m.constants.data() + off, d, d);
                // Lower-triangle entries per variable (both triangles are present in the model).
                std::map<int, std::map<std::pair<int, int>, double>> per;
                for (int e = cone.begin; e < cone.end; ++e) {
                    const auto& en = m.entries[e];
                    const int r = en.index % d, c = en.index / d;
                    if (r < c) continue;
                    per[en.variable][{r, c}] += en.value;
                }
                for (const auto& [v, ent] : per) {
                    b.vars.push_back(v);
                    std::vector<Entry> list;
                    for (const auto& [rc, w] : ent) if (w != 0) list.push_back({rc.first, rc.second, w});
                    b.entries.push_back(list);
                }
                blocks_.push_back(std::move(b));
            }
            off += std::size_t(d) * d;
        }
        // SOC variable sets and dense coefficient blocks G (dim x |vars|).
        for (auto& sc : socs_) {
            std::map<int, int> col;
            for (int r = 0; r < sc.dim; ++r) for (const auto& [v, w] : soc_rows_[sc.offset + r].terms) col.emplace(v, 0);
            sc.vars.clear();
            for (auto& [v, idx] : col) { idx = static_cast<int>(sc.vars.size()); sc.vars.push_back(v); }
            sc.G.setZero(sc.dim, static_cast<int>(sc.vars.size()));
            for (int r = 0; r < sc.dim; ++r) for (const auto& [v, w] : soc_rows_[sc.offset + r].terms) sc.G(r, col[v]) += w;
        }
        me_ = static_cast<int>(rows.size());
        A_.setZero(me_, n_);
        for (int r = 0; r < me_; ++r) for (const auto& [v, w] : rows[r]) A_(r, v) = w;
        b_ = Eigen::Map<Eigen::VectorXd>(rhs.data(), me_);
        equilibrate();
        extra_.clear();
        pattern_ready_ = false;
        signature_ = structure_signature();
        if (keep_pattern && signature_ == old_signature) { pattern_ready_ = true; ++reuse_hits_; }
        else if (s.reuse_structure) ++reuse_misses_;
        ready_ = true;
        return true;
    }

    // New data with the same structure (MPC frame): keeps the analyzed
    // pattern and the warm-start state. The caller guarantees the sparsity
    // pattern is unchanged.
    bool update(const Model<double>& m) {
        const std::uint64_t sig0 = signature_;
        const bool keep = pattern_ready_;
        setup(m, settings_);
        // Keep the analyzed pattern only if the sparsity is identical (not just the sizes:
        // coefficients that are exactly zero in one frame and not the next change it).
        if (keep && signature_ == sig0) pattern_ready_ = true;
        return true;
    }

    // Extra scalar rows constant + terms . x >= 0 (e.g. route cuts).
    std::vector<double> init_override_;
    void set_init_override(std::vector<double> v) { init_override_ = std::move(v); }   // encoding test only
    void set_extra_rows(const std::vector<ExtraRow<double>>& rows) {
        extra_.clear();
        pattern_ready_ = false;
        for (const auto& r : rows) {
            Scalar s; s.constant = r.constant;
            double mx = 0;
            for (const auto& [j, w] : r.terms) { s.terms.push_back({j, w * dscale_[j]}); mx = std::max(mx, std::abs(w * dscale_[j])); }
            if (mx > 0) { for (auto& t : s.terms) t.second /= mx; s.constant /= mx; }
            extra_.push_back(s);
        }
    }

    IpmInfo solve() {
        has_ray_ = false;
        if (std::getenv("IPM_FORCE_HSDE")) return solve_impl(true);
        int it_first = 0;
        if (start_hsde_active()) {  // Stage B: the embedding first
            // Unsettled embedding: the standard solve starts from the state it would have had without
            // Stage B (fallback() inside the embedding overwrites the warm start).
            const auto keep0 = std::make_tuple(x_, last_x_, last_y_, last_zl_, last_Z_, has_last_);
            hsde_first_ = true; suspect_refine2_ = settings_.hsde_first_refine2;
            IpmInfo h = solve_impl(true);
            hsde_first_ = false; suspect_refine2_ = false;
            // Settled: stopped, a certificate, or converged (not the 1000x-relaxed best iterate). A best iterate with
            // a loose gap gets the polish the standard path gives its own: the fallback embedding, kept if better.
            const bool relaxed = h.status.find("relaxed") != std::string::npos;
            const bool weak_h = h.converged && !relaxed && h.status.find("best iterate") != std::string::npos && h.rel_gap > 1e-6;
            if (weak_h && settings_.hsde_fallback && !std::getenv("IPM_NO_HSDE")) {
                const auto keep_h = std::make_tuple(x_, last_x_, last_y_, last_zl_, last_Z_, has_last_);
                IpmInfo p = solve_impl(true);
                p.iterations += h.iterations;
                if (p.stopped) return p;
                const auto merit = [](const IpmInfo& r) { return std::max({r.pres, r.dres, r.gap}); };
                if (p.converged && merit(p) < merit(h)) { p.status += " (hsde first, hsde polish)"; return p; }
                std::tie(x_, last_x_, last_y_, last_zl_, last_Z_, has_last_) = keep_h;
                h.iterations = p.iterations;
            }
            if (h.stopped || h.primal_infeasible || h.dual_infeasible || (h.converged && !relaxed)) {
                h.status += " (hsde first)"; return h;
            }
            std::tie(x_, last_x_, last_y_, last_zl_, last_Z_, has_last_) = keep0;
            it_first = h.iterations;  // unsettled: the standard solve and its fallbacks, as without Stage B
        }
        IpmInfo info = solve_impl(false);
        if (it_first) info.iterations += it_first;
        if (info.stopped) return info;
        const bool ic = infeasibility_checks_active();
        if (ic && (info.primal_infeasible || info.dual_infeasible)) return info;  // certified in the standard solve
        if (!settings_.hsde_fallback || std::getenv("IPM_NO_HSDE")) return info;
        // A stalled solve accepted at its best iterate with a loose duality gap is often
        // 1e-5..1e-4 off in objective: polish it with the embedding and keep the better point.
        const bool weak = info.converged && info.status.find("best iterate") != std::string::npos && info.rel_gap > 1e-6;
        if (info.converged && !weak) return info;
        const int it0 = info.iterations;
        const auto keep = std::make_tuple(x_, last_x_, last_y_, last_zl_, last_Z_, has_last_);
        if (ic) suspect_refine2_ = settings_.suspect_hsde_refine2 && !std::getenv("IPM_NO_SUSPECT_REFINE2")
                                   && !info.converged && (info.exit_path == "stall15" || info.exit_path == "held+stall15");
        IpmInfo h = solve_impl(true);
        suspect_refine2_ = false;
        if (ic) { h.cert_rejects += info.cert_rejects; h.radius_rejects += info.radius_rejects; h.min_cert_ratio = std::min(h.min_cert_ratio, info.min_cert_ratio); h.exit_path = info.exit_path + "+hsde"; }
        h.iterations += it0;
        if (h.stopped) return h;
        const auto merit = [](const IpmInfo& r) { return std::max({r.pres, r.dres, r.gap}); };
        if (weak) {
            if (h.converged && merit(h) < merit(info)) { h.status += " (hsde polish)"; return h; }
            std::tie(x_, last_x_, last_y_, last_zl_, last_Z_, has_last_) = keep;
            info.iterations = h.iterations;
            return info;
        }
        if (h.converged || h.primal_infeasible || h.dual_infeasible) { h.status += " (hsde)"; return h; }
        return info;
    }
    // Force the self-dual embedding (tests, benchmarks).
    IpmInfo solve_hsde() { has_ray_ = false; return solve_impl(true); }

private:
    IpmInfo solve_impl(bool hsde) {
        IpmInfo info;
        const bool verbose = settings_.verbose || std::getenv("IPM_VERBOSE");
        // Vector-cone slots: [LP scalars | extra rows | SOC rows]; SOC cones are ranges.
        const int nlp = static_cast<int>(scalars_.size() + extra_.size());
        const int nl = nlp + static_cast<int>(soc_rows_.size());
        const int nsoc = static_cast<int>(socs_.size());
        const auto scalar = [&](int i) -> const Scalar& {
            if (i < static_cast<int>(scalars_.size())) return scalars_[i];
            if (i < nlp) return extra_[i - scalars_.size()];
            return soc_rows_[i - nlp];
        };
        const int nb = static_cast<int>(blocks_.size());
        double degree = nlp + nsoc;
        for (const auto& b : blocks_) degree += b.d;
        // State.
        Eigen::VectorXd x = Eigen::VectorXd::Zero(n_), y = Eigen::VectorXd::Zero(me_);
        Eigen::VectorXd sl(nl), zl(nl);
        std::vector<Eigen::MatrixXd> S(nb), Z(nb);
        // Linear map pieces.
        // Scalar rows as one sparse matrix (row-major for L x, its transpose for L^* z).
        {
            std::vector<Eigen::Triplet<double>> tr;
            for (int i = 0; i < nl; ++i) for (const auto& [j, w] : scalar(i).terms) tr.push_back({i, j, w});
            gs_.resize(nl, n_); gs_.setFromTriplets(tr.begin(), tr.end()); gs_.makeCompressed();
            gst_ = gs_.transpose();
        }
        const auto Lscalar = [&](const Eigen::VectorXd& v, Eigen::VectorXd& out) { out.noalias() = gs_ * v; };
        const auto Lblock = [&](int k, const Eigen::VectorXd& v) {
            const Block& b = blocks_[k];
            Eigen::MatrixXd X = Eigen::MatrixXd::Zero(b.d, b.d);
            for (std::size_t t = 0; t < b.vars.size(); ++t) {
                const double xv = v[b.vars[t]];
                if (xv == 0) continue;
                for (const auto& e : b.entries[t]) { X(e.r, e.c) += e.w * xv; if (e.r != e.c) X(e.c, e.r) += e.w * xv; }
            }
            return X;
        };
        // Adjoint: out += L^*(scalars zl_, blocks Zk).
        const auto Ladj = [&](const Eigen::VectorXd& vl, const std::vector<Eigen::MatrixXd>& V, Eigen::VectorXd& out) {
            out.noalias() += gst_ * vl;
            for (int k = 0; k < nb; ++k) {
                const Block& b = blocks_[k];
                for (std::size_t t = 0; t < b.vars.size(); ++t) {
                    double a = 0;
                    for (const auto& e : b.entries[t]) a += e.w * (e.r == e.c ? V[k](e.r, e.c) : V[k](e.r, e.c) + V[k](e.c, e.r));
                    out[b.vars[t]] += a;
                }
            }
        };
        // Scaling: LP w = sqrt(s/z), lambda = sqrt(s z). PSD: R, Rinv, lambda (diag).
        Eigen::VectorXd wl = Eigen::VectorXd::Ones(nl), laml(nl);
        std::vector<Eigen::MatrixXd> R(nb), Rinv(nb);
        std::vector<Eigen::VectorXd> lam(nb);
        // SOC Nesterov-Todd scaling W = beta (2 v v^T - J), W^{-1} = (2 J v v^T J - J) / beta.
        std::vector<double> qbeta(nsoc, 1.0);
        std::vector<Eigen::VectorXd> qv(nsoc);
        const auto seg = [&](Eigen::VectorXd& v, int c) { return v.segment(nlp + socs_[c].offset, socs_[c].dim); };
        const auto cseg = [&](const Eigen::VectorXd& v, int c) { return v.segment(nlp + socs_[c].offset, socs_[c].dim); };
        const auto Jmul = [](const Eigen::VectorXd& u) { Eigen::VectorXd r = -u; r[0] = u[0]; return r; };
        const auto Wq = [&](int c, const Eigen::VectorXd& u) -> Eigen::VectorXd { return qbeta[c] * (2 * qv[c].dot(u) * qv[c] - Jmul(u)); };
        const auto Wqinv = [&](int c, const Eigen::VectorXd& u) -> Eigen::VectorXd {
            const Eigen::VectorXd Jv = Jmul(qv[c]);
            return (2 * Jv.dot(u) * Jv - Jmul(u)) / qbeta[c];
        };
        const auto jnorm = [](const Eigen::VectorXd& u) { return u[0] * u[0] - u.tail(u.size() - 1).squaredNorm(); };
        // Allocation-free SOC kernels (in may alias out): W u = beta (2 v v^T u - J u),
        // W^{-1} u = (2 Jv (Jv)^T u - J u) / beta, with J = diag(1, -1, ..., -1).
        int soc_max = 1;
        for (const auto& sc : socs_) soc_max = std::max(soc_max, sc.dim);
        std::vector<double> soc_tmp(4 * soc_max);
        const auto wq_raw = [&](int c, const double* in, double* out) {
            const int p = socs_[c].dim; const double* v = qv[c].data(); const double b = qbeta[c];
            double dot = 0; for (int i = 0; i < p; ++i) dot += v[i] * in[i];
            out[0] = b * (2 * dot * v[0] - in[0]);
            for (int i = 1; i < p; ++i) out[i] = b * (2 * dot * v[i] + in[i]);
        };
        const auto wqinv_raw = [&](int c, const double* in, double* out) {
            const int p = socs_[c].dim; const double* v = qv[c].data(); const double b = qbeta[c];
            double dot = v[0] * in[0]; for (int i = 1; i < p; ++i) dot -= v[i] * in[i];
            out[0] = (2 * dot * v[0] - in[0]) / b;
            for (int i = 1; i < p; ++i) out[i] = (-2 * dot * v[i] + in[i]) / b;
        };
        const auto soff = [&](int c) { return nlp + socs_[c].offset; };
        bool singular = false;  // set when S or Z is numerically singular (near the optimum)
        const auto compute_scaling = [&]() -> bool {
            singular = false;
            for (int i = 0; i < nlp; ++i) { wl[i] = std::sqrt(sl[i] / zl[i]); laml[i] = std::sqrt(sl[i] * zl[i]); }
            for (int c = 0; c < nsoc; ++c) {
                const Eigen::VectorXd sv = cseg(sl, c), zv = cseg(zl, c);
                const double js = jnorm(sv), jz = jnorm(zv);
                if (!(js > 0 && jz > 0 && sv[0] > 0 && zv[0] > 0)) { fail_reason_ = "SOC slack/dual left cone"; return false; }
                const double aa = std::sqrt(js), bb = std::sqrt(jz);
                qbeta[c] = std::sqrt(aa / bb);
                const Eigen::VectorXd sb = sv / aa, zb = zv / bb;
                const double cc = std::sqrt((1 + sb.dot(zb)) / 2);
                Eigen::VectorXd w = (sb + Jmul(zb)) / (2 * cc);
                w[0] += 1.0;
                qv[c] = w / std::sqrt(2 * w[0]);
                wq_raw(c, zl.data() + soff(c), laml.data() + soff(c));
            }
            for (int k = 0; k < nb; ++k) {
                // S = L L^T; L^T Z L = V diag(lambda^2) V^T; then (NT scaling)
                // R = L V lambda^{-1/2}, R^{-1} = lambda^{-3/2} V^T L^T Z, and
                // R^T Z R = R^{-1} S R^{-T} = diag(lambda).
                Eigen::LLT<Eigen::MatrixXd> ls(S[k]);
                Eigen::MatrixXd L1;
                if (ls.info() == Eigen::Success) L1 = ls.matrixL();
                else {
                    singular = true;
                    // Near-singular S (rank-deficient optimum): any factor S = L L^T works.
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> se(S[k]);
                    const double top = se.eigenvalues().maxCoeff();
                    if (!(top > 0)) return false;
                    const Eigen::VectorXd ev = se.eigenvalues().cwiseMax(1e-15 * top);
                    L1 = se.eigenvectors() * ev.cwiseSqrt().asDiagonal();
                }
                const Eigen::MatrixXd LtZ = L1.transpose() * Z[k];
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(LtZ * L1);
                if (es.info() != Eigen::Success || !(es.eigenvalues().maxCoeff() > 0)) { fail_reason_ = "LtZL not PD in block " + std::to_string(k); return false; }
                // Near the optimum Z is numerically singular on range(S): clamp (like S).
                if (es.eigenvalues().minCoeff() <= 1e-15 * es.eigenvalues().maxCoeff()) singular = true;
                lam[k] = es.eigenvalues().cwiseMax(1e-15 * es.eigenvalues().maxCoeff()).cwiseSqrt();
                const Eigen::VectorXd isq = lam[k].cwiseSqrt().cwiseInverse();
                R[k] = L1 * es.eigenvectors() * isq.asDiagonal();
                // R^{-1} = lambda^{-3/2} V^T L^T Z (exact inverse of R when Z = L^{-T} V lambda^2 V^T L^{-1}).
                Rinv[k] = (isq.array() / lam[k].array()).matrix().asDiagonal() * es.eigenvectors().transpose() * LtZ;
            }
            return true;
        };
        // KKT: [0 A^T G^T; A 0 0; G 0 -W^T W] [dx; dy; dz] = [bx; by; bz] with G = -L.
        // Sparse Schur (fixed pattern, AMD, simplicial LDL/LLT) unless the
        // problem is small or its Schur pattern is dense (> 25%; planar pushing),
        // where a blocked dense Cholesky (LAPACK/Accelerate when available) wins.
        bool sparse = n_ > kDenseLimit;
        if (sparse) {
            build_pattern(nl, scalar);
            const double density = 2.0 * static_cast<double>(hs_.nonZeros()) / (double(n_ + me_) * double(n_ + me_));
            if (me_ == 0 && density > kDenseFraction) sparse = false;
        }
        if (const char* e = std::getenv("IPM_FORCE")) sparse = std::string(e) == "sparse";
        if (sparse && !pattern_ready_) build_pattern(nl, scalar);
        bool arrow_active = false, arrow_solve_failed = false;
        Eigen::MatrixXd H(sparse ? 0 : n_, sparse ? 0 : n_);
        Eigen::LLT<Eigen::MatrixXd> hfac_dense;
        double* hv = sparse ? hs_.valuePtr() : nullptr;
        const auto hsolve = [&](const auto& rhs) -> Eigen::MatrixXd {
            if (sparse) return hfac_sparse_.solve(Eigen::MatrixXd(rhs));
#ifdef TINYSDP_ACCELERATE
            Eigen::MatrixXd out(rhs); int nn = n_, nrhs = static_cast<int>(out.cols()), info = 0; char lo = 'L';
            dpotrs_(&lo, &nn, &nrhs, H.data(), &nn, out.data(), &nn, &info);
            return out;
#else
            return hfac_dense.solve(Eigen::MatrixXd(rhs));
#endif
        };

        Eigen::LLT<Eigen::MatrixXd> sfac;
        Eigen::MatrixXd HinvAt;
        std::vector<Eigen::MatrixXd> M(nb);  // (W^T W)^{-1} = M X M with M = Rinv^T Rinv
        bool identity_scaling = false;
        const auto factor = [&](bool identity) -> bool {
            ProfileTimer profile_timer(settings_.profile, profile_factor_ms_);
            if (settings_.profile) ++profile_factorizations_;
            arrow_active = false; arrow_solve_failed = false;
            if (settings_.arrow && !sparse) ++arrow_dense_factors_;
            identity_scaling = identity;
            if (sparse) std::fill(hv, hv + hs_.nonZeros(), 0.0); else H.setZero();
            // Accumulate into H(i, j), i >= j (sparse: via precomputed positions).
            for (int i = 0; i < nlp; ++i) {
                const double q = identity ? 1.0 : 1.0 / (wl[i] * wl[i]);
                const auto& t = scalar(i).terms;
                if (sparse) {
                    const int* pos = scalar_pos_.data() + scalar_pos_ptr_[i];
                    int p = 0;
                    for (std::size_t u = 0; u < t.size(); ++u) for (std::size_t v = 0; v <= u; ++v) hv[pos[p++]] += q * t[u].second * t[v].second;
                } else {
                    for (const auto& [a, wa] : t) for (const auto& [bb, wb] : t) H(a, bb) += q * wa * wb;
                }
            }
            // SOC: H_UU += G_c^T W^{-2} G_c over the cone's variables U.
            for (int c = 0; c < nsoc; ++c) {
                const auto& sc = socs_[c];
                const int p = sc.dim, u = static_cast<int>(sc.vars.size());
                Eigen::MatrixXd Q(p, p);
                if (identity) Q.setIdentity();
                else for (int j = 0; j < p; ++j) {
                    double* e = soc_tmp.data();
                    std::fill(e, e + p, 0.0); e[j] = 1.0;
                    wqinv_raw(c, e, e); wqinv_raw(c, e, e);
                    for (int i = 0; i < p; ++i) Q(i, j) = e[i];
                }
                const Eigen::MatrixXd QG = Q * sc.G;
                const Eigen::MatrixXd Hc = sc.G.transpose() * QG;
                const int* qpos = sparse ? soc_pos_[c].data() : nullptr;
                for (int t = 0; t < u; ++t)
                    for (int s2 = 0; s2 <= t; ++s2) {
                        if (sparse) hv[qpos[std::size_t(t) * (t + 1) / 2 + s2]] += Hc(s2, t);
                        else { H(sc.vars[s2], sc.vars[t]) += Hc(s2, t); if (s2 != t) H(sc.vars[t], sc.vars[s2]) += Hc(s2, t); }
                    }
            }
            for (int k = 0; k < nb; ++k) {
                const Block& b = blocks_[k];
                if (identity) M[k].setIdentity(b.d, b.d);
                else { M[k].resize(b.d, b.d); M[k].noalias() = Rinv[k].transpose() * Rinv[k]; }
                const int mk = static_cast<int>(b.vars.size());
                // B_t = M A_t M (dense d x d), then H_st = <A_s, B_t>.
                // B_t = M A_t M = sum over A_t's entries w (M_:a M_b: + M_:b M_a:),
                // O(nnz_t d^2); then H_st = <A_s, B_t>, O(nnz_s).
                // Raw loops: the planners' blocks are small (3x3 .. 15x15) and many.
                const int d = b.d;
                work_b_.resize(d, d);
                double* B = work_b_.data();
                const double* Mk = M[k].data();  // column-major, symmetric
                const int* bpos = sparse ? block_pos_[k].data() : nullptr;
                for (int t = 0; t < mk; ++t) {
                    std::fill(B, B + d * d, 0.0);
                    for (const auto& e : b.entries[t]) {
                        // B += w (M_:r M_c: + [r != c] M_:c M_r:); M symmetric so M_c: = M_:c.
                        const double* mr = Mk + e.r * d; const double* mc = Mk + e.c * d;
                        for (int q = 0; q < d; ++q) {
                            const double wq = e.w * mc[q], wq2 = e.w * mr[q];
                            double* col = B + q * d;
                            if (e.r != e.c) for (int p2 = 0; p2 < d; ++p2) col[p2] += mr[p2] * wq + mc[p2] * wq2;
                            else for (int p2 = 0; p2 < d; ++p2) col[p2] += mr[p2] * wq;
                        }
                    }
                    for (int s2 = 0; s2 <= t; ++s2) {
                        double a = 0;
                        for (const auto& e : b.entries[s2]) a += e.w * (e.r == e.c ? B[e.c * d + e.r] : B[e.c * d + e.r] + B[e.r * d + e.c]);
                        if (sparse) hv[bpos[std::size_t(t) * (t + 1) / 2 + s2]] += a;
                        else { H(b.vars[s2], b.vars[t]) += a; if (s2 != t) H(b.vars[t], b.vars[s2]) += a; }
                    }
                }
            }
            const auto tc0 = tinysdp::PlanClock::now();
            double dmax = 1.0;
            if (sparse) for (int i = 0; i < n_; ++i) dmax = std::max(dmax, std::abs(hv[diag_pos_[i]]));
            else dmax = std::max(1.0, H.diagonal().cwiseAbs().maxCoeff());
            const double reg = settings_.regularization * dmax;
            if (sparse) {
                // Per-variable relative regularization: a global delta = eps * max|H_ii| is huge near
                // the optimum (complementarity blows up some diagonals) and perturbs the stationarity rows.
                for (int i = 0; i < n_; ++i) { double& h = hv[diag_pos_[i]]; h += reg_of(h, dmax); }
                (void)reg;
                if (me_) {
                    for (const auto& [pp, rj] : a_pos_) hv[pp] = A_(rj / n_, rj % n_);
                    // Equality block: tiny absolute regularization. Scaling it with max|H_ii|
                    // (huge near the optimum for epigraph variables) visibly relaxes A x = b.
                    for (int r = 0; r < me_; ++r) hv[diag_pos_[n_ + r]] = -kEqRegularization;
                    if (settings_.arrow) {
                        if (arrow_core_valid_ && arrow_fac_.eligible() && arrow_fac_.factorize(hs_)) {
                            arrow_active = true; ++arrow_factorizations_;
                        } else {
                            ++arrow_fallbacks_; ++arrow_fallback_reasons_[arrow_core_valid_ ? arrow_fac_.reason() : "unsupported_core"];
                        }
                    }
                    if (!arrow_active) {
                        if (settings_.reuse_structure) kfac_.factorize_reused(hs_);
                        else kfac_.factorize(hs_);
                    }
                    chol_ms_ += std::chrono::duration<double, std::milli>(tinysdp::PlanClock::now() - tc0).count();
                    return arrow_active || kfac_.info() == Eigen::Success;
                }
                hfac_sparse_.factorize(hs_);
                if (hfac_sparse_.info() != Eigen::Success) return false;
            } else {
                for (int i = 0; i < n_; ++i) H(i, i) += reg_of(H(i, i), dmax);
                (void)reg;
#ifdef TINYSDP_ACCELERATE
                // In place: H holds its Cholesky factor afterwards (LAPACK, Accelerate / AMX).
                int nn = n_, info = 0; char lo = 'L';
                dpotrf_(&lo, &nn, H.data(), &nn, &info);
                if (info != 0) { fail_reason_ = "dense Cholesky of H failed"; return false; }
#else
                hfac_dense.compute(H);
                if (hfac_dense.info() != Eigen::Success) return false;
#endif
            }
            chol_ms_ += std::chrono::duration<double, std::milli>(tinysdp::PlanClock::now() - tc0).count();
            const auto te0 = tinysdp::PlanClock::now();
            struct EqTimer { tinysdp::PlanClock::time_point t; double& acc; ~EqTimer() { acc += std::chrono::duration<double, std::milli>(tinysdp::PlanClock::now() - t).count(); } } eqt{te0, eq_ms_};
            if (me_) {
                HinvAt = hsolve(Eigen::MatrixXd(A_.transpose()));
                Eigen::MatrixXd Sc = A_ * HinvAt;
                Sc.diagonal().array() += kEqRegularization;
                sfac.compute(Sc);
                if (sfac.info() != Eigen::Success) return false;
            }
            return true;
        };
        // Apply (W^T W)^{-1} to a cone vector (LP part, block part).
        const auto apply_Q = [&](const Eigen::VectorXd& vl, const std::vector<Eigen::MatrixXd>& V, Eigen::VectorXd& ol, std::vector<Eigen::MatrixXd>& O) {
            for (int i = 0; i < nlp; ++i) ol[i] = identity_scaling ? vl[i] : vl[i] / (wl[i] * wl[i]);
            for (int c = 0; c < nsoc; ++c) {
                const double* in = vl.data() + soff(c); double* out = ol.data() + soff(c);
                if (identity_scaling) std::copy(in, in + socs_[c].dim, out);
                else { wqinv_raw(c, in, out); wqinv_raw(c, out, out); }
            }
            for (int k = 0; k < nb; ++k) O[k] = M[k] * V[k] * M[k];
        };
        // Solve reduced system: H dx + A^T dy = rx_, A dx = by.
        const auto reduced = [&](const Eigen::VectorXd& rx, const Eigen::VectorXd& by, Eigen::VectorXd& dx, Eigen::VectorXd& dy) {
            if (sparse && me_) {
                Eigen::VectorXd rhs(n_ + me_); rhs << rx, by;
                Eigen::VectorXd sol;
                if (arrow_active) {
                    sol = arrow_fac_.solve(rhs);
                    if (!sol.allFinite()) {
                        arrow_active = false; ++arrow_fallbacks_; ++arrow_fallback_reasons_["solve_nonfinite"];
                        if (settings_.reuse_structure) kfac_.factorize_reused(hs_); else kfac_.factorize(hs_);
                    }
                }
                if (!arrow_active) {
                    if (kfac_.info() == Eigen::Success) sol = kfac_.solve(rhs);
                    else {
                        arrow_solve_failed = true; fail_reason_ = "arrow fallback native factor failed";
                        ++arrow_fallback_reasons_["native_factor_failed"]; return;
                    }
                }
                if (settings_.arrow && !sol.allFinite()) {
                    arrow_solve_failed = true; fail_reason_ = "arrow fallback native solve nonfinite";
                    ++arrow_fallback_reasons_["native_solve_nonfinite"]; return;
                }
                dx = sol.head(n_); dy = sol.tail(me_);
                return;
            }
            const Eigen::VectorXd u = hsolve(rx);
            if (me_) { dy = sfac.solve(A_ * u - by); dx = u - HinvAt * dy; }
            else { dx = u; }
        };
        Eigen::VectorXd tl(nl), ql(nl);
        std::vector<Eigen::MatrixXd> T(nb), Qb(nb);
        // Iterative refinement of the regularized KKT solve: off until progress
        // stalls with (possibly degenerate) equalities present.
        double refine_tol = kRefineTol;   // per iteration: refinement only needs to beat the current residuals
        int refine_level = hsde ? (suspect_refine2_ ? (hsde_first_ ? std::clamp(settings_.hsde_first_refine, 0, 4) : 2) : std::max(2, std::getenv("IPM_HSDE_REFINE") ? std::atoi(std::getenv("IPM_HSDE_REFINE")) : 4)) : settings_.refinement;  // the fallback pays for accurate KKT solves
        const auto kkt = [&](const Eigen::VectorXd& bx, const Eigen::VectorXd& by, const Eigen::VectorXd& bzl, const std::vector<Eigen::MatrixXd>& bzb,
                             Eigen::VectorXd& dx, Eigen::VectorXd& dy, Eigen::VectorXd& dzl, std::vector<Eigen::MatrixXd>& dzb) {
            // dz = Q(G dx - bz) = Q(-L dx - bz); H dx + A^T dy = bx + G^T Q bz = bx - L^* Q bz.
            Eigen::VectorXd rx = bx, sol_x = Eigen::VectorXd::Zero(n_), sol_y = Eigen::VectorXd::Zero(me_);
            Eigen::VectorXd res_x = bx, res_y = by;
            Eigen::VectorXd res_zl = bzl; std::vector<Eigen::MatrixXd> res_zb = bzb;
            dzl.setZero(nl); for (int k = 0; k < nb; ++k) dzb[k] = Eigen::MatrixXd::Zero(blocks_[k].d, blocks_[k].d);
            int refine = refine_level;
            for (int pass = 0; pass <= refine; ++pass) {
                apply_Q(res_zl, res_zb, ql, Qb);
                Eigen::VectorXd r = res_x; Eigen::VectorXd tmp = Eigen::VectorXd::Zero(n_);
                Ladj(ql, Qb, tmp); r -= tmp;
                Eigen::VectorXd ddx, ddy(me_);
                reduced(r, res_y, ddx, ddy);
                if (arrow_solve_failed) return;
                Lscalar(ddx, tl);
                for (int k = 0; k < nb; ++k) T[k] = Lblock(k, ddx);
                Eigen::VectorXd gl = -tl - res_zl; std::vector<Eigen::MatrixXd> gb(nb);
                for (int k = 0; k < nb; ++k) gb[k] = -T[k] - res_zb[k];
                Eigen::VectorXd ddzl(nl); std::vector<Eigen::MatrixXd> ddzb(nb);
                apply_Q(gl, gb, ddzl, ddzb);
                sol_x += ddx; if (me_) sol_y += ddy; dzl += ddzl; for (int k = 0; k < nb; ++k) dzb[k] += ddzb[k];
                // Embedding entered on suspicion of infeasibility (suspect_hsde_refine2): 2 passes, and
                // escalate to 4 for the rest of the solve when the KKT residual check below fails.
                if (pass == refine && !(hsde && suspect_refine2_ && refine < 4)) break;
                // Residuals of the unregularized system.
                Eigen::VectorXd ax = Eigen::VectorXd::Zero(n_);
                Ladj(dzl, dzb, ax);
                res_x = bx - ((me_ ? Eigen::VectorXd(A_.transpose() * sol_y) : Eigen::VectorXd::Zero(n_)) - ax);  // A^T dy + G^T dz, G^T = -L^*
                res_y = by - A_ * sol_x;
                Lscalar(sol_x, tl);
                // G dx - W^T W dz = bz  ->  residual bz - (-L dx - WtW dz)
                for (int i = 0; i < nlp; ++i) res_zl[i] = bzl[i] - (-tl[i] - (identity_scaling ? dzl[i] : wl[i] * wl[i] * dzl[i]));
                for (int c = 0; c < nsoc; ++c) {
                    const Eigen::VectorXd dzc = cseg(dzl, c);
                    seg(res_zl, c) = cseg(bzl, c) + cseg(tl, c) + (identity_scaling ? dzc : Eigen::VectorXd(Wq(c, Wq(c, dzc))));
                }
                for (int k = 0; k < nb; ++k) {
                    const Eigen::MatrixXd WtW = identity_scaling ? Eigen::MatrixXd(dzb[k]) : Eigen::MatrixXd(R[k] * R[k].transpose() * dzb[k] * R[k] * R[k].transpose());
                    res_zb[k] = bzb[k] - (-Lblock(k, sol_x) - WtW);
                }
                // Stop refining once the unregularized KKT residual is negligible: the extra
                // passes then only cost time (e.g. the quadruped MPC, where they doubled the solve).
                double rn = std::max({res_x.norm() / (1.0 + bx.norm()), me_ ? res_y.norm() / (1.0 + by.norm()) : 0.0, res_zl.norm() / (1.0 + bzl.norm())});
                for (int k = 0; k < nb; ++k) rn = std::max(rn, res_zb[k].norm() / (1.0 + bzb[k].norm()));
                if (rn <= refine_tol) break;
                if (pass == refine) refine = refine_level = hsde_first_ ? std::min(4, refine + 1) : 4;  // only reached with suspect_refine2_
            }
            dx = sol_x; dy = sol_y;
        };
        // ---- Initial point (W = I), or the previous solution shifted into the interior.
        std::vector<Eigen::MatrixXd> Cb(nb), dzb(nb);
        Eigen::VectorXd Cl(nl);
        for (int i = 0; i < nl; ++i) Cl[i] = scalar(i).constant;
        for (int k = 0; k < nb; ++k) Cb[k] = blocks_[k].C;
        Eigen::VectorXd dzl(nl), dx, dy(me_);
        const auto min_eig = [](const Eigen::MatrixXd& X) { return Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(X, Eigen::EigenvaluesOnly).eigenvalues().minCoeff(); };
        // Smallest "eigenvalue" over all cones (SOC: u0 - |u1|) and adding a * identity.
        const auto cone_min = [&](const Eigen::VectorXd& vl, const std::vector<Eigen::MatrixXd>& V) {
            double t = nlp ? vl.head(nlp).minCoeff() : 1e300;
            for (int c = 0; c < nsoc; ++c) { const Eigen::VectorXd u = cseg(vl, c); t = std::min(t, u[0] - u.tail(u.size() - 1).norm()); }
            for (int k = 0; k < nb; ++k) t = std::min(t, min_eig(V[k]));
            return t;
        };
        const auto add_identity = [&](Eigen::VectorXd& vl, std::vector<Eigen::MatrixXd>& V, double a) {
            vl.head(nlp).array() += a;
            for (int c = 0; c < nsoc; ++c) vl[nlp + socs_[c].offset] += a;
            for (int k = 0; k < nb; ++k) V[k].diagonal().array() += a;
        };
        const bool warm = !hsde && warm_shift_ > 0 && has_last_ && last_x_.size() == n_ && last_zl_.size() == nl && static_cast<int>(last_Z_.size()) == nb;
        if (warm) {
            // Warm start (MPC): previous x, y, z; slack recomputed from the new data.
            // Both are lifted so that min eig >= theta (a shifted, roughly centered point).
            x = last_x_.cwiseQuotient(dscale_); y = last_y_.size() == me_ ? last_y_ : Eigen::VectorXd::Zero(me_);
            Lscalar(x, tl); sl = Cl + tl;
            for (int k = 0; k < nb; ++k) S[k] = Cb[k] + Lblock(k, x);
            zl = last_zl_; Z = last_Z_;
            const auto lift = [&](Eigen::VectorXd& vl, std::vector<Eigen::MatrixXd>& V) {
                const double a = std::max(0.0, warm_shift_ - cone_min(vl, V));
                add_identity(vl, V, a);
            };
            lift(sl, S); lift(zl, Z);
            if (!factor(true)) { info.status = "init factor failed"; return info; }
        } else {
        if (!factor(true)) { info.status = "init factor failed"; return info; }
        // Primal: min ||C + L x||^2 s.t. A x = b.
        kkt(Eigen::VectorXd::Zero(n_), b_, Cl, Cb, dx, dy, dzl, dzb);
        if (arrow_solve_failed) { info.status = "init factor failed"; return info; }
        x = dx;
        // Diagnostic (IPM_INIT_ZERO=n, off by default): start the first n primal variables at zero (the planner's free
        // control points Y), as solvers that initialize free variables at zero do; the infeasible-start method absorbs
        // the resulting equality residual.
        if (const char* zn = std::getenv("IPM_INIT_ZERO")) { const int k = std::min<int>(std::atoi(zn), static_cast<int>(x.size())); for (int i = 0; i < k; ++i) x[i] = 0.0; }
        // Diagnostic (encoding test, off unless set by the caller): start the first variables at given values, i.e. the
        // zero start of a shifted encoding (Y = Y' + d with Y' = 0). The least-squares start is shift-invariant, so this
        // is exactly the zero start in that encoding.
        if (const char* zn = std::getenv("IPM_INIT_ZERO"); zn && !init_override_.empty())
            for (int i = 0; i < std::min<int>(int(init_override_.size()), int(x.size())); ++i) x[i] = init_override_[i];
        Lscalar(x, tl);
        sl = Cl + tl;
        for (int k = 0; k < nb; ++k) S[k] = Cb[k] + Lblock(k, x);
        // Dual: min ||z|| s.t. L^* z - A^T y = c.
        {
            std::vector<Eigen::MatrixXd> zb0(nb);
            for (int k = 0; k < nb; ++k) zb0[k] = Eigen::MatrixXd::Zero(blocks_[k].d, blocks_[k].d);
            kkt(c_, Eigen::VectorXd::Zero(me_), Eigen::VectorXd::Zero(nl), zb0, dx, dy, dzl, dzb);
            if (arrow_solve_failed) { info.status = "init factor failed"; return info; }
            // dz = Q(-L dx) with Q = I: z0 = -dz... use z0 = L dx, y0 = -dy.
            Lscalar(dx, tl);
            zl = tl;
            for (int k = 0; k < nb; ++k) Z[k] = Lblock(k, dx);
            y = -dy;
        }
        const auto shift = [&](Eigen::VectorXd& vl, std::vector<Eigen::MatrixXd>& V) {
            const double t = cone_min(vl, V);
            if (t <= 0 || !std::isfinite(t)) add_identity(vl, V, 1.0 - t);
        };
        shift(sl, S); shift(zl, Z);
        }
        const bool hf = hsde && hsde_first_;  // Stage B run (start_hsde)
        if (hf && warm_shift_ > 0 && settings_.hsde_warm_blend > 0 && has_last_ && last_x_.size() == n_ && last_zl_.size() == nl && static_cast<int>(last_Z_.size()) == nb) {
            // Warm-started embedding (Skajaa-Andersen-Ye style): blend the previous solution, lifted into the
            // interior as the standard warm start does, with the cold point; keep the blend only if it is
            // centered enough (min complementarity product >= 1e-3 mu), else try lambda = 0.5, else cold.
            const Eigen::VectorXd xc = x, yc = y, slc = sl, zlc = zl; const std::vector<Eigen::MatrixXd> Sc = S, Zc = Z;
            Eigen::VectorXd xw = last_x_.cwiseQuotient(dscale_), yw = last_y_.size() == me_ ? last_y_ : Eigen::VectorXd::Zero(me_);
            Lscalar(xw, tl); Eigen::VectorXd slw = Cl + tl, zlw = last_zl_;
            std::vector<Eigen::MatrixXd> Sw(nb), Zw = last_Z_;
            for (int k = 0; k < nb; ++k) Sw[k] = Cb[k] + Lblock(k, xw);
            const auto lift = [&](Eigen::VectorXd& vl, std::vector<Eigen::MatrixXd>& V) { add_identity(vl, V, std::max(0.0, warm_shift_ - cone_min(vl, V))); };
            lift(slw, Sw); lift(zlw, Zw);
            const auto centrality = [&]() {
                double g = sl.dot(zl);
                for (int k = 0; k < nb; ++k) g += (S[k].cwiseProduct(Z[k])).sum();
                const double mu0 = g / degree;
                if (!(mu0 > 0) || !std::isfinite(mu0)) return 0.0;
                double cmin = 1e300;
                for (int i = 0; i < nlp; ++i) cmin = std::min(cmin, sl[i] * zl[i]);
                for (int c = 0; c < nsoc; ++c) { const Eigen::VectorXd a = cseg(sl, c), b2 = cseg(zl, c); cmin = std::min(cmin, std::sqrt(std::max(0.0, jnorm(a)) * std::max(0.0, jnorm(b2)))); }
                for (int k = 0; k < nb; ++k) {
                    Eigen::LLT<Eigen::MatrixXd> ls(S[k]);
                    if (ls.info() != Eigen::Success) return 0.0;
                    const Eigen::MatrixXd L1 = ls.matrixL();
                    cmin = std::min(cmin, Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(L1.transpose() * Z[k] * L1, Eigen::EigenvaluesOnly).eigenvalues().minCoeff());
                }
                return cmin / mu0;
            };
            bool ok = false;
            for (const double lam : {settings_.hsde_warm_blend, 0.5}) {
                x = lam * xw + (1 - lam) * xc; y = lam * yw + (1 - lam) * yc;
                sl = lam * slw + (1 - lam) * slc; zl = lam * zlw + (1 - lam) * zlc;
                for (int k = 0; k < nb; ++k) { S[k] = lam * Sw[k] + (1 - lam) * Sc[k]; Z[k] = lam * Zw[k] + (1 - lam) * Zc[k]; }
                if (x.allFinite() && centrality() >= 1e-3) { ok = true; break; }
            }
            if (!ok) { x = xc; y = yc; sl = slc; zl = zlc; S = Sc; Z = Zc; }
        }
        // Self-dual embedding state (tau = 1, kappa = 0 is the standard method).
        double tau = 1.0, kappa = hsde ? 1.0 : 0.0;
        if (hf) {  // kappa0 = <s0, z0> / nu (tau0 = 1)
            double g = sl.dot(zl);
            for (int k = 0; k < nb; ++k) g += (S[k].cwiseProduct(Z[k])).sum();
            kappa = std::max(1e-12, g / degree);
        }
        const auto normalize = [&] {  // HSDE iterate -> solution of the original problem
            if (!hsde || !(tau > 0)) return;
            x /= tau; if (me_) y /= tau; zl /= tau; sl /= tau;
            for (int k = 0; k < nb; ++k) { Z[k] /= tau; S[k] /= tau; }
            tau = 1.0;
        };
        const auto save = [&] { normalize(); x_ = x.cwiseProduct(dscale_); last_x_ = x_; last_y_ = y; last_zl_ = zl; last_Z_ = Z; has_last_ = true; };
        // ---- Iterations.
        const double resx0 = std::max(1.0, c_.norm());
        double resz0 = Cl.squaredNorm(); for (int k = 0; k < nb; ++k) resz0 += Cb[k].squaredNorm();
        resz0 = std::max(1.0, std::sqrt(resz0));
        const double resy0 = std::max(1.0, b_.norm());  // equality and cone residuals normalized separately
        std::vector<Eigen::MatrixXd> dsb(nb), dsb_a(nb), dzb_a(nb), etab(nb);
        Eigen::VectorXd dsl(nl), dsl_a(nl), dzl_a(nl), etal(nl);
        std::vector<double> pres_hist;
        // Infeasibility checks in the standard solve (settings_.infeasibility_checks; nothing below
        // that depends on ic runs when it is off).
        const bool icr = infeasibility_checks_active();  // this request opted in (any path)
        const bool ic = !hsde && icr;
        const bool hfc = hsde && hsde_first_;  // Stage B: guarded certificate tests in the embedding
        std::vector<double> dcost_hist, pcost_hist, dres_hist, prho_hist, drho_hist;
        int pcert = 0, dcert = 0;
        bool held = false;
        double prho = 1e300, drho = 1e300;
        double xmax = 0, ymax = 0;  // largest primal / dual iterate norms (radius test)
        const double cert_radius = std::getenv("IPM_CERT_RADIUS") ? std::atof(std::getenv("IPM_CERT_RADIUS")) : settings_.cert_radius;
        // Held past the stall exit (checks on): the state the stall exit would have returned.
        struct StallSnap { IpmInfo info; Eigen::VectorXd x, best_x, best_y, best_zl; std::vector<Eigen::MatrixXd> best_Z; IpmInfo best_info; double best_merit, best_pdgap; int best_it; };
        std::unique_ptr<StallSnap> snap;
        int best_it = 0;
        double best_merit = 1e300, best_pdgap = 1e300; Eigen::VectorXd best_x, best_y, best_zl; std::vector<Eigen::MatrixXd> best_Z; IpmInfo best_info;
        // On a non-optimal exit, fall back to the best iterate if it is within 100x of the tolerances.
        const auto fallback = [&](IpmInfo& out) {
            // Self-dual fallback: accept the best iterate within 1000x of the tolerances, labelled as such.
            if ((best_merit <= 100 || (hsde && best_merit <= 1000 && best_pdgap <= 1e-3)) && best_x.size() == n_) {
                const auto keep = out; out = best_info; out.iterations = keep.iterations; out.t_scaling = keep.t_scaling; out.t_factor = keep.t_factor;
                out.t_kkt = keep.t_kkt; out.t_step = keep.t_step; out.converged = true; out.status = best_merit <= 100 ? "near optimal (best iterate)" : "near optimal (hsde best iterate, relaxed 1000x)";
                x_ = best_x.cwiseProduct(dscale_); last_x_ = x_; last_y_ = best_y; last_zl_ = best_zl; last_Z_ = best_Z; has_last_ = true;
                return true;
            }
            return false;
        };
        // Held past the stall exit without a certificate: the stall exit as with the checks off.
        const auto stall_from_snap = [&](int it_now) {
            StallSnap& sn = *snap;
            const int rej = info.cert_rejects, rrej = info.radius_rejects; const double mr = info.min_cert_ratio;
            info = sn.info; x = sn.x; best_x = sn.best_x; best_y = sn.best_y; best_zl = sn.best_zl; best_Z = sn.best_Z;
            best_info = sn.best_info; best_merit = sn.best_merit; best_pdgap = sn.best_pdgap; best_it = sn.best_it;
            info.cert_rejects = rej; info.radius_rejects = rrej; info.min_cert_ratio = mr;
            info.held_iterations = it_now - sn.info.iterations; info.exit_path = "held+stall15";
            info.status = "stalled (likely infeasible)"; x_ = x.cwiseProduct(dscale_); fallback(info);
            return info;
        };
        for (int it = 0; it < settings_.max_iterations; ++it) {
            info.iterations = it;
            // Residuals.
            // Residuals (HSDE: homogeneous in tau; tau = 1 gives the standard ones).
            Eigen::VectorXd rx = tau * c_ + (me_ ? Eigen::VectorXd(A_.transpose() * y) : Eigen::VectorXd::Zero(n_));
            Eigen::VectorXd Lz = Eigen::VectorXd::Zero(n_);
            { Ladj(zl, Z, Lz); rx -= Lz; }
            const Eigen::VectorXd ry = A_ * x - tau * b_;
            Lscalar(x, tl);
            Eigen::VectorXd rzl = sl - tau * Cl - tl;
            std::vector<Eigen::MatrixXd> rzb(nb);
            double rz2 = rzl.squaredNorm();
            double gap_raw = sl.dot(zl);
            for (int k = 0; k < nb; ++k) { rzb[k] = S[k] - tau * Cb[k] - Lblock(k, x); rz2 += rzb[k].squaredNorm(); gap_raw += (S[k].cwiseProduct(Z[k])).sum(); }
            // Dual objective of min c^T x s.t. Ax = b, C + L x in K: -b^T y - <C, z>.
            double dcost_raw = -b_.dot(y) - Cl.dot(zl);
            for (int k = 0; k < nb; ++k) dcost_raw -= (Cb[k].cwiseProduct(Z[k])).sum();
            const double pcost_raw = c_.dot(x);
            const double rtau = kappa + pcost_raw - dcost_raw;  // HSDE: kappa + c^T x + b^T y + h^T z
            // Radius test scale (requests with the checks, or Stage B): the largest iterate norms in the solver's
            // coordinates. Embedding: iterates with tau >= 0.1 only (tau0 = 1); on an infeasible problem tau -> 0
            // and x / tau, y / tau run off along the certificate's companion ray, which is not a solution scale.
            if ((icr || hfc) && tau > 0 && std::isfinite(tau) && (!hsde || tau >= 0.1)) {
                double yn = y.norm() + zl.norm();
                for (int k = 0; k < nb; ++k) yn += Z[k].norm();
                xmax = std::max(xmax, x.norm() / tau);
                ymax = std::max(ymax, yn / tau);
            }
            if (hsde && !hfc) {
                // Infeasibility certificates (relative, as in CVXOPT's conelp). Requests with the checks also
                // apply the radius test (IpmSettings::cert_radius) here; without them this block is unchanged.
                const double ptol = std::max(settings_.feastol, 1e-8);
                if (dcost_raw > 0) {
                    Eigen::VectorXd ay = me_ ? Eigen::VectorXd(A_.transpose() * y) : Eigen::VectorXd::Zero(n_);
                    const double rn = (ay - Lz).norm();
                    if (rn / resx0 <= ptol * dcost_raw) {
                        if (icr && !(dcost_raw >= cert_radius * xmax * rn && cert_radius > 0)) ++info.radius_rejects;
                        else { info.primal_infeasible = true; info.status = "primal infeasible (certificate)"; x_ = x.cwiseProduct(dscale_); keep_ray(y, zl, Z); return info; }
                    }
                }
                if (pcost_raw < 0) {
                    Eigen::VectorXd sx = sl - tl; double s2 = sx.squaredNorm();
                    for (int k = 0; k < nb; ++k) s2 += (S[k] - Lblock(k, x)).squaredNorm();
                    const double ax = (A_ * x).norm();
                    if (std::max(ax / resy0, std::sqrt(s2) / resz0) <= ptol * -pcost_raw) {
                        if (icr && !(-pcost_raw >= cert_radius * ymax * std::max(ax, std::sqrt(s2)) && cert_radius > 0)) ++info.radius_rejects;
                        else { info.dual_infeasible = true; info.status = "dual infeasible (certificate)"; x_ = x.cwiseProduct(dscale_); return info; }
                    }
                }
            } else if (ic || hfc) {
                // The same tests on the live standard iterate (tau = 1): A^T y - L^* z = rx - c,
                // A x = ry + b, s - L x = rz + C. Guards: an absolute floor on the objective, it >= 1
                // (>= 2 with a single confirmation), cert_confirm consecutive passes, and a re-check
                // on the projected, unscaled certificate (certify()) before declaring.
                const double ptol = std::max(settings_.feastol, 1e-8);
                // (Homogeneous in the embedding: rx - tau c, ry + tau b, rz + tau C; tau = 1 here otherwise.)
                const double pr = (rx - tau * c_).norm() / resx0;
                double sr2 = (rzl + tau * Cl).squaredNorm();
                for (int k = 0; k < nb; ++k) sr2 += (rzb[k] + tau * Cb[k]).squaredNorm();
                const double dr = std::max((ry + tau * b_).norm() / resy0, std::sqrt(sr2) / resz0);
                double ynorm = y.norm() + zl.norm(), xnorm = x.norm() + sl.norm();
                for (int k = 0; k < nb; ++k) { ynorm += Z[k].norm(); xnorm += S[k].norm(); }
                prho = dcost_raw > 1e-8 * std::max(1.0, ynorm) ? pr / dcost_raw : 1e300;
                drho = -pcost_raw > 1e-8 * std::max(1.0, xnorm) ? dr / -pcost_raw : 1e300;
                info.min_cert_ratio = std::min(info.min_cert_ratio, std::min(prho, drho) / ptol);
                const int need = std::max(1, settings_.cert_confirm);
                if (it >= (need == 1 ? 2 : 1)) {
                    pcert = prho <= ptol ? pcert + 1 : 0;
                    dcert = drho <= ptol ? dcert + 1 : 0;
                    for (const bool primal : {true, false}) {
                        int& cnt = primal ? pcert : dcert;
                        if (cnt < need) continue;
                        if (!certify(primal, x, y, zl, Z, ptol, resx0, resy0, resz0, cert_radius * (primal ? xmax : ymax), info)) { cnt = 0; ++info.cert_rejects; continue; }
                        (primal ? info.primal_infeasible : info.dual_infeasible) = true;
                        info.status = hfc ? (primal ? "primal infeasible (certificate)" : "dual infeasible (certificate)")
                                          : (primal ? "primal infeasible (certificate, std)" : "dual infeasible (certificate, std)");
                        info.exit_path = hfc ? "hsde0-cert" : held ? "ray-cert" : "std-cert";
                        if (snap) info.held_iterations = it - snap->info.iterations;
                        x_ = x.cwiseProduct(dscale_);
                        if (primal) keep_ray(y, zl, Z);
                        return info;
                    }
                }
            }
            const double gap = gap_raw / (tau * tau), dcost = dcost_raw / tau, pcost = pcost_raw / tau;
            info.pres = std::max(std::sqrt(rz2) / resz0, ry.norm() / resy0) / tau;
            info.dres = rx.norm() / resx0 / tau;
            info.gap = gap;
            info.rel_gap = std::abs(pcost - dcost) / std::max(1.0, std::abs(pcost));
            info.objective = pcost * cscale_ + c0_;
            // Relative gap of the true objective (unscaled cost, including the
            // constant): what the caller sees. A large constant or cost scaling
            // otherwise hides a real objective error.
            const double true_obj = std::abs(pcost * cscale_ + c0_);
            const double relgap_scaled = pcost < 0 ? gap / -pcost : (dcost > 0 ? gap / dcost : 1e300);
            const double relgap = std::min(relgap_scaled, gap * cscale_ / std::max(1e-12, true_obj));
            (void)relgap_scaled;
            info.strict_converged = info.pres <= settings_.feastol && info.dres <= settings_.dual_feastol
                && (gap * cscale_ <= settings_.abstol || relgap <= settings_.reltol);
            if (iteration_callback_ && !snap) {
                if (diag_block_ >= 0 && diag_block_ < nb && tau > 0) {
                    const int k = diag_block_, d0 = diag_leading_;
                    const Eigen::MatrixXd Mx = Cb[k] + Lblock(k, x / tau), Ms = S[k] / tau;
                    const auto lmin = [](const Eigen::MatrixXd& M) {
                        return Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(0.5 * (M + M.transpose()), Eigen::EigenvaluesOnly).eigenvalues().minCoeff(); };
                    const auto schur = [&](const Eigen::MatrixXd& M) {
                        const int r = M.rows() - d0;
                        const Eigen::MatrixXd A = M.topLeftCorner(d0, d0), B = M.topRightCorner(d0, r), C = M.bottomRightCorner(r, r);
                        const Eigen::MatrixXd Sc = C - B.transpose() * A.ldlt().solve(B);
                        return Eigen::MatrixXd(0.5 * (Sc + Sc.transpose())); };
                    diag_.dimension = Mx.rows();
                    diag_.lmin_x = lmin(Mx); diag_.lmin_s = lmin(Ms);
                    if (d0 > 0 && d0 < Mx.rows()) {
                        const Eigen::MatrixXd Sx = schur(Mx), Ss = schur(Ms);
                        const auto ex = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Sx, Eigen::EigenvaluesOnly).eigenvalues();
                        diag_.schur_trace_x = Sx.trace(); diag_.schur_lmin_x = ex.minCoeff(); diag_.schur_lmax_x = ex.maxCoeff();
                        diag_.schur_trace_s = Ss.trace(); diag_.schur_lmin_s = lmin(Ss);
                    }
                }
                IpmInfo checkpoint = info;
                checkpoint.converged = info.strict_converged;
                checkpoint.status = info.strict_converged ? "optimal checkpoint" : "iterate";
                const Eigen::VectorXd physical_x = (x / tau).cwiseProduct(dscale_);
                const bool stop = iteration_callback_(physical_x, checkpoint, hsde);
                if (stop && !info.strict_converged) {
                    info.stopped = true; info.status = "stopped by callback"; save(); return info;
                }
            }
            // Best iterate so far (merit: worst tolerance ratio). Near the optimum the
            // residual floors can sit just above tolerance and later steps degrade.
            const double merit = std::max({info.pres / settings_.feastol, info.dres / settings_.dual_feastol,
                                           std::min(gap * cscale_ / settings_.abstol, relgap / settings_.reltol)});
            if (merit < best_merit && !snap) {
                best_merit = merit; best_pdgap = std::abs(pcost - dcost) / std::max(1.0, std::abs(pcost)); best_x = x / tau; best_info = info; best_y = y / tau; best_zl = zl / tau; best_Z = Z;
                for (auto& zb : best_Z) zb /= tau;
                best_it = it;
            }
            // No progress for 6 iterations near the optimum: stop and return the best iterate.
            if (it - best_it >= 6 && best_merit <= 100 && !snap) {
                info.status = "stagnated"; normalize(); x_ = x.cwiseProduct(dscale_); fallback(info); return info;
            }
            // Stall exit (infeasible restriction, e.g. a route cut that cannot hold):
            // primal residual no longer shrinking while the gap is still large.
            pres_hist.push_back(info.pres);
            // Inexact directions: a KKT residual 1000x below the current primal/dual residuals and
            // relative gap does not slow the iteration; tighter solves only cost time far from the optimum.
            refine_tol = std::max(kRefineTol, 1e-3 * std::min({info.pres, info.dres, relgap}));
            if (!std::getenv("IPM_NO_ADAPT_REFINE") && me_ > 0 && refine_level < 2 && it >= 4 && (info.pres > 0.5 * pres_hist[it - 2] || info.dres > settings_.dual_feastol && relgap < 1e-4)) refine_level = 2;
            // Infeasibility checks: a ray (the dual objective, or minus the primal objective, doubling on
            // each of the last 3 iterations while the other side's residual stagnates) whose certificate
            // ratio keeps falling (2x over 3 iterations) holds the stall exit below, so the standard
            // solve can finish the certificate (cap: iteration 30). The stall exit's state is kept; when
            // the ray ends or the cap is reached without a certificate it is restored and the stall exit
            // taken exactly as with the checks off (the held iterations are discarded). No ray: unchanged.
            bool hold = false;
            if (ic) {
                dcost_hist.push_back(dcost_raw); pcost_hist.push_back(pcost_raw); dres_hist.push_back(info.dres);
                prho_hist.push_back(prho); drho_hist.push_back(drho);
                if (settings_.ray_hold && !std::getenv("IPM_NO_RAY_HOLD") && it >= 4) {
                    const auto runaway = [&](const std::vector<double>& h, double sign) {
                        for (int j = it - 2; j <= it; ++j) if (!(sign * h[j] > 0 && sign * h[j] >= 2.0 * std::max(sign * h[j - 1], 1e-300))) return false;
                        return true;
                    };
                    const bool pray = runaway(dcost_hist, 1.0) && info.pres > 1e-3 && info.pres > 0.5 * pres_hist[it - 3];
                    const bool dray = runaway(pcost_hist, -1.0) && info.dres > 1e-3 && info.dres > 0.5 * dres_hist[it - 3];
                    const bool pfall = pray && prho_hist[it] <= 0.5 * prho_hist[it - 3];
                    const bool dfall = dray && drho_hist[it] <= 0.5 * drho_hist[it - 3];
                    hold = (pfall || dfall) && it < 30;
                    held = held || hold;
                }
            }
            if (snap && !hold) return stall_from_snap(it);
            if (!snap && !hsde && !std::getenv("IPM_NO_STALL") && it >= 15 && info.pres > 1e-3 && relgap > 1e-3 && info.pres > 0.9 * pres_hist[it - 5]) {
                if (ic && hold) {  // keep the stall exit's state and continue
                    snap.reset(new StallSnap{info, x, best_x, best_y, best_zl, best_Z, best_info, best_merit, best_pdgap, best_it});
                } else {
                    if (ic) info.exit_path = "stall15";
                    info.status = "stalled (likely infeasible)"; normalize(); x_ = x.cwiseProduct(dscale_); fallback(info); return info;
                }
            }
            if (info.strict_converged) {
                info.converged = true; info.status = "optimal"; save(); return info;
            }
            if (hsde && it > 5 && tau < 1e-10 * std::max(1.0, kappa)) { info.status = "tau -> 0 without certificate"; normalize(); x_ = x.cwiseProduct(dscale_); return info; }
            using PClock = tinysdp::PlanClock;
            const auto ms_since = [](PClock::time_point t) { return std::chrono::duration<double, std::milli>(PClock::now() - t).count(); };
            auto tp = PClock::now();
            const bool scaled = compute_scaling();
            info.t_scaling += ms_since(tp); tp = PClock::now();
            // Numerically singular S/Z and already within 10x of the tolerances (true
            // objective gap): accept rather than iterate on clamped scalings.
            if (scaled && singular && info.pres <= 10 * settings_.feastol && info.dres <= 10 * settings_.dual_feastol && relgap <= 10 * settings_.reltol) {
                info.converged = true; info.status = "optimal (singular)"; save(); return info;
            }
            const bool factored = scaled && factor(false);
            info.t_factor += ms_since(tp);
            if ((!scaled || !factored) && snap) return stall_from_snap(it);
            if (!scaled || !factored) {
                // Near the optimum S or Z can become numerically singular; accept a
                // near-optimal point (like CVXOPT's "unknown" with small residuals).
                const bool near = info.pres <= 1e3 * settings_.feastol && info.dres <= 1e3 * settings_.feastol && relgap <= 1e3 * settings_.reltol;
                info.converged = near; info.status = near ? "near optimal" : "numerical"; if (near) save(); else { normalize(); x_ = x.cwiseProduct(dscale_); fallback(info); }
                if (verbose) std::fprintf(stderr, "  stop it %d pres %.2e dres %.2e gap %.2e relgap %.2e (%s, scaled %d)\n", it, info.pres, info.dres, gap, relgap, fail_reason_.c_str(), int(scaled));
                return info;
            }
            if (verbose) std::fprintf(stderr, "  it %d pcost %.8g dcost %.8g gap %.2e pres %.2e dres %.2e tau %.3e kappa %.3e\n", it, pcost, dcost, gap, info.pres, info.dres, tau, kappa);
            if (verbose && ic) std::fprintf(stderr, "    cert rho_p %.2e rho_d %.2e hold %d\n", prho, drho, int(hold));
            // The same current-iterate disposition as a native factor failure;
            // an unsuccessful fallback never supplies a search direction.
            const auto arrow_direction_failure = [&]() -> IpmInfo {
                if (snap) return stall_from_snap(it);
                const bool near = info.pres <= 1e3 * settings_.feastol && info.dres <= 1e3 * settings_.feastol && relgap <= 1e3 * settings_.reltol;
                info.converged = near; info.status = near ? "near optimal" : "numerical";
                if (near) save(); else { normalize(); x_ = x.cwiseProduct(dscale_); fallback(info); }
                return info;
            };
            const double mu = hsde ? (gap_raw + tau * kappa) / (degree + 1) : gap / degree;
            // HSDE: the tau column of the KKT system, [-c; b; h], solved once per iteration.
            Eigen::VectorXd u1x, u1y(me_), u1zl(nl); std::vector<Eigen::MatrixXd> u1zb(nb);
            double u1_dot = 0;
            if (hsde) {
                kkt(-c_, b_, Cl, Cb, u1x, u1y, u1zl, u1zb);
                if (arrow_solve_failed) return arrow_direction_failure();
                u1_dot = c_.dot(u1x) + b_.dot(u1y) + Cl.dot(u1zl);
                for (int k = 0; k < nb; ++k) u1_dot += (Cb[k].cwiseProduct(u1zb[k])).sum();
            }
            double dtau = 0, dkappa = 0, dtau_a = 0, dkappa_a = 0;
            // Scaled search direction for a given complementarity rhs (eta = lambda o^{-1} r_lambda).
            // Returns alpha max.
            const auto direction = [&](double sigma, bool affine, Eigen::VectorXd& dsl_o, std::vector<Eigen::MatrixXd>& dsb_o,
                                        Eigen::VectorXd& dzl_o, std::vector<Eigen::MatrixXd>& dzb_o, Eigen::VectorXd& dx_o, Eigen::VectorXd& dy_o) {
                // r_lambda = -lambda o lambda + sigma mu e - (affine ? 0 : dsa o dza).
                for (int i = 0; i < nlp; ++i) {
                    double r = -laml[i] * laml[i] + sigma * mu - (affine ? 0.0 : dsl_a[i] * dzl_a[i]);
                    etal[i] = r / laml[i];
                }
                // SOC Jordan algebra: u o v = (u^T v, u0 v1 + v0 u1); lambda o^{-1}.
                const auto jprod = [](const Eigen::VectorXd& u, const Eigen::VectorXd& v) {
                    Eigen::VectorXd r(u.size()); r[0] = u.dot(v);
                    r.tail(u.size() - 1) = u[0] * v.tail(v.size() - 1) + v[0] * u.tail(u.size() - 1);
                    return r;
                };
                for (int c = 0; c < nsoc; ++c) {
                    const int p = socs_[c].dim, o = soff(c);
                    const double* l = laml.data() + o; double* r = soc_tmp.data();
                    // r = -(l o l) + sigma mu e - (ds_a o dz_a)
                    double ll = 0; for (int i = 0; i < p; ++i) ll += l[i] * l[i];
                    r[0] = -ll + sigma * mu;
                    for (int i = 1; i < p; ++i) r[i] = -2 * l[0] * l[i];
                    if (!affine) {
                        const double* a = dsl_a.data() + o; const double* bb = dzl_a.data() + o;
                        double ab = 0; for (int i = 0; i < p; ++i) ab += a[i] * bb[i];
                        r[0] -= ab;
                        for (int i = 1; i < p; ++i) r[i] -= a[0] * bb[i] + bb[0] * a[i];
                    }
                    double l1r1 = 0, l1l1 = 0; for (int i = 1; i < p; ++i) { l1r1 += l[i] * r[i]; l1l1 += l[i] * l[i]; }
                    double* e = etal.data() + o;
                    e[0] = (l[0] * r[0] - l1r1) / (l[0] * l[0] - l1l1);
                    for (int i = 1; i < p; ++i) e[i] = (r[i] - e[0] * l[i]) / l[0];
                }
                for (int k = 0; k < nb; ++k) {
                    const int d = blocks_[k].d;
                    Eigen::MatrixXd r = Eigen::MatrixXd::Zero(d, d);
                    r.diagonal() = -lam[k].array().square().matrix() + Eigen::VectorXd::Constant(d, sigma * mu);
                    if (!affine) r -= 0.5 * (dsb_a[k] * dzb_a[k] + dzb_a[k] * dsb_a[k]);
                    etab[k].resize(d, d);
                    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) etab[k](i, j) = 2 * r(i, j) / (lam[k][i] + lam[k][j]);
                }
                // KKT rhs: bx = -(1-sigma) rx, by = -(1-sigma) ry, bz = -(1-sigma) rz + W^T eta ... in G form:
                // G dx - W^T W dz = -rz' - W^T eta, with rz' = (1-sigma) rz.
                const double f = affine ? 1.0 : 1.0 - sigma;
                Eigen::VectorXd bzl(nl); std::vector<Eigen::MatrixXd> bzb(nb);
                for (int i = 0; i < nlp; ++i) bzl[i] = -f * rzl[i] - wl[i] * etal[i];
                for (int c = 0; c < nsoc; ++c) {
                    const int p = socs_[c].dim, o = soff(c); double* w = soc_tmp.data();
                    wq_raw(c, etal.data() + o, w);
                    for (int i = 0; i < p; ++i) bzl[o + i] = -f * rzl[o + i] - w[i];
                }
                for (int k = 0; k < nb; ++k) bzb[k] = -f * rzb[k] - R[k] * etab[k] * R[k].transpose();
                auto tk = PClock::now();
                kkt(-f * rx, -f * ry, bzl, bzb, dx_o, dy_o, dzl_o, dzb_o);
                if (arrow_solve_failed) return 0.0;
                double tstep_extra = 0;  // most negative d/v over tau, kappa
                if (hsde) {
                    // d = u0 + dtau * u1; dtau from the tau row and kappa's complementarity.
                    const double rk = -tau * kappa + sigma * mu - (affine ? 0.0 : dtau_a * dkappa_a);
                    double u0_dot = c_.dot(dx_o) + b_.dot(dy_o) + Cl.dot(dzl_o);
                    for (int k = 0; k < nb; ++k) u0_dot += (Cb[k].cwiseProduct(dzb_o[k])).sum();
                    const double dt = (-f * rtau - rk / tau - u0_dot) / (u1_dot - kappa / tau);
                    dx_o += dt * u1x; if (me_) dy_o += dt * u1y; dzl_o += dt * u1zl;
                    for (int k = 0; k < nb; ++k) dzb_o[k] += dt * u1zb[k];
                    const double dk = (rk - kappa * dt) / tau;
                    if (affine) { dtau_a = dt; dkappa_a = dk; } else { dtau = dt; dkappa = dk; }
                    tstep_extra = std::min(dt / tau, dk / kappa);
                }
                info.t_kkt += ms_since(tk); tk = PClock::now();
                // Scaled: dzbar = W dz, dsbar = eta - dzbar (stored in dzl_o/dsl_o as scaled quantities).
                double tmin = 0;
                for (int i = 0; i < nlp; ++i) {
                    const double dzs = wl[i] * dzl_o[i];
                    dsl_o[i] = etal[i] - dzs; dzl_o[i] = dzs;
                    tmin = std::min({tmin, dsl_o[i] / laml[i], dzs / laml[i]});
                }
                // SOC: largest alpha with lambda + alpha d in the cone (q(alpha) = |.|_J^2 >= 0).
                const auto soc_step = [](const double* l, const double* d, int p) {
                    double dd = 0, ld = 0, lll = 0;
                    for (int i = 1; i < p; ++i) { dd += d[i] * d[i]; ld += l[i] * d[i]; lll += l[i] * l[i]; }
                    const double a = d[0] * d[0] - dd;
                    const double b = l[0] * d[0] - ld;
                    const double c0 = l[0] * l[0] - lll;
                    double alpha = 1e300;
                    const double disc = b * b - a * c0;
                    if (std::abs(a) < 1e-300) { if (b < 0) alpha = -c0 / (2 * b); }
                    else if (disc >= 0) {
                        const double sq = std::sqrt(disc);
                        for (double root : {(-b - sq) / a, (-b + sq) / a}) if (root > 0) alpha = std::min(alpha, root);
                    }
                    if (d[0] < 0) alpha = std::min(alpha, -l[0] / d[0]);
                    return alpha;
                };
                for (int c = 0; c < nsoc; ++c) {
                    const int p = socs_[c].dim, o = soff(c);
                    double* dz = dzl_o.data() + o; double* ds = dsl_o.data() + o;
                    wq_raw(c, dz, dz);                               // dzbar = W dz (in place)
                    for (int i = 0; i < p; ++i) ds[i] = etal[o + i] - dz[i];
                    const double* l = laml.data() + o;
                    for (const double a : {soc_step(l, ds, p), soc_step(l, dz, p)}) if (a < 1e299) tmin = std::min(tmin, -1.0 / a);
                }
                for (int k = 0; k < nb; ++k) {
                    const Eigen::MatrixXd dzs = R[k].transpose() * dzb_o[k] * R[k];
                    dsb_o[k] = etab[k] - dzs; dzb_o[k] = dzs;
                    const Eigen::VectorXd is = lam[k].cwiseSqrt().cwiseInverse();
                    tmin = std::min(tmin, min_eig(is.asDiagonal() * dsb_o[k] * is.asDiagonal()));
                    tmin = std::min(tmin, min_eig(is.asDiagonal() * dzs * is.asDiagonal()));
                }
                info.t_step += ms_since(tk);
                tmin = std::min(tmin, tstep_extra);
                return tmin < 0 ? -1.0 / tmin : 1e300;
            };
            Eigen::VectorXd dxa, dya(me_);
            const double amax_a = direction(0.0, true, dsl_a, dsb_a, dzl_a, dzb_a, dxa, dya);
            if (arrow_solve_failed) return arrow_direction_failure();
            const double aa = std::min(1.0, amax_a);
            const double sigma = std::pow(1.0 - aa, 3);
            Eigen::VectorXd dxc, dyc(me_);
            std::vector<Eigen::MatrixXd> dsb_c(nb), dzb_c(nb);
            Eigen::VectorXd dsl_c(nl), dzl_c(nl);
            const double amax = direction(sigma, false, dsl_c, dsb_c, dzl_c, dzb_c, dxc, dyc);
            if (arrow_solve_failed) return arrow_direction_failure();
            const bool hf_step = hfc && settings_.hsde_first_std_step;  // Stage B: standard step rule
            const double step_frac = hsde ? (hf_step ? settings_.step : std::getenv("IPM_HSDE_STEP") ? std::atof(std::getenv("IPM_HSDE_STEP")) : std::min(settings_.step, 0.95)) : settings_.step;
            double alpha = std::min(1.0, step_frac * amax);
            // Unscale and update: ds = W^T dsbar, dz = W^{-1} dzbar.
            // Self-dual fallback: step back (halve alpha) if the update leaves a cone numerically
            // non-interior (the standard path is unchanged).
            const Eigen::VectorXd x0 = x, y0 = y, sl0 = sl, zl0 = zl;
            const std::vector<Eigen::MatrixXd> S0 = hsde ? S : std::vector<Eigen::MatrixXd>{}, Z0 = hsde ? Z : std::vector<Eigen::MatrixXd>{};
            const double tau0 = tau, kappa0 = kappa;
            for (int attempt = 0;; ++attempt) {
                x += alpha * dxc;
                if (me_) y += alpha * dyc;
                if (hsde) { tau += alpha * dtau; kappa += alpha * dkappa; }
                for (int i = 0; i < nlp; ++i) { sl[i] += alpha * wl[i] * dsl_c[i]; zl[i] += alpha * dzl_c[i] / wl[i]; }
                for (int c = 0; c < nsoc; ++c) {
                    const int p = socs_[c].dim, o = soff(c); double* w = soc_tmp.data();
                    wq_raw(c, dsl_c.data() + o, w); for (int i = 0; i < p; ++i) sl[o + i] += alpha * w[i];
                    wqinv_raw(c, dzl_c.data() + o, w); for (int i = 0; i < p; ++i) zl[o + i] += alpha * w[i];
                }
                for (int k = 0; k < nb; ++k) {
                    S[k] += alpha * R[k] * dsb_c[k] * R[k].transpose();
                    Z[k] += alpha * Rinv[k].transpose() * dzb_c[k] * Rinv[k];
                    S[k] = 0.5 * (S[k] + S[k].transpose()); Z[k] = 0.5 * (Z[k] + Z[k].transpose());
                }
                if (!hsde || hf_step || attempt >= 6) break;
                bool interior = tau > 0 && kappa > 0 && x.allFinite() && sl.allFinite() && zl.allFinite() && std::isfinite(tau);
                for (int i = 0; i < nlp && interior; ++i) interior = sl[i] > 0 && zl[i] > 0;
                for (int c = 0; c < nsoc && interior; ++c) { const Eigen::VectorXd a = cseg(sl, c), b2 = cseg(zl, c); interior = jnorm(a) > 0 && a[0] > 0 && jnorm(b2) > 0 && b2[0] > 0; }
                for (int k = 0; k < nb && interior; ++k) { interior = S[k].allFinite() && Z[k].allFinite() && Eigen::LLT<Eigen::MatrixXd>(S[k]).info() == Eigen::Success && Eigen::LLT<Eigen::MatrixXd>(Z[k]).info() == Eigen::Success; }
                if (interior) break;
                x = x0; y = y0; sl = sl0; zl = zl0; S = S0; Z = Z0; tau = tau0; kappa = kappa0;
                alpha *= 0.5;
            }
        }
        if (snap) return stall_from_snap(settings_.max_iterations);
        info.status = "max iterations";
        normalize();
        x_ = x.cwiseProduct(dscale_);
        fallback(info);
        return info;
    }
    // Re-check of a standard-path certificate before it is declared: the cone duals (primal case) or
    // L x (dual case) projected onto the cone, the variables unscaled (dscale_), and the relative test
    // and the absolute floor recomputed on that point. Declines when Ruiz equilibration scaled the
    // rows (no caller enables it; the embedding then decides as before).
    bool certify(bool primal, const Eigen::VectorXd& x, const Eigen::VectorXd& y, const Eigen::VectorXd& zl,
                 const std::vector<Eigen::MatrixXd>& Z, double ptol, double resx0, double resy0, double resz0, double radius, IpmInfo& info) {
        if (equilibrated_ || std::getenv("IPM_NO_STD_CERT")) return false;
        const int nlp = static_cast<int>(scalars_.size() + extra_.size());
        const int nl = static_cast<int>(zl.size()), nb = static_cast<int>(blocks_.size());
        const auto proj_vec = [&](Eigen::VectorXd v) {  // onto R+^nlp x SOCs
            for (int i = 0; i < nlp; ++i) v[i] = std::max(0.0, v[i]);
            for (const auto& sc : socs_) {
                auto u = v.segment(nlp + sc.offset, sc.dim);
                const double t = u[0], r = u.tail(sc.dim - 1).norm();
                if (r <= t) continue;
                if (r <= -t) { u.setZero(); continue; }
                const double a = 0.5 * (t + r);
                u[0] = a; u.tail(sc.dim - 1) *= a / r;
            }
            return v;
        };
        const auto proj_psd = [](const Eigen::MatrixXd& M) {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (M + M.transpose()));
            return Eigen::MatrixXd(es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() * es.eigenvectors().transpose());
        };
        // Scalar rows as a sparse matrix (L for vector cones), PSD blocks through their entry lists.
        const auto scalar = [&](int i) -> const Scalar& {
            if (i < static_cast<int>(scalars_.size())) return scalars_[i];
            if (i < nlp) return extra_[i - scalars_.size()];
            return soc_rows_[i - nlp];
        };
        if (primal) {
            const Eigen::VectorXd zp = proj_vec(zl);
            std::vector<Eigen::MatrixXd> Zp(nb);
            double d = -b_.dot(y), nrm = y.norm() + zp.norm();
            for (int i = 0; i < nl; ++i) d -= scalar(i).constant * zp[i];
            for (int k = 0; k < nb; ++k) { Zp[k] = proj_psd(Z[k]); d -= (blocks_[k].C.cwiseProduct(Zp[k])).sum(); nrm += Zp[k].norm(); }
            if (!(d > 0) || !(d > 1e-8 * std::max(1.0, nrm))) return false;
            Eigen::VectorXd r = me_ ? Eigen::VectorXd(A_.transpose() * y) : Eigen::VectorXd::Zero(n_);
            for (int i = 0; i < nl; ++i) for (const auto& [j, w] : scalar(i).terms) r[j] -= w * zp[i];
            for (int k = 0; k < nb; ++k) {
                const Block& b = blocks_[k];
                for (std::size_t t = 0; t < b.vars.size(); ++t) {
                    double a = 0;
                    for (const auto& e : b.entries[t]) a += e.w * (e.r == e.c ? Zp[k](e.r, e.c) : Zp[k](e.r, e.c) + Zp[k](e.c, e.r));
                    r[b.vars[t]] -= a;
                }
            }
            const double rn = r.cwiseQuotient(dscale_).norm();
            if (!(std::isfinite(d) && rn / resx0 <= ptol * d)) return false;
            // Radius: no feasible x with ||x|| < d / ||r||; require that to exceed radius.
            if (std::getenv("IPM_CERT_TRACE")) std::fprintf(stderr, "CERTTRACE p %d %.4e %d\n", info.iterations, d / rn / (radius > 0 ? radius : 1), int(hsde_first_));
            if (!(d >= radius * rn) || !(radius > 0)) { ++info.radius_rejects; return false; }
            return true;
        }
        // Dual: x with A x = 0, L x in K and c^T x < 0 (c^T x in the solver's cost scaling: stricter).
        const double cx = c_.dot(x);
        if (!(cx < 0) || !(-cx > 1e-8 * std::max(1.0, x.cwiseProduct(dscale_).norm()))) return false;
        Eigen::VectorXd lx = Eigen::VectorXd::Zero(nl);
        for (int i = 0; i < nl; ++i) for (const auto& [j, w] : scalar(i).terms) lx[i] += w * x[j];
        double dist2 = (lx - proj_vec(lx)).squaredNorm();
        for (int k = 0; k < nb; ++k) {
            const Block& b = blocks_[k];
            Eigen::MatrixXd X = Eigen::MatrixXd::Zero(b.d, b.d);
            for (std::size_t t = 0; t < b.vars.size(); ++t) for (const auto& e : b.entries[t]) { X(e.r, e.c) += e.w * x[b.vars[t]]; if (e.r != e.c) X(e.c, e.r) += e.w * x[b.vars[t]]; }
            dist2 += (X - proj_psd(X)).squaredNorm();
        }
        const double ax = me_ ? (A_ * x).norm() : 0.0;
        if (!(std::isfinite(dist2) && std::max(ax / resy0, std::sqrt(dist2) / resz0) <= ptol * -cx)) return false;
        // Radius: c^T x >= -||y|| ||A x|| - ||z|| dist(L x, K) for every dual feasible (y, z), so none has
        // ||y|| + ||z|| < -c^T x / max(||A x||, dist); require that to exceed radius.
        if (std::getenv("IPM_CERT_TRACE")) std::fprintf(stderr, "CERTTRACE d %d %.4e %d\n", info.iterations, -cx / std::max(ax, std::sqrt(dist2)) / (radius > 0 ? radius : 1), int(hsde_first_));
        if (!(-cx >= radius * std::max(ax, std::sqrt(dist2))) || !(radius > 0)) { ++info.radius_rejects; return false; }
        return true;
    }
    bool suspect_refine2_ = false;  // solve(): the embedding was entered on suspicion of infeasibility
    bool hsde_first_ = false;       // solve(): Stage B, the embedding run first
public:

    const Eigen::VectorXd& x() const { return x_; }
    // Warm start from the previous solve (theta > 0: minimum eigenvalue after lifting; 0 = cold).
    void set_warm_start(double theta) { warm_shift_ = theta; }
    void clear_warm_start() { has_last_ = false; }
    int num_variables() const { return n_; }
    // Read-only views for rigorous bounds (global B&B); copies of solver state, nothing here changes a solve.
    // Duals of the last saved iterate, model units, IPM signs (at optimality c = L^*(z) - A^T y). They belong to the
    // last solve() only when its info has converged || stopped; other exits keep an earlier solve's values. Equilibration
    // (off by default) would make them duals of the scaled rows. y: the A_ rows (model equalities, then zero cones).
    // zl: [scalar cones | extra rows (dual of the row divided by max_j |w_j|, see set_extra_rows) | SOC rows (offsets of
    // soc_layout() are relative to this block)]. Z: the PSD blocks in blocks_ order.
    bool has_dual() const { return has_last_; }
    const Eigen::VectorXd& dual_y() const { return last_y_; }
    const Eigen::VectorXd& dual_zl() const { return last_zl_; }
    const std::vector<Eigen::MatrixXd>& dual_Z() const { return last_Z_; }
    int num_scalar_cones() const { return static_cast<int>(scalars_.size()); }
    int num_extra_rows() const { return static_cast<int>(extra_.size()); }
    bool equilibrated() const { return equilibrated_; }
    std::vector<std::pair<int, int>> soc_layout() const {  // (offset, dim) per SOC cone, in model order
        std::vector<std::pair<int, int>> out;
        for (const auto& sc : socs_) out.push_back({sc.offset, sc.dim});
        return out;
    }
    // Primal-infeasibility ray of the last solve() / solve_hsde(): copies of the iterate (y, zl, Z) on which a primal
    // certificate test passed, taken where the solve returns primal_infeasible (embedding test; standard-path test after
    // certify()). Raw iterate as the tests read it: embedding values are not divided by tau, and certify()'s cone
    // projection is local and not kept (zl, Z are interior iterates, on which it is the identity up to rounding);
    // consumers project.
    // Never set for a dual-infeasibility certificate; cleared at the start of solve() and solve_hsde(). It belongs to the
    // returned info only when that has primal_infeasible (a polishing embedding run that solve() discards may leave one).
    bool has_ray() const { return has_ray_; }
    const Eigen::VectorXd& ray_y() const { return ray_y_; }
    const Eigen::VectorXd& ray_zl() const { return ray_zl_; }
    const std::vector<Eigen::MatrixXd>& ray_Z() const { return ray_Z_; }

private:
    // Ruiz equilibration: each cone's rows are scaled by one positive factor
    // (keeps the cone), variables by D (x = D x_hat), cost by 1 / cscale.
    void equilibrate() {
        dscale_ = Eigen::VectorXd::Ones(n_);
        cscale_ = 1.0;
        equilibrated_ = false;
        const bool forced = std::getenv("IPM_EQUIL") != nullptr;  // tuning: always equilibrate
        if ((!settings_.equilibrate && !forced) || std::getenv("IPM_NO_EQUIL")) return;
        // Only badly scaled problems (coefficient magnitudes spanning > 1e8, e.g. the
        // arm's exact-penalty rows): equilibration perturbs well-scaled ones and
        // their warm starts (planar pushing).
        double cmin = 1e300, cmax = 0;
        const auto acc = [&](double w) { const double a = std::abs(w); if (a > 0) { cmin = std::min(cmin, a); cmax = std::max(cmax, a); } };
        for (int r = 0; r < me_; ++r) for (int j = 0; j < n_; ++j) acc(A_(r, j));
        for (const auto& row : scalars_) for (const auto& t : row.terms) acc(t.second);
        for (const auto& row : soc_rows_) for (const auto& t : row.terms) acc(t.second);
        for (const auto& b : blocks_) for (const auto& list : b.entries) for (const auto& e : list) acc(e.w);
        if (!(cmax > 0) || (!forced && cmax / cmin < settings_.equilibrate_spread)) return;
        equilibrated_ = true;
        for (int pass = 0; pass < 10; ++pass) {
            // Rows.
            for (int r = 0; r < me_; ++r) { const double m = A_.row(r).cwiseAbs().maxCoeff(); if (m > 0) { const double f = 1 / std::sqrt(m); A_.row(r) *= f; b_[r] *= f; } }
            const auto scale_rows = [](std::vector<Scalar>& rows, std::size_t begin, std::size_t end) {
                double m = 0;
                for (std::size_t i = begin; i < end; ++i) for (const auto& t : rows[i].terms) m = std::max(m, std::abs(t.second));
                if (m <= 0) return;
                const double f = 1 / std::sqrt(m);
                for (std::size_t i = begin; i < end; ++i) { rows[i].constant *= f; for (auto& t : rows[i].terms) t.second *= f; }
            };
            for (std::size_t i = 0; i < scalars_.size(); ++i) scale_rows(scalars_, i, i + 1);
            for (const auto& sc : socs_) scale_rows(soc_rows_, sc.offset, sc.offset + sc.dim);
            for (auto& b : blocks_) {
                double m = 0;
                for (const auto& list : b.entries) for (const auto& e : list) m = std::max(m, std::abs(e.w));
                if (m <= 0) continue;
                const double f = 1 / std::sqrt(m);
                b.C *= f;
                for (auto& list : b.entries) for (auto& e : list) e.w *= f;
            }
            // Columns.
            Eigen::VectorXd cm = Eigen::VectorXd::Zero(n_);
            for (int r = 0; r < me_; ++r) for (int j = 0; j < n_; ++j) cm[j] = std::max(cm[j], std::abs(A_(r, j)));
            for (const auto& row : scalars_) for (const auto& [j, w] : row.terms) cm[j] = std::max(cm[j], std::abs(w));
            for (const auto& row : soc_rows_) for (const auto& [j, w] : row.terms) cm[j] = std::max(cm[j], std::abs(w));
            for (const auto& b : blocks_) for (std::size_t t = 0; t < b.vars.size(); ++t) for (const auto& e : b.entries[t]) cm[b.vars[t]] = std::max(cm[b.vars[t]], std::abs(e.w));
            Eigen::VectorXd f(n_);
            for (int j = 0; j < n_; ++j) f[j] = cm[j] > 0 ? 1 / std::sqrt(cm[j]) : 1.0;
            dscale_ = dscale_.cwiseProduct(f);
            for (int j = 0; j < n_; ++j) A_.col(j) *= f[j];
            for (auto& row : scalars_) for (auto& t : row.terms) t.second *= f[t.first];
            for (auto& row : soc_rows_) for (auto& t : row.terms) t.second *= f[t.first];
            for (auto& b : blocks_) for (std::size_t t = 0; t < b.vars.size(); ++t) for (auto& e : b.entries[t]) e.w *= f[b.vars[t]];
            c_ = c_.cwiseProduct(f);
        }
        const double cm = c_.cwiseAbs().maxCoeff();
        if (cm > 0) { cscale_ = std::max(1.0, cm); c_ /= cscale_; }
        // Refresh SOC dense coefficient blocks.
        for (auto& sc : socs_) {
            std::map<int, int> col;
            for (int i = 0; i < static_cast<int>(sc.vars.size()); ++i) col[sc.vars[i]] = i;
            sc.G.setZero();
            for (int r = 0; r < sc.dim; ++r) for (const auto& [v, w] : soc_rows_[sc.offset + r].terms) sc.G(r, col[v]) += w;
        }
    }
    // Hash of the full sparsity structure (rows' variables, cone layouts, equality pattern).
    std::uint64_t structure_signature() const {
        std::uint64_t h = 1469598103934665603ull;
        const auto mix = [&](std::uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
        mix(n_); mix(me_);
        for (const auto& r : scalars_) { mix(0xABC); for (const auto& t : r.terms) mix(std::uint64_t(t.first)); }
        for (const auto& sc : socs_) { mix(0xDEF); mix(sc.dim); for (int v : sc.vars) mix(std::uint64_t(v)); }
        for (const auto& b : blocks_) { mix(0x123); mix(b.d); for (std::size_t t = 0; t < b.vars.size(); ++t) { mix(std::uint64_t(b.vars[t])); for (const auto& e : b.entries[t]) mix(std::uint64_t(e.r * 97 + e.c)); } }
        for (int r = 0; r < me_; ++r) for (int j = 0; j < n_; ++j) if (A_(r, j) != 0) mix(std::uint64_t(r) * 131071ull + j);
        return h;
    }
    std::uint64_t signature_ = 0;
    Eigen::VectorXd dscale_;
    double cscale_ = 1.0;
    bool equilibrated_ = false;  // Ruiz row/column scaling applied (setup)
    // Primal regularization of H_ii. Mode (IPM_REG env, for tuning): 0 global eps*max|H|,
    // 1 per-variable eps*max(1,|H_ii|), 2 per-variable with floor eps*sqrt(max|H|), 3 floor 1e-3*eps*max|H|.
    double reg_of(double h, double dmax) const {
        static const int mode = std::getenv("IPM_REG") ? std::atoi(std::getenv("IPM_REG")) : kRegMode;
        const double e = settings_.regularization, a = std::abs(h);
        switch (mode) {
            case 0: return e * dmax;
            case 1: return e * std::max(1.0, a);
            case 2: return e * std::max({1.0, a, std::sqrt(dmax)});
            default: return e * std::max({1.0, a, 1e-3 * dmax});
        }
    }
    static constexpr int kRegMode = 2;
    static constexpr int kDenseLimit = 96;
    static constexpr double kRefineTol = 1e-12;  // relative KKT residual below which refinement stops early
    static constexpr double kEqRegularization = 1e-10;
    static constexpr int kMaskLimit = 3000;
    static constexpr double kDenseFraction = 0.25;
    // Lower-triangle CSC pattern of H (scalar rows, blocks, diagonal), analyzed once per structure.
    template<class ScalarAt>
    void build_pattern(int nl, const ScalarAt& scalar) {
        if (pattern_ready_ && pattern_rows_ == nl) return;
        ProfileTimer profile_timer(settings_.profile, profile_symbolic_ms_);
        const int N = n_ + me_;
        const auto lo = [](int a, int b) { return std::pair<int, int>(std::max(a, b), std::min(a, b)); };
        const int nlp = nl - static_cast<int>(soc_rows_.size());
        // Mark the lower-triangle pattern in a dense mask (N <= kMaskLimit), then build
        // CSC directly; a dense position map makes lookups O(1).
        const bool masked = N <= kMaskLimit;
        std::vector<char> mask;
        std::vector<Eigen::Triplet<double>> tr;
        const auto mark = [&](int a, int b2) {
            auto [r, c] = lo(a, b2);
            if (masked) mask[std::size_t(c) * N + r] = 1; else tr.push_back({r, c, 0.0});
        };
        if (masked) mask.assign(std::size_t(N) * N, 0);
        for (int i = 0; i < N; ++i) mark(i, i);
        for (int r = 0; r < me_; ++r) for (int j = 0; j < n_; ++j) if (A_(r, j) != 0) mark(n_ + r, j);
        for (int i = 0; i < nlp; ++i) { const auto& t = scalar(i).terms; for (std::size_t u = 0; u < t.size(); ++u) for (std::size_t v = 0; v <= u; ++v) mark(t[u].first, t[v].first); }
        for (const auto& sc : socs_) for (std::size_t u = 0; u < sc.vars.size(); ++u) for (std::size_t v = 0; v <= u; ++v) mark(sc.vars[u], sc.vars[v]);
        for (const auto& b : blocks_) for (std::size_t u = 0; u < b.vars.size(); ++u) for (std::size_t v = 0; v <= u; ++v) mark(b.vars[u], b.vars[v]);
        hs_.resize(N, N);
        std::vector<int> posmap;
        if (masked) {
            std::vector<int> outer(N + 1, 0), inner;
            posmap.assign(std::size_t(N) * N, -1);
            for (int c = 0; c < N; ++c) {
                for (int r = c; r < N; ++r) if (mask[std::size_t(c) * N + r]) { posmap[std::size_t(c) * N + r] = static_cast<int>(inner.size()); inner.push_back(r); }
                outer[c + 1] = static_cast<int>(inner.size());
            }
            hs_.resizeNonZeros(static_cast<Eigen::Index>(inner.size()));
            std::copy(outer.begin(), outer.end(), hs_.outerIndexPtr());
            std::copy(inner.begin(), inner.end(), hs_.innerIndexPtr());
            std::fill(hs_.valuePtr(), hs_.valuePtr() + inner.size(), 0.0);
        } else {
            hs_.setFromTriplets(tr.begin(), tr.end());
            hs_.makeCompressed();
        }
        const auto pos = [&](int a, int b2) {
            auto [r, c] = lo(a, b2);
            if (masked) return posmap[std::size_t(c) * N + r];
            const int* begin = hs_.innerIndexPtr() + hs_.outerIndexPtr()[c];
            const int* end = hs_.innerIndexPtr() + hs_.outerIndexPtr()[c + 1];
            return static_cast<int>(std::lower_bound(begin, end, r) - hs_.innerIndexPtr());
        };
        diag_pos_.resize(N);
        for (int i = 0; i < N; ++i) diag_pos_[i] = pos(i, i);
        a_pos_.clear();
        for (int r = 0; r < me_; ++r) for (int j = 0; j < n_; ++j) if (A_(r, j) != 0) a_pos_.push_back({pos(n_ + r, j), r * n_ + j});
        scalar_pos_.clear(); scalar_pos_ptr_.assign(nl + 1, 0);
        for (int i = 0; i < nlp; ++i) {
            const auto& t = scalar(i).terms;
            for (std::size_t u = 0; u < t.size(); ++u) for (std::size_t v = 0; v <= u; ++v) scalar_pos_.push_back(pos(t[u].first, t[v].first));
            scalar_pos_ptr_[i + 1] = static_cast<int>(scalar_pos_.size());
        }
        soc_pos_.assign(socs_.size(), {});
        for (std::size_t c = 0; c < socs_.size(); ++c) {
            const auto& vars = socs_[c].vars;
            for (std::size_t t = 0; t < vars.size(); ++t) for (std::size_t s2 = 0; s2 <= t; ++s2) soc_pos_[c].push_back(pos(vars[s2], vars[t]));
        }
        block_pos_.assign(blocks_.size(), {});
        for (std::size_t k = 0; k < blocks_.size(); ++k) {
            const auto& vars = blocks_[k].vars;
            for (std::size_t t = 0; t < vars.size(); ++t) for (std::size_t s2 = 0; s2 <= t; ++s2) block_pos_[k].push_back(pos(vars[s2], vars[t]));
        }
        if (me_) kfac_.analyzePattern(hs_); else hfac_sparse_.analyzePattern(hs_);
        if (settings_.arrow) {
            arrow_core_valid_ = false;
            for (const auto& block : blocks_) if (block.d == 29 && block.vars.size() == 434) {
                bool consecutive = true;
                for (int i = 0; i < 434; ++i) consecutive = consecutive && block.vars[i] == i;
                arrow_core_valid_ = arrow_core_valid_ || consecutive;
            }
            if (arrow_core_valid_ && me_) arrow_fac_.analyzePattern(hs_, 434, n_);
        }
        pattern_ready_ = true; pattern_rows_ = nl;
    }
    Eigen::SparseMatrix<double> hs_;
    Eigen::SparseMatrix<double, Eigen::RowMajor> gs_;
    Eigen::SparseMatrix<double> gst_;
    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> hfac_sparse_;
    // Quasi-definite KKT [H + reg I, A^T; A, -reg I] (equalities present): LDL^T without pivoting.
    ReusableLDLT kfac_;
    ArrowLDLT arrow_fac_;
    bool arrow_core_valid_ = false;
    std::vector<std::pair<int, int>> a_pos_;  // (value position, r * n + j)
    std::vector<int> diag_pos_, scalar_pos_, scalar_pos_ptr_;
    std::vector<std::vector<int>> block_pos_, soc_pos_;
    bool pattern_ready_ = false;
    int pattern_rows_ = -1;
    Eigen::MatrixXd work_b_;
    double warm_shift_ = 0;
    std::string fail_reason_;
    bool has_last_ = false;
    Eigen::VectorXd last_x_, last_y_, last_zl_;
    std::vector<Eigen::MatrixXd> last_Z_;
    bool has_ray_ = false;
    Eigen::VectorXd ray_y_, ray_zl_;
    std::vector<Eigen::MatrixXd> ray_Z_;
    void keep_ray(const Eigen::VectorXd& y, const Eigen::VectorXd& zl, const std::vector<Eigen::MatrixXd>& Z) {
        ray_y_ = y; ray_zl_ = zl; ray_Z_ = Z; has_ray_ = true;
    }
public:
    double chol_ms_ = 0, eq_ms_ = 0;
    double profile_symbolic_ms_ = 0, profile_factor_ms_ = 0;
    int profile_factorizations_ = 0;
    int reuse_hits_ = 0, reuse_misses_ = 0;
    int arrow_factorizations_ = 0, arrow_fallbacks_ = 0, arrow_dense_factors_ = 0;
    std::map<std::string, int> arrow_fallback_reasons_;
    int arrow_components() const { return arrow_eligible() ? arrow_fac_.components() : 0; }
    int arrow_max_component() const { return arrow_eligible() ? arrow_fac_.max_component() : 0; }
    bool arrow_eligible() const { return settings_.arrow && arrow_core_valid_ && me_ && arrow_fac_.eligible(); }
    long kkt_factor_nonzeros() const { return me_ && pattern_ready_ ? kfac_.factor_nonzeros() : -1; }
    std::size_t scheduled_operations() const { return kfac_.scheduled_operations(); }
    std::size_t contiguous_operations() const { return kfac_.contiguous_operations(); }
    long l_nonzeros() const { return pattern_ready_ ? static_cast<long>(hfac_sparse_.matrixL().nestedExpression().nonZeros()) : -1; }
    long h_nonzeros() const { return pattern_ready_ ? static_cast<long>(hs_.nonZeros()) : -1; }
private:
    struct ProfileTimer {
        bool enabled; double& accumulator; tinysdp::PlanClock::time_point start;
        ProfileTimer(bool on, double& acc) : enabled(on), accumulator(acc) { if (enabled) start = tinysdp::PlanClock::now(); }
        ~ProfileTimer() { if (enabled) accumulator += std::chrono::duration<double, std::milli>(tinysdp::PlanClock::now() - start).count(); }
    };
    struct Entry { int r, c; double w; };
    struct Scalar { double constant = 0; std::vector<std::pair<int, double>> terms; };
    struct SocCone { int offset = 0, dim = 0; std::vector<int> vars; Eigen::MatrixXd G; };  // G: dim x |vars| (rows' coefficients)
    // Rows of the SOC u (u0 >= |u_1:|) equivalent to a PSD cone, or empty:
    //   [a b; b c] >= 0          <=>  (a + c, a - c, 2b)       in SOC_3
    //   [a b^T; b a I] >= 0      <=>  (a, b)                   in SOC_d   (arrow)
    //   [a b^T; b I] >= 0        <=>  (a + 1, a - 1, 2b)       in SOC_{d+1}
    std::vector<Scalar> as_soc(const Model<double>& m, const typename Model<double>::Cone& cone, std::size_t off) const {
        const int d = cone.dimension;
        const auto Cc = [&](int r, int c) { return m.constants[off + std::size_t(c) * d + r]; };
        std::vector<std::map<int, double>> terms(std::size_t(d) * d);  // lower triangle (r >= c) at c*d+r
        for (int e = cone.begin; e < cone.end; ++e) {
            const auto& en = m.entries[e];
            const int r = en.index % d, c = en.index / d;
            if (r >= c) terms[std::size_t(c) * d + r][en.variable] += en.value;
        }
        const auto T = [&](int r, int c) -> const std::map<int, double>& { return terms[std::size_t(std::min(r, c)) * d + std::max(r, c)]; };
        const auto row = [&](double k, std::initializer_list<std::pair<double, std::pair<int, int>>> parts) {
            Scalar s; s.constant = k; std::map<int, double> acc;
            for (const auto& [w, rc] : parts) for (const auto& [v, a] : T(rc.first, rc.second)) acc[v] += w * a;
            for (const auto& [v, a] : acc) if (a != 0) s.terms.push_back({v, a});
            return s;
        };
        std::vector<Scalar> out;
        if (d == 2) {
            out.push_back(row(Cc(0, 0) + Cc(1, 1), {{1.0, {0, 0}}, {1.0, {1, 1}}}));
            out.push_back(row(Cc(0, 0) - Cc(1, 1), {{1.0, {0, 0}}, {-1.0, {1, 1}}}));
            out.push_back(row(2 * Cc(1, 0), {{2.0, {1, 0}}}));
            return out;
        }
        // Arrow [a b^T; b a I] >= 0  <=>  (a, b) in SOC_d (e.g. friction cones mu f_z >= |f_t|).
        {
            bool arrow = true;
            for (int i = 1; i < d && arrow; ++i) for (int k = 1; k <= i && arrow; ++k) {
                if (i == k) arrow = T(i, i) == T(0, 0) && std::abs(Cc(i, i) - Cc(0, 0)) <= 1e-14;
                else arrow = T(i, k).empty() && std::abs(Cc(i, k)) <= 1e-14;
            }
            if (arrow) {
                out.push_back(row(Cc(0, 0), {{1.0, {0, 0}}}));
                for (int i = 1; i < d; ++i) out.push_back(row(Cc(i, 0), {{1.0, {i, 0}}}));
                return out;
            }
        }
        for (int i = 1; i < d; ++i) for (int k = 1; k <= i; ++k)
            if (!T(i, k).empty() || std::abs(Cc(i, k) - (i == k ? 1.0 : 0.0)) > 1e-14) return {};
        out.push_back(row(Cc(0, 0) + 1, {{1.0, {0, 0}}}));
        out.push_back(row(Cc(0, 0) - 1, {{1.0, {0, 0}}}));
        for (int i = 1; i < d; ++i) out.push_back(row(2 * Cc(i, 0), {{2.0, {i, 0}}}));
        return out;
    }
    std::vector<Scalar> soc_rows_;
    std::vector<SocCone> socs_;
    struct Block { int d = 0; Eigen::MatrixXd C; std::vector<int> vars; std::vector<std::vector<Entry>> entries; };
    IpmSettings settings_;
    IterateCallback iteration_callback_;
    int diag_block_ = -1, diag_leading_ = 0;
    BlockDiagnostic diag_;
    int n_ = 0, me_ = 0;
    double c0_ = 0;
    bool ready_ = false;
    Eigen::VectorXd c_, b_, x_;
    Eigen::MatrixXd A_;
    std::vector<Scalar> scalars_, extra_;
    std::vector<Block> blocks_;
};

}  // namespace tinysdp::continuous::engine
