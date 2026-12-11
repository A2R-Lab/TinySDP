#pragma once

// TinySDP-CT engine: ADMM for affine SDPs with arrow structure,
//
//     minimize  c0 + c^T z
//     s.t.      A z = b,   F_k(z) = C_k + sum_j z_j F_kj  >= 0.
//
// The splitting, over-relaxation, and stopping test are those of the
// reference TinyContinuousSolver. The implementation differs in ways chosen
// for time-to-accuracy and for a later fixed-memory embedded build:
//
// 1. Arrow KKT. Variables split into a small common block (the trajectory
//    moment variables) and independent groups (one SOS certificate per
//    segment/obstacle pair). Group variables appear only in their own cones
//    and equality rows, so each group is eliminated exactly and the z-update
//    is one dense nc x nc Cholesky solve plus sparse per-group work. Storage
//    and work grow linearly with the number of obstacles.
// 2. Free penalty updates. With a linear objective the z-update system is
//    [rho F^T F, A^T; A, 0]; rescaling the multiplier shows the unit-rho
//    factorization serves every rho.
// 3. One-vector state. ADMM's slack and scaled dual are s = Pi(p) and
//    u = p - Pi(p) for the projection input p, so p alone is the fixed-point
//    variable. Safeguarded type-II Anderson acceleration runs on p.
// 4. Packed symmetric cones (svec, off-diagonals scaled by sqrt 2, so inner
//    products and hence iterates are unchanged) and PSD projections that
//    first try a Cholesky certificate, then warm-started Jacobi.
//
// Route halfspaces on common variables are rank-one terms on the nc x nc
// block. setup() and set_extra_rows() allocate; solve() does not.

#include <continuous/engine/dense.hpp>
#include <continuous/engine/projection.hpp>

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace tinysdp::continuous::engine {

template<class S>
struct Model {
    struct Entry { int variable = 0; int index = 0; S value = 0; };  // index = col*dim+row (full)
    struct Cone { int dimension = 0; int begin = 0; int end = 0; bool zero = false; };   // entry range; zero: 1x1 equality (value = 0)
    int num_variables = 0;
    int num_equalities = 0;
    S objective_constant = 0;
    std::vector<S> objective;   // n
    std::vector<S> Aeq;         // m x n, row major (or empty with aeq_entries)
    // Optional sparse equality matrix, used when Aeq is empty: (row, col,
    // value) triplets in any order; duplicates are summed.
    struct AeqEntry { int row = 0; int col = 0; S value = 0; };
    std::vector<AeqEntry> aeq_entries;
    // Optional: variables forced into the common block (e.g. trajectory
    // variables that are coupled only through equality rows and scalar
    // cones). Empty = detect automatically.
    std::vector<int> common_hint;
    std::vector<S> beq;         // m
    std::vector<Cone> cones;
    std::vector<Entry> entries; // symmetric coefficients; both triangles present
    std::vector<S> constants;   // concatenated column-major dim x dim blocks
    // Optional per-cone weight applied after equilibration (empty = 1). A
    // cone's scale acts as its own penalty relative to rho; e.g. derivative
    // bounds converge faster with a smaller weight than PSD cones.
    std::vector<S> cone_weights;
};

// value = constant + sum terms[i].second * z[terms[i].first] >= 0
template<class S>
struct ExtraRow {
    S constant = 0;
    std::vector<std::pair<int, S>> terms;
};

template<class S>
struct Settings {
    // Defaults from a cold-start sweep over 233 route SDPs (Case-C + hard
    // families); see tinysdp-ct-engine.md.
    S rho = S(0.5);
    S alpha = S(1.8);
    S absolute_tolerance = S(1e-9);
    S relative_tolerance = S(1e-8);
    int max_iterations = 20000;
    int check_interval = 10;
    bool adaptive_rho = false;
    S rho_min = S(1e-4), rho_max = S(1e4);
    S rho_threshold = S(5);
    int rho_min_interval = 50;
    int anderson_memory = 10;      // 0 disables acceleration
    S anderson_safeguard = S(1);   // accept if ||g_new|| <= safeguard * ||g_old||
    S anderson_regularization = S(1e-10);
    bool cholesky_shortcut = true;
    // Ruiz equilibration passes over variables, equality rows, and whole
    // cones (one scalar per cone keeps the PSD structure). 0 disables.
    int scaling_iterations = 10;
    int reorthonormalize_interval = 64;
    JacobiSettings<S> jacobi{};
};

struct Info {
    bool converged = false;
    bool valid = true;         // false after a numerical failure
    bool stopped = false;      // ended by the caller's stop predicate
    int iterations = 0;        // ADMM map evaluations, including rejected AA trials
    int anderson_accepted = 0, anderson_rejected = 0;
    int rho_updates = 0;
    double objective = std::numeric_limits<double>::infinity();
    double primal = std::numeric_limits<double>::infinity();
    double dual = std::numeric_limits<double>::infinity();
    double equality = std::numeric_limits<double>::infinity();
    double rho = 0;
};

template<class S>
class Solver {
public:
    // Iterate snapshot for route branching; restore before each child.
    struct State { std::vector<S> z, p; S rho = 0; };

    bool setup(const Model<S>& model, const Settings<S>& settings, int max_extra_rows = 8) {
        ready_ = false;
        error_.clear();
        settings_ = settings;
        n_ = model.num_variables;
        m_ = model.num_equalities;
        max_extra_ = std::max(0, max_extra_rows);
        if (!validate(model)) return false;
        pack_model(model);
        compute_scaling();
        apply_scaling();
        if (!detect_structure(model)) return false;
        allocate();
        if (!factor(model)) return false;
        extra_count_ = 0;
        std::fill(z_.begin(), z_.end(), S(0));
        rho_ = settings_.rho;
        ready_ = true;
        warm_start_primal(z_.data());
        return true;
    }

    // New data with the same sparsity pattern (receding-horizon updates:
    // state, goal, obstacle positions). Keeps the structure, the scaling from
    // setup(), rho, and the current iterate as a warm start; refactors. Extra
    // rows are cleared. Returns false (caller should setup()) if the pattern
    // changed.
    bool update(const Model<S>& model) {
        if (!ready_) return fail("update before setup");
        if (model.num_variables != n_ || model.num_equalities != m_
            || static_cast<int>(model.cones.size()) != base_cones_) return fail("model size changed");
        const auto variables = entry_variable_, indices = entry_index_, pointers = a_ptr_, columns = a_col_;
        if (!validate(model)) return false;
        pack_model(model);
        if (entry_variable_ != variables || entry_index_ != indices || a_ptr_ != pointers || a_col_ != columns) {
            ready_ = false;
            return fail("sparsity pattern changed");
        }
        apply_scaling();
        extra_entries_.clear();
        extra_count_ = 0;
        std::fill(extra_constant_.begin(), extra_constant_.end(), S(0));
        if (!factor(model)) { ready_ = false; return false; }
        for (int r = 0; r < max_extra_; ++r) p_[base_ns_ + r] = S(0);
        return true;
    }

    // Replace temporary halfspaces (common variables only). The base-cone
    // state is kept; each new row starts at its current affine value.
    bool set_extra_rows(const std::vector<ExtraRow<S>>& rows) {
        if (!ready_ || static_cast<int>(rows.size()) > max_extra_) return fail("too many extra rows");
        extra_entries_.clear();
        std::fill(extra_constant_.begin(), extra_constant_.end(), S(0));
        for (std::size_t r = 0; r < rows.size(); ++r) {
            // Row scale normalizes the largest scaled coefficient to one.
            S largest = 0;
            for (const auto& [variable, value] : rows[r].terms) {
                if (variable < 0 || variable >= n_ || common_position_[variable] < 0)
                    return fail("extra row touches a non-common variable");
                largest = std::max(largest, std::abs(value * var_scale_[variable]));
            }
            const S scale = largest > S(0) ? S(1) / largest : S(1);
            extra_scale_[r] = scale;
            inverse_slot_scale_[base_ns_ + r] = S(1) / scale;
            extra_constant_[r] = scale * rows[r].constant;
            for (const auto& [variable, value] : rows[r].terms)
                if (value != S(0))
                    extra_entries_.push_back({static_cast<int>(r), variable, scale * value * var_scale_[variable]});
        }
        extra_count_ = static_cast<int>(rows.size());
        // Ablation switches (off by default): ENGINE_NO_REUSE refactors every group on each new
        // set of route rows instead of reusing the per-group eliminations.
        static const bool no_reuse = std::getenv("ENGINE_NO_REUSE") != nullptr;
        if (!(no_reuse || dense_kkt() ? factor(Model<S>{}) : factor_common())) return false;
        for (int r = 0; r < max_extra_; ++r) p_[base_ns_ + r] = S(0);
        for (int r = 0; r < extra_count_; ++r) {
            S v = extra_constant_[r];
            for (const auto& e : extra_entries_) if (e.row == r) v += e.value * z_[e.variable];
            p_[base_ns_ + r] = v > S(0) ? v : S(0);
        }
        return true;
    }

    // p = Pi(F(z)): slack at the projection of z's affine value, zero dual.
    void warm_start_primal(const S* z) {
        for (int i = 0; i < n_; ++i) z_[i] = z[i] / var_scale_[i];
        affine(z_.data(), a_.data());
        for (int k = 0; k < active_cones(); ++k) project(k, a_.data() + offset(k), p_.data() + offset(k));
        for (int i = base_ns_ + extra_count_; i < ns_; ++i) p_[i] = S(0);
    }

    // Reset only the iterate to its setup() values (z = 0, slack = projection, zero dual, initial rho);
    // structure, scaling and factorization are kept. Used for the warm-start ablation.
    void reset_iterate() {
        std::fill(z_.begin(), z_.end(), S(0));
        rho_ = settings_.rho;
        warm_start_primal(z_.data());
    }

    State state() const { return {z_, p_, rho_}; }
    void set_state(const State& state) { z_ = state.z; p_ = state.p; rho_ = state.rho; }

    // Iterate in the caller's units, independent of this problem's scaling:
    // z, the cone slack s = Pi(p), and u = (cone multiplier) / rho, per packed
    // slot of the active cones. Transferable between problems with the same
    // layout (learned or library warm starts).
    struct UserState { std::vector<S> z, s, u; S rho = 0; };
    UserState user_state() {
        UserState out;
        out.z = z();
        out.rho = rho_;
        const int active = base_ns_ + extra_count_;
        out.s.assign(active, S(0));
        out.u.assign(active, S(0));
        for (int k = 0; k < active_cones(); ++k) project(k, p_.data() + offset(k), sp_.data() + offset(k));
        for (int i = 0; i < active; ++i) {
            const S inv = inverse_slot_scale_[i];
            out.s[i] = sp_[i] * inv;
            out.u[i] = (p_[i] - sp_[i]) / (inv * cost_scale_);
        }
        return out;
    }
    bool set_user_state(const UserState& state) {
        const int active = base_ns_ + extra_count_;
        if (static_cast<int>(state.z.size()) != n_ || static_cast<int>(state.s.size()) != active
            || static_cast<int>(state.u.size()) != active) return fail("user state size mismatch");
        const S dual_scale = state.rho > S(0) ? state.rho / rho_ : S(1);
        for (int i = 0; i < n_; ++i) z_[i] = state.z[i] / var_scale_[i];
        for (int i = 0; i < active; ++i) {
            const S inv = inverse_slot_scale_[i];
            p_[i] = state.s[i] / inv + cost_scale_ * dual_scale * state.u[i] * inv;
        }
        for (int i = active; i < ns_; ++i) p_[i] = S(0);
        return true;
    }

    Info solve(int iteration_limit = 0) {
        return solve(iteration_limit, [](const Solver&) { return false; });
    }

    // `stop(solver)` is called at every residual check that has not converged;
    // returning true ends the solve with z() at that iterate (for example once
    // a caller's own certificate accepts it, or at a deadline).
    template<class Stop>
    Info solve(int iteration_limit, Stop&& stop) {
        return solve_observed(iteration_limit, std::forward<Stop>(stop),
                              [](const Solver&, const Info&) {});
    }

    // Read-only observer at each residual checkpoint, including a converged
    // checkpoint and the final evaluation after an iteration-limit exit. The
    // observer receives the Info for this exact iterate; it must not mutate the
    // solver. This permits paired first-certificate/convergence measurements
    // while continuing the original solve. The existing stop predicate retains
    // its semantics and is only consulted at unconverged checkpoints.
    template<class Stop, class Observer>
    Info solve_observed(int iteration_limit, Stop&& stop, Observer&& observe) {
        Info info;
        if (!ready_) { info.valid = false; return info; }
        const int limit = iteration_limit > 0 ? iteration_limit : settings_.max_iterations;
        const int memory = max_memory_;
        aa_count_ = 0; aa_head_ = 0;
        bool have_previous = false, pending = false;
        S previous_residual = 0;
        int last_rho_update = 0;
        for (int iteration = 1; iteration <= limit; ++iteration) {
            const bool check = iteration == 1 || iteration % settings_.check_interval == 0
                || iteration == limit;
            Residuals res;
            if (!evaluate(check, res)) { info.valid = false; break; }
            info.iterations = iteration;
            S residual = 0;
            if (memory > 0) {
                for (int i = 0; i < ns_; ++i) {
                    g_[i] = tp_[i] - p_[i];
                    residual += g_[i] * g_[i];
                }
                residual = std::sqrt(residual);
                if (pending) {
                    if (!(residual <= settings_.anderson_safeguard * previous_residual)) {
                        ++info.anderson_rejected;
                        std::copy(fallback_.begin(), fallback_.end(), p_.begin());
                        aa_count_ = 0; aa_head_ = 0; have_previous = false; pending = false;
                        continue;
                    }
                    ++info.anderson_accepted;
                }
            }
            if (check) {
                record(res, info);
                info.converged = res.converged;
                observe(static_cast<const Solver&>(*this), static_cast<const Info&>(info));
                if (res.converged) break;
                if (stop(static_cast<const Solver&>(*this))) { info.stopped = true; break; }
                if (settings_.adaptive_rho && iteration - last_rho_update >= settings_.rho_min_interval) {
                    const S ratio = balance(res);
                    if (ratio > settings_.rho_threshold || ratio < S(1) / settings_.rho_threshold) {
                        const S next = std::clamp(rho_ * ratio, settings_.rho_min, settings_.rho_max);
                        if (next != rho_) {
                            // tp = s+ + u+ with s+ = sp_; rescale the scaled dual.
                            const S scale = rho_ / next;
                            for (int i = 0; i < ns_; ++i) tp_[i] = sp_[i] + (tp_[i] - sp_[i]) * scale;
                            rho_ = next;
                            ++info.rho_updates;
                            last_rho_update = iteration;
                            std::copy(tp_.begin(), tp_.end(), p_.begin());
                            aa_count_ = 0; aa_head_ = 0; have_previous = false; pending = false;
                            continue;
                        }
                    }
                }
            }
            if (memory == 0) { std::copy(tp_.begin(), tp_.end(), p_.begin()); continue; }
            if (have_previous) push_history();
            std::copy(p_.begin(), p_.end(), p_previous_.begin());
            std::copy(g_.begin(), g_.end(), g_previous_.begin());
            previous_residual = residual;
            have_previous = true;
            if (aa_count_ > 0 && extrapolate()) {
                std::copy(tp_.begin(), tp_.end(), fallback_.begin());
                pending = true;  // p_ holds the extrapolated point
            } else {
                std::copy(tp_.begin(), tp_.end(), p_.begin());
                pending = false;
            }
        }
        if (info.converged || info.stopped) {
            std::copy(tp_.begin(), tp_.end(), p_.begin());
        } else if (info.valid) {
            // Latest plain evaluation, with residuals, from the current input.
            Residuals res;
            if (evaluate(true, res)) {
                record(res, info);
                std::copy(tp_.begin(), tp_.end(), p_.begin());
                ++info.iterations;
                info.converged = res.converged;
                observe(static_cast<const Solver&>(*this), static_cast<const Info&>(info));
            } else info.valid = false;
        }
        info.rho = static_cast<double>(rho_);
        return info;
    }

    // Primal solution in the caller's (unscaled) variables.
    std::vector<S> z() const {
        std::vector<S> out(n_);
        for (int i = 0; i < n_; ++i) out[i] = var_scale_[i] * z_[i];
        return out;
    }
    S rho() const { return rho_; }
    int num_variables() const { return n_; }
    int common_size() const { return nc_; }
    int group_count() const { return static_cast<int>(groups_.size()); }
    int cone_space() const { return ns_; }
    const std::string& error() const { return error_; }
    // Residual / tolerance at the latest check (primal, dual): convergence-rate probes.
    double progress_primal() const { return progress_primal_; }
    double progress_dual() const { return progress_dual_; }
    // Persistent scalars: factorization, per-group data, iterates, AA history.
    std::size_t workspace_scalars() const {
        return base_hcc_.size() + mcc_.size() + 2 * kfactor_.size() + group_data_.size() + agc_.size() + gall_.size() + z_.size()
            + zc_.size() + rhs_.size() + h_.size() + v_.size() + p_.size() + tp_.size() + sp_.size()
            + a_.size() + y_.size() + q_.size() + scratch_.size() + g_.size() + p_previous_.size()
            + g_previous_.size() + fallback_.size() + dp_.size() + dg_.size() + gram_.size()
            + extra_constant_.size();
    }
    // Model scalars: packed cone data, objective, equalities (sparse).
    std::size_t model_scalars() const {
        return objective_.size() + beq_.size() + entry_value_.size() + constants_.size() + a_value_.size()
            + extra_entries_.capacity();
    }
    std::size_t index_ints() const {
        return entry_variable_.size() + entry_index_.size() + a_col_.size() + a_ptr_.size()
            + group_index_.size() + common_variables_.size();
    }

private:
    static constexpr int kMaxMemory = 16;
    using DenseMatrix = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
    using DenseVector = Eigen::Matrix<S, Eigen::Dynamic, 1>;
    struct Group {
        int nq = 0, me = 0;
        bool diagonal = true;
        int vars = 0, rows = 0;         // offsets into group_index_
        int q_ptr = 0, q_row = 0;       // CSC of Agq into group_index_ (nq+1, nnz)
        int q_val = 0, q_nnz = 0;       // values into group_data_
        int h = 0;                      // diagonal inverse (nq) or Cholesky (nq*nq)
        int le = 0;                     // me x me Cholesky of Agq H^-1 Agq^T
        int hs = 0, vs = 0;             // scratch offsets into h_ and v_
    };
    struct ExtraEntry { int row = 0; int variable = 0; S value = 0; };
    struct Residuals {
        S primal = 0, affine_norm = 0, slack_norm = 0;
        S dual = 0, dual_scale = 0, equality = 0, objective = 0;
        S primal_tolerance = 0, dual_tolerance = 0;
        S balance_primal = 0, balance_dual = 0;
        bool converged = false;
    };

    bool fail(const std::string& message) { error_ = message; return false; }
    double progress_primal_ = 0, progress_dual_ = 0;

    bool validate(const Model<S>& model) {
        if (n_ <= 0 || m_ < 0) return fail("empty model");
        if (static_cast<int>(model.objective.size()) != n_ || static_cast<int>(model.beq.size()) != m_
            || (static_cast<int>(model.Aeq.size()) != m_ * n_ && !(model.Aeq.empty() && (m_ == 0 || !model.aeq_entries.empty()))))
            return fail("inconsistent model sizes");
        for (const auto& e : model.aeq_entries)
            if (e.row < 0 || e.row >= m_ || e.col < 0 || e.col >= n_) return fail("invalid sparse equality entry");
        for (int v : model.common_hint) if (v < 0 || v >= n_) return fail("invalid common hint");
        int total = 0;
        for (const auto& cone : model.cones) {
            if (cone.dimension < 1 || cone.begin < 0 || cone.end < cone.begin
                || cone.end > static_cast<int>(model.entries.size())) return fail("invalid cone");
            for (int e = cone.begin; e < cone.end; ++e) {
                const auto& entry = model.entries[e];
                if (entry.variable < 0 || entry.variable >= n_ || entry.index < 0
                    || entry.index >= cone.dimension * cone.dimension) return fail("invalid cone entry");
            }
            total += cone.dimension * cone.dimension;
        }
        if (static_cast<int>(model.constants.size()) != total) return fail("invalid cone constants");
        if (!model.cone_weights.empty() && model.cone_weights.size() != model.cones.size())
            return fail("cone weights must match cones");
        for (S w : model.cone_weights) if (!(w > S(0))) return fail("cone weights must be positive");
        return true;
    }

    static int packed_size(int d) { return d * (d + 1) / 2; }
    // Packed position of (row, col) with row >= col, column-major lower triangle.
    static int packed_index(int d, int row, int col) { return col * d - col * (col - 1) / 2 + (row - col); }

    // svec storage: lower-triangle entries only, off-diagonals scaled by sqrt 2.
    void pack_model(const Model<S>& model) {
        const S root2 = std::sqrt(S(2));
        base_cones_ = static_cast<int>(model.cones.size());
        cone_dim_.resize(base_cones_);
        cone_zero_.assign(base_cones_, 0);
        cone_offset_.resize(base_cones_);
        base_ns_ = 0;
        for (int k = 0; k < base_cones_; ++k) {
            cone_dim_[k] = model.cones[k].dimension;
            cone_zero_[k] = model.cones[k].zero && model.cones[k].dimension == 1;
            cone_offset_[k] = base_ns_;
            base_ns_ += packed_size(cone_dim_[k]);
        }
        entry_variable_.clear(); entry_index_.clear(); entry_value_.clear(); entry_cone_.clear();
        constants_.assign(base_ns_, S(0));
        int full = 0;
        for (int k = 0; k < base_cones_; ++k) {
            const int d = cone_dim_[k];
            for (int col = 0; col < d; ++col)
                for (int row = col; row < d; ++row)
                    constants_[cone_offset_[k] + packed_index(d, row, col)] =
                        (row == col ? S(1) : root2) * model.constants[full + row + col * d];
            full += d * d;
            for (int e = model.cones[k].begin; e < model.cones[k].end; ++e) {
                const auto& entry = model.entries[e];
                const int row = entry.index % d, col = entry.index / d;
                if (row < col) continue;
                entry_variable_.push_back(entry.variable);
                entry_cone_.push_back(k);
                entry_index_.push_back(cone_offset_[k] + packed_index(d, row, col));
                entry_value_.push_back((row == col ? S(1) : root2) * entry.value);
            }
        }
        objective_ = model.objective;
        cone_weights_ = model.cone_weights;
        objective_constant_ = model.objective_constant;
        beq_ = model.beq;
        a_ptr_.assign(m_ + 1, 0); a_col_.clear(); a_value_.clear();
        if (model.Aeq.empty() && m_ > 0) {
            auto entries = model.aeq_entries;
            std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.row != b.row ? a.row < b.row : a.col < b.col; });
            for (std::size_t i = 0; i < entries.size();) {
                std::size_t j = i;
                S v = 0;
                while (j < entries.size() && entries[j].row == entries[i].row && entries[j].col == entries[i].col) v += entries[j++].value;
                if (v != S(0)) { a_col_.push_back(entries[i].col); a_value_.push_back(v); ++a_ptr_[entries[i].row + 1]; }
                i = j;
            }
            for (int r = 0; r < m_; ++r) a_ptr_[r + 1] += a_ptr_[r];
            return;
        }
        for (int r = 0; r < m_; ++r) {
            for (int c = 0; c < n_; ++c) {
                const S v = model.Aeq[static_cast<std::size_t>(r) * n_ + c];
                if (v != S(0)) { a_col_.push_back(c); a_value_.push_back(v); }
            }
            a_ptr_[r + 1] = static_cast<int>(a_col_.size());
        }
    }

    void compute_scaling() {
        var_scale_.assign(n_, S(1));
        cone_scale_.assign(base_cones_, S(1));
        row_scale_.assign(m_, S(1));
        const S lo = S(1e-4), hi = S(1e4);
        std::vector<S> column(n_), cone(base_cones_), row(m_);
        for (int pass = 0; pass < settings_.scaling_iterations; ++pass) {
            std::fill(column.begin(), column.end(), S(0));
            std::fill(cone.begin(), cone.end(), S(0));
            std::fill(row.begin(), row.end(), S(0));
            for (std::size_t e = 0; e < entry_value_.size(); ++e) {
                const S v = std::abs(cone_scale_[entry_cone_[e]] * var_scale_[entry_variable_[e]] * entry_value_[e]);
                column[entry_variable_[e]] = std::max(column[entry_variable_[e]], v);
                cone[entry_cone_[e]] = std::max(cone[entry_cone_[e]], v);
            }
            for (int r = 0; r < m_; ++r)
                for (int i = a_ptr_[r]; i < a_ptr_[r + 1]; ++i) {
                    const S v = std::abs(row_scale_[r] * var_scale_[a_col_[i]] * a_value_[i]);
                    column[a_col_[i]] = std::max(column[a_col_[i]], v);
                    row[r] = std::max(row[r], v);
                }
            for (int j = 0; j < n_; ++j)
                if (column[j] > S(0)) var_scale_[j] = std::clamp(var_scale_[j] / std::sqrt(column[j]), lo, hi);
            for (int k = 0; k < base_cones_; ++k)
                if (cone[k] > S(0)) cone_scale_[k] = std::clamp(cone_scale_[k] / std::sqrt(cone[k]), lo, hi);
            for (int r = 0; r < m_; ++r)
                if (row[r] > S(0)) row_scale_[r] = std::clamp(row_scale_[r] / std::sqrt(row[r]), lo, hi);
        }
        for (int k = 0; k < base_cones_ && k < static_cast<int>(cone_weights_.size()); ++k)
            cone_scale_[k] *= cone_weights_[k];
        S largest = 0;
        for (int j = 0; j < n_; ++j) largest = std::max(largest, std::abs(objective_[j] * var_scale_[j]));
        cost_scale_ = settings_.scaling_iterations > 0 && largest > S(0) ? std::clamp(S(1) / largest, lo, hi) : S(1);
        extra_scale_.assign(max_extra_, S(1));
    }

    void apply_scaling() {
        for (std::size_t e = 0; e < entry_value_.size(); ++e)
            entry_value_[e] *= cone_scale_[entry_cone_[e]] * var_scale_[entry_variable_[e]];
        inverse_slot_scale_.assign(base_ns_ + max_extra_, S(1));
        for (int k = 0; k < base_cones_; ++k) {
            const int size = packed_size(cone_dim_[k]);
            for (int i = 0; i < size; ++i) {
                constants_[cone_offset_[k] + i] *= cone_scale_[k];
                inverse_slot_scale_[cone_offset_[k] + i] = S(1) / cone_scale_[k];
            }
        }
        for (int r = 0; r < m_; ++r) {
            beq_[r] *= row_scale_[r];
            for (int i = a_ptr_[r]; i < a_ptr_[r + 1]; ++i) a_value_[i] *= row_scale_[r] * var_scale_[a_col_[i]];
        }
        for (int j = 0; j < n_; ++j) objective_[j] *= cost_scale_ * var_scale_[j];
    }

    static int find(std::vector<int>& parent, int i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    }

    bool detect_structure(const Model<S>& model) {
        std::vector<int> parent(n_);
        std::iota(parent.begin(), parent.end(), 0);
        for (const auto& cone : model.cones)
            for (int e = cone.begin + 1; e < cone.end; ++e) {
                const int a = find(parent, model.entries[cone.begin].variable);
                const int b = find(parent, model.entries[e].variable);
                if (a != b) parent[a] = b;
            }
        for (std::size_t i = 1; i < model.common_hint.size(); ++i) {
            const int a = find(parent, model.common_hint[0]), b = find(parent, model.common_hint[i]);
            if (a != b) parent[a] = b;
        }
        std::vector<int> component(n_);
        for (int v = 0; v < n_; ++v) component[v] = find(parent, v);
        std::vector<int> row_count(n_, 0), size(n_, 0);
        for (int v = 0; v < n_; ++v) ++size[component[v]];
        std::vector<char> seen(n_, 0);
        std::vector<int> touched;
        for (int r = 0; r < m_; ++r) {
            touched.clear();
            for (int i = a_ptr_[r]; i < a_ptr_[r + 1]; ++i) {
                const int c = component[a_col_[i]];
                if (!seen[c]) { seen[c] = 1; touched.push_back(c); }
            }
            for (int c : touched) { ++row_count[c]; seen[c] = 0; }
        }
        int common = component[model.common_hint.empty() ? 0 : model.common_hint[0]];
        for (int v = 0; v < n_ && model.common_hint.empty(); ++v) {
            const int c = component[v];
            if (row_count[c] > row_count[common]
                || (row_count[c] == row_count[common] && size[c] > size[common])) common = c;
        }
        std::vector<int> cluster(n_);
        std::iota(cluster.begin(), cluster.end(), 0);
        std::vector<int> row_anchor(m_, -1);
        for (int r = 0; r < m_; ++r)
            for (int i = a_ptr_[r]; i < a_ptr_[r + 1]; ++i) {
                const int v = a_col_[i];
                if (component[v] == common) continue;
                const int c = find(cluster, component[v]);
                if (row_anchor[r] < 0) row_anchor[r] = c;
                else {
                    const int a = find(cluster, row_anchor[r]);
                    if (a != c) cluster[a] = c;
                }
            }
        common_position_.assign(n_, -1);
        group_of_.assign(n_, -1);
        group_position_.assign(n_, -1);
        common_variables_.clear();
        std::vector<std::vector<int>> group_vars, group_rows;
        std::vector<int> group_id(n_, -1);
        for (int v = 0; v < n_; ++v) {
            if (component[v] == common) {
                common_position_[v] = static_cast<int>(common_variables_.size());
                common_variables_.push_back(v);
                continue;
            }
            const int c = find(cluster, component[v]);
            if (group_id[c] < 0) { group_id[c] = static_cast<int>(group_vars.size()); group_vars.emplace_back(); }
            group_of_[v] = group_id[c];
            group_position_[v] = static_cast<int>(group_vars[group_id[c]].size());
            group_vars[group_id[c]].push_back(v);
        }
        group_rows.resize(group_vars.size());
        for (int r = 0; r < m_; ++r) {
            if (row_anchor[r] < 0) return fail("equality row with only common variables is unsupported");
            group_rows[group_id[find(cluster, row_anchor[r])]].push_back(r);
        }
        nc_ = static_cast<int>(common_variables_.size());
        if (nc_ == 0) return fail("no common block");
        groups_.assign(group_vars.size(), Group{});
        group_index_.clear();
        for (std::size_t g = 0; g < groups_.size(); ++g) {
            Group& group = groups_[g];
            group.nq = static_cast<int>(group_vars[g].size());
            group.me = static_cast<int>(group_rows[g].size());
            if (group.me > group.nq) return fail("group has more rows than variables");
            group.vars = static_cast<int>(group_index_.size());
            group_index_.insert(group_index_.end(), group_vars[g].begin(), group_vars[g].end());
            group.rows = static_cast<int>(group_index_.size());
            group_index_.insert(group_index_.end(), group_rows[g].begin(), group_rows[g].end());
        }
        return true;
    }

    int dimension(int k) const { return k < base_cones_ ? cone_dim_[k] : 1; }
    int offset(int k) const { return k < base_cones_ ? cone_offset_[k] : base_ns_ + (k - base_cones_); }
    int active_cones() const { return base_cones_ + extra_count_; }

    void allocate() {
        ns_ = base_ns_ + max_extra_;
        int max_dim = 1, q_size = 0;
        for (int k = 0; k < base_cones_; ++k) { max_dim = std::max(max_dim, cone_dim_[k]); q_size += cone_dim_[k] * cone_dim_[k]; }
        max_dim_ = max_dim;
        // Group storage: CSC pattern of Agq, then dense blocks.
        int total = 0, hs = 0, vs = 0;
        for (auto& g : groups_) {
            g.q_ptr = static_cast<int>(group_index_.size());
            group_index_.push_back(0);
            std::vector<int> pattern;
            for (int i = 0; i < g.nq; ++i) {
                // Each push_back may reallocate, including the initial zero.
                // Keep these views only until the next group_index_ mutation.
                const int* vars = group_index_.data() + g.vars;
                const int* rows = group_index_.data() + g.rows;
                for (int r = 0; r < g.me; ++r) {
                    const int row = rows[r];
                    for (int j = a_ptr_[row]; j < a_ptr_[row + 1]; ++j)
                        if (a_col_[j] == vars[i]) { pattern.push_back(r); break; }
                }
                group_index_.push_back(static_cast<int>(pattern.size()));
            }
            g.q_row = static_cast<int>(group_index_.size());
            group_index_.insert(group_index_.end(), pattern.begin(), pattern.end());
            g.q_nnz = static_cast<int>(pattern.size());
            g.q_val = total; total += g.q_nnz;
            g.h = total; total += g.nq * g.nq;
            g.le = total; total += g.me * g.me;
            g.hs = hs; hs += g.nq;
            g.vs = vs; vs += g.me;
        }
        group_data_.assign(total, S(0));
        h_.assign(hs, S(0));
        v_.assign(vs, S(0));
        base_hcc_.assign(nc_ * nc_, S(0));
        mcc_.assign(nc_ * nc_, S(0));
        kfactor_.assign(nc_ * nc_, S(0));
        agc_.setZero(m_, nc_);
        gall_.setZero(m_, nc_);
        llt_ = Eigen::LLT<DenseMatrix>(nc_);
        zc_.assign(nc_, S(0));
        z_.assign(n_, S(0));
        rhs_.assign(n_, S(0));
        p_.assign(ns_, S(0));
        tp_.assign(ns_, S(0));
        sp_.assign(ns_, S(0));
        a_.assign(ns_, S(0));
        y_.assign(ns_, S(0));
        extra_constant_.assign(max_extra_, S(0));
        extra_entries_.reserve(static_cast<std::size_t>(max_extra_) * nc_);
        q_.assign(q_size, S(0));
        q_offset_.resize(base_cones_);
        int qo = 0;
        for (int k = 0; k < base_cones_; ++k) {
            const int d = cone_dim_[k];
            q_offset_[k] = qo;
            for (int i = 0; i < d; ++i) q_[qo + i + i * d] = S(1);
            qo += d * d;
        }
        // Projection scratch: 5 full d x d blocks; residual scratch: 2 n.
        scratch_.assign(5 * max_dim * max_dim + 2 * n_, S(0));
        max_memory_ = std::clamp(settings_.anderson_memory, 0, kMaxMemory);
        g_.assign(ns_, S(0));
        p_previous_.assign(ns_, S(0));
        g_previous_.assign(ns_, S(0));
        fallback_.assign(ns_, S(0));
        dp_.assign(static_cast<std::size_t>(max_memory_) * ns_, S(0));
        dg_.assign(static_cast<std::size_t>(max_memory_) * ns_, S(0));
        gram_.assign(static_cast<std::size_t>(max_memory_) * max_memory_, S(0));
        projection_calls_ = 0;
    }

    // Ablation (ENGINE_DENSE_KKT): solve the same KKT system with one dense LU of
    // [H A^T; A 0], ignoring the block structure. Iterates match the structured path to rounding.
    static bool dense_kkt() { static const bool on = std::getenv("ENGINE_DENSE_KKT") != nullptr; return on; }
    bool factor_dense() {
        using Mat = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
        Mat K = Mat::Zero(n_ + m_, n_ + m_);
        std::vector<std::vector<int>> by_index(base_ns_);
        for (std::size_t e = 0; e < entry_index_.size(); ++e) by_index[entry_index_[e]].push_back(static_cast<int>(e));
        for (const auto& list : by_index)
            for (int e1 : list)
                for (int e2 : list) K(entry_variable_[e1], entry_variable_[e2]) += entry_value_[e1] * entry_value_[e2];
        for (const auto& a : extra_entries_)
            for (const auto& b : extra_entries_)
                if (a.row == b.row) K(a.variable, b.variable) += a.value * b.value;
        for (int r = 0; r < m_; ++r)
            for (int i = a_ptr_[r]; i < a_ptr_[r + 1]; ++i) { K(n_ + r, a_col_[i]) = a_value_[i]; K(a_col_[i], n_ + r) = a_value_[i]; }
        dense_lu_.compute(K);
        return true;
    }

    // Unit-rho factorization: groups, then the common block.
    bool factor(const Model<S>& model_unused) {
        if (dense_kkt()) {   // keep the structured factors too (the self-check compares against them)
            if (!factor_structured(model_unused)) return false;
            return factor_dense();
        }
        return factor_structured(model_unused);
    }
    bool factor_structured(const Model<S>&) {
        std::vector<S> scaled(static_cast<std::size_t>(m_) * n_, S(0));
        for (int r = 0; r < m_; ++r)
            for (int i = a_ptr_[r]; i < a_ptr_[r + 1]; ++i)
                scaled[static_cast<std::size_t>(r) * n_ + a_col_[i]] = a_value_[i];
        std::fill(base_hcc_.begin(), base_hcc_.end(), S(0));
        for (auto& g : groups_)
            std::fill(group_data_.begin() + g.h, group_data_.begin() + g.h + g.nq * g.nq, S(0));
        // F^T F from packed entries: entries sharing a packed index pair up.
        {
            std::vector<std::vector<int>> by_index(base_ns_);
            for (std::size_t e = 0; e < entry_index_.size(); ++e) by_index[entry_index_[e]].push_back(static_cast<int>(e));
            for (const auto& list : by_index)
                for (int e1 : list)
                    for (int e2 : list) {
                        const int a = entry_variable_[e1], b = entry_variable_[e2];
                        const S product = entry_value_[e1] * entry_value_[e2];
                        if (common_position_[a] >= 0) {
                            base_hcc_[common_position_[a] + common_position_[b] * nc_] += product;
                        } else {
                            const Group& g = groups_[group_of_[a]];
                            group_data_[g.h + group_position_[a] + group_position_[b] * g.nq] += product;
                        }
                    }
        }
        std::fill(mcc_.begin(), mcc_.end(), S(0));
        std::vector<S> column(std::max(1, n_)), dense(std::max(1, n_));
        for (auto& g : groups_) {
            S* h = group_data_.data() + g.h;
            const int* vars = group_index_.data() + g.vars;
            const int* rows = group_index_.data() + g.rows;
            const int* ptr = group_index_.data() + g.q_ptr;
            const int* qrow = group_index_.data() + g.q_row;
            S* qval = group_data_.data() + g.q_val;
            g.diagonal = true;
            for (int j = 0; j < g.nq && g.diagonal; ++j)
                for (int i = 0; i < g.nq; ++i)
                    if (i != j && h[i + j * g.nq] != S(0)) { g.diagonal = false; break; }
            if (g.diagonal) {
                for (int i = 0; i < g.nq; ++i) {
                    if (!(h[i + i * g.nq] > S(0))) return fail("group Hessian is singular");
                    column[i] = S(1) / h[i + i * g.nq];
                }
                std::fill(h, h + g.nq * g.nq, S(0));
                std::copy(column.begin(), column.begin() + g.nq, h);
            } else if (!cholesky_factor(h, g.nq)) return fail("group Hessian is not positive definite");
            // Agq values in CSC order and dense Agc.
            for (int i = 0; i < g.nq; ++i)
                for (int j = ptr[i]; j < ptr[i + 1]; ++j)
                    qval[j] = scaled[static_cast<std::size_t>(rows[qrow[j]]) * n_ + vars[i]];
            for (int r = 0; r < g.me; ++r)
                for (int i = 0; i < nc_; ++i)
                    agc_(g.vs + r, i) = scaled[static_cast<std::size_t>(rows[r]) * n_ + common_variables_[i]];
            // E = Agq H^-1 Agq^T, one Agq row (transposed) at a time.
            S* le = group_data_.data() + g.le;
            for (int c = 0; c < g.me; ++c) {
                std::fill(dense.begin(), dense.begin() + g.nq, S(0));
                for (int i = 0; i < g.nq; ++i)
                    for (int j = ptr[i]; j < ptr[i + 1]; ++j)
                        if (qrow[j] == c) dense[i] = qval[j];
                group_hessian_solve(g, dense.data());
                for (int r = 0; r < g.me; ++r) column[r] = S(0);
                for (int i = 0; i < g.nq; ++i)
                    for (int j = ptr[i]; j < ptr[i + 1]; ++j) column[qrow[j]] += qval[j] * dense[i];
                for (int r = 0; r < g.me; ++r) le[r + c * g.me] = column[r];
            }
            if (!cholesky_factor(le, g.me)) return fail("group equality Schur complement is singular");
            // G = E^-1 Agc; M += Agc^T G.
            for (int c = 0; c < nc_; ++c) {
                for (int r = 0; r < g.me; ++r) column[r] = agc_(g.vs + r, c);
                cholesky_solve(le, g.me, column.data());
                for (int r = 0; r < g.me; ++r) gall_(g.vs + r, c) = column[r];
            }
        }
        Eigen::Map<DenseMatrix>(mcc_.data(), nc_, nc_).noalias() = agc_.transpose() * gall_;
        return factor_common();
    }

    Eigen::PartialPivLU<Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>> dense_lu_;
    bool factor_common() {
        for (int i = 0; i < nc_ * nc_; ++i) kfactor_[i] = base_hcc_[i] + mcc_[i];
        for (const auto& a : extra_entries_)
            for (const auto& b : extra_entries_)
                if (a.row == b.row)
                    kfactor_[common_position_[a.variable] + common_position_[b.variable] * nc_] += a.value * b.value;
        llt_.compute(Eigen::Map<const DenseMatrix>(kfactor_.data(), nc_, nc_));
        if (llt_.info() != Eigen::Success) return fail("common KKT block is not positive definite");
        return true;
    }

    void group_hessian_solve(const Group& g, S* x) const {
        const S* h = group_data_.data() + g.h;
        if (g.diagonal) for (int i = 0; i < g.nq; ++i) x[i] *= h[i];
        else cholesky_solve(h, g.nq, x);
    }

    // Solve [H A^T; A 0][z; mu] = [r; b] (unit rho), r in rhs_, z into z_.
    void kkt_solve() {
        if (dense_kkt()) {
            using Vec = Eigen::Matrix<S, Eigen::Dynamic, 1>;
            Vec b(n_ + m_);
            for (int i = 0; i < n_; ++i) b[i] = rhs_[i];
            for (int r = 0; r < m_; ++r) b[n_ + r] = beq_[r];
            const Vec x = dense_lu_.solve(b);
            static const bool check = std::getenv("ENGINE_KKT_CHECK") != nullptr;
            if (check) {   // compare with the structured solve once per call (debug only)
                kkt_solve_structured();
                S err = 0, mag = 0;
                for (int i = 0; i < n_; ++i) { err = std::max(err, std::abs(z_[i] - x[i])); mag = std::max(mag, std::abs(z_[i])); }
                static int printed = 0;
                if (printed < 5) { std::fprintf(stderr, "dense-vs-structured KKT: max |dz| %.3e (max |z| %.3e)\n", double(err), double(mag)); ++printed; }
            }
            for (int i = 0; i < n_; ++i) z_[i] = x[i];
            return;
        }
        kkt_solve_structured();
    }
    void kkt_solve_structured() {
        for (int i = 0; i < nc_; ++i) zc_[i] = rhs_[common_variables_[i]];
        for (const auto& g : groups_) {
            S* h = h_.data() + g.hs;
            S* v = v_.data() + g.vs;
            const int* vars = group_index_.data() + g.vars;
            const int* rows = group_index_.data() + g.rows;
            const int* ptr = group_index_.data() + g.q_ptr;
            const int* qrow = group_index_.data() + g.q_row;
            const S* qval = group_data_.data() + g.q_val;
            for (int i = 0; i < g.nq; ++i) h[i] = rhs_[vars[i]];
            group_hessian_solve(g, h);
            for (int r = 0; r < g.me; ++r) v[r] = -beq_[rows[r]];
            for (int i = 0; i < g.nq; ++i) {
                const S hi = h[i];
                for (int j = ptr[i]; j < ptr[i + 1]; ++j) v[qrow[j]] += qval[j] * hi;
            }
            cholesky_solve(group_data_.data() + g.le, g.me, v);
        }
        Eigen::Map<DenseVector> zc(zc_.data(), nc_);
        Eigen::Map<DenseVector> stacked(v_.data(), m_);
        zc.noalias() -= agc_.transpose() * stacked;
        llt_.solveInPlace(zc);
        stacked.noalias() += gall_ * zc;
        for (int i = 0; i < nc_; ++i) z_[common_variables_[i]] = zc_[i];
        S* work = scratch_.data() + 5 * max_dim_ * max_dim_;
        for (const auto& g : groups_) {
            const S* h = h_.data() + g.hs;
            S* v = v_.data() + g.vs;
            const int* vars = group_index_.data() + g.vars;
            const int* ptr = group_index_.data() + g.q_ptr;
            const int* qrow = group_index_.data() + g.q_row;
            const S* qval = group_data_.data() + g.q_val;
            // z_g = h - H^-1 Agq^T mu.
            for (int i = 0; i < g.nq; ++i) {
                S dot = 0;
                for (int j = ptr[i]; j < ptr[i + 1]; ++j) dot += qval[j] * v[qrow[j]];
                work[i] = dot;
            }
            group_hessian_solve(g, work);
            for (int i = 0; i < g.nq; ++i) z_[vars[i]] = h[i] - work[i];
        }
    }

    // a = F(z) in packed coordinates over active cones.
    void affine(const S* z, S* a) const {
        std::copy(constants_.begin(), constants_.end(), a);
        const std::size_t count = entry_value_.size();
        for (std::size_t e = 0; e < count; ++e) a[entry_index_[e]] += entry_value_[e] * z[entry_variable_[e]];
        for (int r = 0; r < extra_count_; ++r) a[base_ns_ + r] = extra_constant_[r];
        for (const auto& e : extra_entries_) a[base_ns_ + e.row] += e.value * z[e.variable];
    }

    // out = F^T y.
    void adjoint(const S* y, S* out) const {
        std::fill(out, out + n_, S(0));
        const std::size_t count = entry_value_.size();
        for (std::size_t e = 0; e < count; ++e) out[entry_variable_[e]] += entry_value_[e] * y[entry_index_[e]];
        for (const auto& e : extra_entries_) out[e.variable] += e.value * y[base_ns_ + e.row];
    }

    // Packed projection onto the PSD cone.
    bool project(int k, const S* in, S* out) {
        const int d = dimension(k);
        if (d == 1) { out[0] = (in[0] > S(0) && !(k < base_cones_ && cone_zero_[k])) ? in[0] : S(0); return true; }
        const S root2 = std::sqrt(S(2)), half_root2 = S(1) / root2;
        S* full = scratch_.data();
        S* result = full + max_dim_ * max_dim_;
        S* b = result + max_dim_ * max_dim_;
        S* t = b + max_dim_ * max_dim_;
        for (int col = 0; col < d; ++col) {
            full[col + col * d] = in[packed_index(d, col, col)];
            for (int row = col + 1; row < d; ++row)
                full[row + col * d] = full[col + row * d] = half_root2 * in[packed_index(d, row, col)];
        }
        if (settings_.cholesky_shortcut) {
            std::copy(full, full + d * d, t);
            if (cholesky_factor(t, d)) {  // strictly PD: projection is the identity
                std::copy(in, in + packed_size(d), out);
                return true;
            }
        }
        S* q = q_.data() + q_offset_[k];
        int sweeps = project_psd_jacobi(full, q, result, b, t, d, settings_.jacobi);
        if (settings_.reorthonormalize_interval > 0
            && ++projection_calls_ % settings_.reorthonormalize_interval == 0) reorthonormalize(q, d);
        if (sweeps < 0) {
            std::fill(q, q + d * d, S(0));
            for (int i = 0; i < d; ++i) q[i + i * d] = S(1);
            sweeps = project_psd_jacobi(full, q, result, b, t, d, settings_.jacobi);
            if (sweeps < 0) return false;
        }
        for (int col = 0; col < d; ++col) {
            out[packed_index(d, col, col)] = result[col + col * d];
            for (int row = col + 1; row < d; ++row) out[packed_index(d, row, col)] = root2 * result[row + col * d];
        }
        return true;
    }

    // One ADMM map evaluation p_ -> tp_. On checks also computes
    // s+ = Pi(tp) into sp_ and the reference residuals.
    bool evaluate(bool check, Residuals& res) {
        const int active_ns = base_ns_ + extra_count_;
        S* s = y_.data();  // reuse: s = Pi(p) first, then y = C + p - 2 s in place
        for (int k = 0; k < active_cones(); ++k)
            if (!project(k, p_.data() + offset(k), s + offset(k))) return false;
        // tp temporarily holds s (needed for the relaxation below).
        std::copy(s, s + active_ns, tp_.data());
        for (int i = 0; i < active_ns; ++i) {
            const S c = i < base_ns_ ? constants_[i] : extra_constant_[i - base_ns_];
            y_[i] = c + p_[i] - S(2) * s[i];
        }
        adjoint(y_.data(), rhs_.data());
        const S inverse_rho = S(1) / rho_;
        for (int i = 0; i < n_; ++i) rhs_[i] = -objective_[i] * inverse_rho - rhs_[i];
        kkt_solve();
        for (int i = 0; i < n_; ++i) if (!std::isfinite(z_[i])) return false;
        affine(z_.data(), a_.data());
        const S alpha = settings_.alpha;
        for (int i = 0; i < active_ns; ++i) {
            const S si = tp_[i];
            tp_[i] = alpha * a_[i] + (S(1) - alpha) * si + (p_[i] - si);
            y_[i] = si;  // keep s for the dual residual
        }
        for (int i = active_ns; i < ns_; ++i) tp_[i] = S(0);
        if (!check) return true;
        for (int k = 0; k < active_cones(); ++k)
            if (!project(k, tp_.data() + offset(k), sp_.data() + offset(k))) return false;
        // Residuals in the caller's units (the reference solver's test) and,
        // for rho balancing, in the scaled problem.
        S primal = 0, affine_norm = 0, slack_norm = 0, scaled_primal = 0, scaled_affine = 0, scaled_slack = 0;
        for (int i = 0; i < active_ns; ++i) {
            const S r = a_[i] - sp_[i], w = inverse_slot_scale_[i];
            scaled_primal += r * r; scaled_affine += a_[i] * a_[i]; scaled_slack += sp_[i] * sp_[i];
            primal += w * w * r * r; affine_norm += w * w * a_[i] * a_[i]; slack_norm += w * w * sp_[i] * sp_[i];
            y_[i] = sp_[i] - y_[i];  // s+ - s
        }
        S* adj = scratch_.data() + 5 * max_dim_ * max_dim_;
        adjoint(y_.data(), adj);
        S dual_change = 0, scaled_change = 0;
        for (int i = 0; i < n_; ++i) {
            scaled_change += adj[i] * adj[i];
            const S v = adj[i] / var_scale_[i];
            dual_change += v * v;
        }
        for (int i = 0; i < active_ns; ++i) y_[i] = tp_[i] - sp_[i];  // u+
        adjoint(y_.data(), adj);
        S dual_scale = 0, scaled_scale = 0;
        for (int i = 0; i < n_; ++i) {
            scaled_scale += adj[i] * adj[i];
            const S v = adj[i] / var_scale_[i];
            dual_scale += v * v;
        }
        S equality = 0;
        for (int r = 0; r < m_; ++r) {
            S v = -beq_[r];
            for (int i = a_ptr_[r]; i < a_ptr_[r + 1]; ++i) v += a_value_[i] * z_[a_col_[i]];
            equality = std::max(equality, std::abs(v) / row_scale_[r]);
        }
        S objective = 0;
        for (int i = 0; i < n_; ++i) objective += objective_[i] * z_[i];
        const S multiplier = rho_ / cost_scale_;  // scaled u -> unscaled cone multiplier
        res.primal = std::sqrt(primal);
        res.affine_norm = std::sqrt(affine_norm);
        res.slack_norm = std::sqrt(slack_norm);
        res.dual = multiplier * std::sqrt(dual_change);
        res.dual_scale = multiplier * std::sqrt(dual_scale);
        res.equality = equality;
        res.objective = objective_constant_ + objective / cost_scale_;
        const S tiny = std::numeric_limits<S>::min() * S(1e6);
        S objective_norm = 0;
        for (S c : objective_) objective_norm += c * c;
        res.balance_primal = std::sqrt(scaled_primal) / std::max({std::sqrt(scaled_affine), std::sqrt(scaled_slack), tiny});
        res.balance_dual = std::sqrt(scaled_change) / std::max({std::sqrt(scaled_scale), std::sqrt(objective_norm) / rho_, tiny});
        // Tolerance scales with the full-matrix entry count, as in the reference.
        res.primal_tolerance = std::sqrt(S(full_entries())) * settings_.absolute_tolerance
            + settings_.relative_tolerance * std::max(res.affine_norm, res.slack_norm);
        res.dual_tolerance = std::sqrt(S(n_)) * settings_.absolute_tolerance
            + settings_.relative_tolerance * res.dual_scale;
        res.converged = res.primal <= res.primal_tolerance && res.dual <= res.dual_tolerance
            && res.equality <= std::max(settings_.absolute_tolerance, S(64) * std::numeric_limits<S>::epsilon());
        return true;
    }

    int full_entries() const {
        int total = extra_count_;
        for (int k = 0; k < base_cones_; ++k) total += cone_dim_[k] * cone_dim_[k];
        return total;
    }

    void record(const Residuals& res, Info& info) {
        // Normalized progress (<= 1 on both means converged), readable from a stop callback.
        progress_primal_ = res.primal_tolerance > S(0) ? static_cast<double>(res.primal / res.primal_tolerance) : 0.0;
        progress_dual_ = res.dual_tolerance > S(0) ? static_cast<double>(res.dual / res.dual_tolerance) : 0.0;
        info.primal = static_cast<double>(res.primal);
        info.dual = static_cast<double>(res.dual);
        info.equality = static_cast<double>(res.equality);
        info.objective = static_cast<double>(res.objective);
    }

    S balance(const Residuals& res) const {
        if (!(res.balance_primal > S(0)) || !(res.balance_dual > S(0))) return S(1);
        return std::sqrt(res.balance_primal / res.balance_dual);
    }

    void push_history() {
        const int slot = aa_head_;
        S* dp = dp_.data() + static_cast<std::size_t>(slot) * ns_;
        S* dg = dg_.data() + static_cast<std::size_t>(slot) * ns_;
        for (int i = 0; i < ns_; ++i) {
            dp[i] = p_[i] - p_previous_[i];
            dg[i] = g_[i] - g_previous_[i];
        }
        aa_head_ = (aa_head_ + 1) % max_memory_;
        aa_count_ = std::min(aa_count_ + 1, max_memory_);
        for (int j = 0; j < aa_count_; ++j) {
            const S* other = dg_.data() + static_cast<std::size_t>(j) * ns_;
            S dot = 0;
            for (int i = 0; i < ns_; ++i) dot += dg[i] * other[i];
            gram_[slot + j * max_memory_] = dot;
            gram_[j + slot * max_memory_] = dot;
        }
    }

    // p_ = tp_ - sum_j gamma_j (dp_j + dg_j), gamma = argmin ||g - dG gamma||.
    bool extrapolate() {
        const int k = aa_count_;
        S matrix[kMaxMemory * kMaxMemory];
        S gamma[kMaxMemory];
        S trace = 0;
        for (int j = 0; j < k; ++j) trace += gram_[j + j * max_memory_];
        const S lambda = settings_.anderson_regularization * std::max(trace, std::numeric_limits<S>::min());
        for (int j = 0; j < k; ++j) {
            for (int i = 0; i < k; ++i) matrix[i + j * k] = gram_[i + j * max_memory_];
            matrix[j + j * k] += lambda;
            const S* dg = dg_.data() + static_cast<std::size_t>(j) * ns_;
            S dot = 0;
            for (int i = 0; i < ns_; ++i) dot += dg[i] * g_[i];
            gamma[j] = dot;
        }
        if (!cholesky_factor(matrix, k)) return false;
        cholesky_solve(matrix, k, gamma);
        for (int j = 0; j < k; ++j) if (!std::isfinite(gamma[j])) return false;
        std::copy(tp_.begin(), tp_.end(), p_.begin());
        for (int j = 0; j < k; ++j) {
            const S* dp = dp_.data() + static_cast<std::size_t>(j) * ns_;
            const S* dg = dg_.data() + static_cast<std::size_t>(j) * ns_;
            const S c = gamma[j];
            for (int i = 0; i < ns_; ++i) p_[i] -= c * (dp[i] + dg[i]);
        }
        return true;
    }

    Settings<S> settings_;
    int n_ = 0, m_ = 0, nc_ = 0, base_cones_ = 0, max_extra_ = 0, extra_count_ = 0;
    int base_ns_ = 0, ns_ = 0, max_dim_ = 1, max_memory_ = 0;
    int aa_count_ = 0, aa_head_ = 0;
    long projection_calls_ = 0;
    S rho_ = 1, objective_constant_ = 0;
    bool ready_ = false;
    std::string error_;
    // Packed model.
    std::vector<char> cone_zero_;
    std::vector<int> cone_dim_, cone_offset_, entry_variable_, entry_index_, a_ptr_, a_col_;
    std::vector<S> entry_value_, constants_, objective_, beq_, a_value_;
    // Equilibration: z = D zhat; cone k scaled by E_k; equality row r by R_r;
    // objective by sigma. inverse_slot_scale_ holds 1/E per packed slot.
    std::vector<S> var_scale_, cone_scale_, row_scale_, inverse_slot_scale_, extra_scale_;
    std::vector<int> entry_cone_;
    std::vector<S> cone_weights_;
    S cost_scale_ = 1;
    // Structure.
    std::vector<int> common_variables_, common_position_, group_of_, group_position_, group_index_, q_offset_;
    std::vector<Group> groups_;
    std::vector<ExtraEntry> extra_entries_;
    std::vector<S> extra_constant_;
    // Factorization and iterates.
    std::vector<S> group_data_, base_hcc_, mcc_, kfactor_;
    DenseMatrix agc_, gall_;       // stacked Agc and E^-1 Agc (m x nc)
    Eigen::LLT<DenseMatrix> llt_;
    std::vector<S> z_, zc_, rhs_, h_, v_, p_, tp_, sp_, a_, y_, q_, scratch_;
    std::vector<S> g_, p_previous_, g_previous_, fallback_, dp_, dg_, gram_;
};

}  // namespace tinysdp::continuous::engine
