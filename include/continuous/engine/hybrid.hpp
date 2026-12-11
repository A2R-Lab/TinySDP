#pragma once

// One model, two algorithms. The same engine Model is solved either by the
// arrow-structured ADMM (cheap iterations, warm starts, early certified
// iterates; best on the drone's many tiny PSD blocks) or by the primal-dual
// interior-point method (about 10-30 Newton steps; robust on the arm's and
// planar pushing's ill-conditioned blocks, where ADMM needs thousands of
// iterations). Selection by structure, with an interior-point fallback when
// ADMM does not converge within its budget.
//
// Rule (from benchmarks/data/hybrid/): ADMM when every PSD block has
// dimension <= kAdmmMaxBlock and there are no more than kAdmmMaxVariables
// variables; interior point otherwise.

#include <continuous/plan_clock.hpp>
#include <continuous/engine/engine.hpp>
#include <continuous/engine/ipm.hpp>

#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tinysdp::continuous::engine {

struct HybridResult {
    std::string algorithm;  // "admm", "ipm", "admm->ipm"
    bool converged = false;
    int iterations = 0;
    double objective = 0;
    std::vector<double> z;
    // The IPM's status when it ran, and its infeasibility certificates (output fields only).
    std::string status;
    bool primal_infeasible = false, dual_infeasible = false;
};

struct HybridSettings {
    int admm_max_block = 8;
    int admm_max_variables = 400;
    int admm_budget = 3000;   // iterations before falling back to the IPM
    Settings<double> admm;
    IpmSettings ipm;
};

// ADMM's arrow structure needs every equality row to reach a variable outside
// the cones; rows coupling only cone variables become zero cones (1x1, {0}).
inline Model<double> admm_ready(const Model<double>& m) {
    Model<double> r = m;
    if (m.num_equalities == 0) return r;
    std::vector<std::vector<std::pair<int, double>>> rows(m.num_equalities);
    if (!m.Aeq.empty()) {
        for (int i = 0; i < m.num_equalities; ++i)
            for (int j = 0; j < m.num_variables; ++j) if (m.Aeq[std::size_t(i) * m.num_variables + j] != 0) rows[i].push_back({j, m.Aeq[std::size_t(i) * m.num_variables + j]});
    } else {
        for (const auto& e : m.aeq_entries) rows[e.row].push_back({e.col, e.value});
    }
    for (int i = 0; i < m.num_equalities; ++i) {
        if (rows[i].empty()) continue;
        typename Model<double>::Cone cone{1, static_cast<int>(r.entries.size()), 0, true};
        for (const auto& [v, w] : rows[i]) r.entries.push_back({v, 0, w});
        cone.end = static_cast<int>(r.entries.size());
        r.cones.push_back(cone);
        r.constants.push_back(-m.beq[i]);
        if (!r.cone_weights.empty()) r.cone_weights.push_back(1.0);
    }
    r.num_equalities = 0; r.Aeq.clear(); r.aeq_entries.clear(); r.beq.clear();
    return r;
}

inline bool prefer_admm(const Model<double>& m, const HybridSettings& s) {
    int largest = 0;
    for (const auto& c : m.cones) largest = std::max(largest, c.dimension);
    return largest <= s.admm_max_block && m.num_variables <= s.admm_max_variables;
}

// infeas_checks: IpmSettings::infeasibility_checks for the IPM (per request; off by default).
inline HybridResult solve_hybrid(const Model<double>& m, const HybridSettings& s = {}, bool infeas_checks = false) {
    HybridResult r;
    if (prefer_admm(m, s)) {
        Solver<double> admm;
        bool ready = admm.setup(m, s.admm, 1);
        const Model<double> converted = ready ? Model<double>{} : admm_ready(m);
        if (!ready) ready = admm.setup(converted, s.admm, 1);
        if (ready) {
            const auto info = admm.solve(s.admm_budget);
            r.iterations = info.iterations;
            if (info.converged) {
                r.algorithm = "admm"; r.converged = true; r.objective = info.objective;
                const auto z = admm.z(); r.z.assign(z.begin(), z.end());
                return r;
            }
        }
        r.algorithm = "admm->ipm";
    } else {
        r.algorithm = "ipm";
    }
    Ipm ipm;
    ipm.setup(m, s.ipm);
    if (infeas_checks) ipm.set_infeasibility_checks(true);
    const auto info = ipm.solve();
    r.iterations += info.iterations;
    r.converged = info.converged;
    r.objective = info.objective;
    r.status = info.status; r.primal_infeasible = info.primal_infeasible; r.dual_infeasible = info.dual_infeasible;
    r.z.assign(ipm.x().data(), ipm.x().data() + ipm.x().size());
    return r;
}

// ---------------------------------------------------------------------------
// Adaptive switching (replaces the hand rule; benchmarks/switch_study.py).
//
// Ski rental with early abort: run ADMM, but only until its elapsed time reaches
// beta x (predicted IPM time); abort earlier as soon as a linear-rate
// extrapolation of its residual says it cannot finish within that budget; then
// solve with the IPM. With an exact prediction and beta = 1 the cost is at most
// 2x the better solver (the ski-rental bound); beta = 0.5 trades a little on
// ADMM-favoured problems for less waste on IPM-favoured ones.
// A per-structure cache (MPC: the same pattern every frame) records who won and
// the measured times; after `cache_after` observations it goes straight to the
// winner, keeping the ski budget as a safety net.
// Competitive bound (Theorem 4, docs in theory.md). Let T_a, T_i be ADMM's and the IPM's
// times on a problem, T^ the predicted IPM time with T^/T_i in [1/k, k], and the
// ADMM budget B = beta T^ with no abort before gamma B. Then the realized time is at most
//   max(1 + beta k,  1 + k / (beta gamma)) x min(T_a, T_i)
// (plus setup constants). With k = 1, beta = 1, gamma = 1 (no early abort) this is
// the classical deterministic ski-rental bound 2. The structure prior with beta_ipm = 0
// and the per-structure cache are empirical accelerations outside the bound.
// On 557 problems (drone, arm, pushing, whole-body control, quadruped MPC):
// ski rental 1.29x the oracle (worst 3.2x), cached 1.01x (worst 2.2x), versus
// 3.29x (worst 61.5x) for the hand rule.

// Predicted IPM time (ms) from structure: log-linear fit over the six corpora
// (in-sample median error 10%; 0.5-1.8x on a held-out corpus).
inline double predict_ipm_ms(const Model<double>& m) {
    double sd3 = 0;
    for (const auto& c : m.cones) sd3 += std::pow(double(c.dimension), 3);
    const double entries = double(m.entries.size() + m.aeq_entries.size());
    const double x = -6.4871 + 1.0009 * std::log(double(m.num_variables)) + 0.0211 * std::log1p(double(m.num_equalities))
                   + 0.0299 * std::log(double(std::max<std::size_t>(1, m.cones.size()))) + 0.5049 * std::log(std::max(1.0, sd3))
                   - 0.2366 * std::log(std::max(1.0, entries));
    return std::exp(x);
}

// Family key: problems from the same planner (varying obstacle counts, horizons, contacts)
// share it, so the cache generalizes beyond byte-identical structures.
inline std::uint64_t structure_key(const Model<double>& m) {
    int largest = 0, psd = 0;
    for (const auto& c : m.cones) { largest = std::max(largest, c.dimension); if (c.dimension > 1) ++psd; }
    const auto l2 = [](double v) { return std::uint64_t(std::lround(std::log2(std::max(1.0, v)))); };
    const std::uint64_t frac = std::uint64_t(std::lround(8.0 * psd / std::max<std::size_t>(1, m.cones.size())));
    return (l2(m.num_variables) << 40) ^ (l2(1.0 + m.num_equalities) << 32) ^ (std::uint64_t(largest) << 16) ^ (frac << 8);
}

struct SwitchCache {
    struct Stat { int seen = 0, admm_wins = 0, ipm_wins = 0; double admm_ms = -1, ipm_ms = -1; };
    std::unordered_map<std::uint64_t, Stat> stats;
};

// The in-loop ADMM/IPM switch: the drone's rule (engine_closed_loop --convex adaptive), shared with the pushing
// server (ipm_server solver "inloop") so both closed loops run the same switch. Bookkeeping only: the caller runs
// ADMM (warm-started across calls) within admm_budget_ms and, if ADMM is not accepted, the IPM (cold), and reports
// the times it measured. Per structure key: observed ADMM / IPM times (exponential average, weight 0.2) and a decayed
// ADMM success rate (start 1 if the structure prior prefers ADMM, else 0). ADMM is skipped once the rate is below
// 0.3 after 3 calls, re-explored every 10th call. ADMM's budget is max(observed or predicted IPM time, 3 x observed
// ADMM time), with no early abort. Where the prior prefers the IPM, ADMM explores on every 10th call with the IPM
// time as budget, and a rate >= 0.3 earns the structure the normal rule (switch-learn). Per call this is Theorem 4's
// rule with beta_eff = budget / predicted IPM time (proofs/thm4-switch-competitive-bound.md).
struct InLoopSwitch {
    SwitchCache cache;
    std::unordered_map<std::uint64_t, double> admm_rate;
    // v2: the IPM's warm start is learned per structure too. Each mode (warm from the structure's last solution, theta
    // = kWarmTheta, with a cold retry on failure; cold) gets 3 timed solves, then the faster one is used and the
    // other re-tried every 10th IPM solve. Times include the cold retry, so warm starts that fail pay for it.
    static constexpr double kWarmTheta = 0.1;
    // v3: the IPM's per-iterate infeasibility checks (the validated early exit, off by default) are switched on for a
    // structure whose IPM solves keep ending in an infeasibility certificate (decayed rate >= kInfeasRate): infeasible
    // problems then stop early, and structures that are rarely infeasible (the drone's) keep the default.
    static constexpr double kInfeasRate = 0.2;
    struct WarmStat { int n_warm = 0, n_cold = 0, ipm_calls = 0; double warm_ms = -1, cold_ms = -1, infeas_rate = 0; };
    std::unordered_map<std::uint64_t, WarmStat> warm;
    struct Decision { SwitchCache::Stat* st = nullptr; double* rate = nullptr; bool run_admm = false; double admm_budget_ms = 0;
                      WarmStat* ws = nullptr; bool ipm_warm = false; bool ipm_infeas = false;
                      bool deadline_rule = false, rent = false; };
    // Deadline rule (off by default; callers with a per-frame deadline opt in). The rule above compares convergence
    // times; under a deadline the question is which engine gives a usable iterate in time. With it on:
    // (1) an IPM solve stopped by the deadline is a censored observation: the IPM time becomes at least that long
    //     (max), never the truncated time as a measurement (ipm_time with out_of_time);
    // (2) if the time left is no more than the IPM time, the IPM cannot finish, so ADMM gets all of it ("rent when
    //     buying does not fit"), whatever the cached verdict;
    // (3) ADMM stopped there by the deadline is not counted as an ADMM failure (its success rate is unchanged).
    // No parameters are added. With slack_ms infinite (no deadline) nothing changes.
    bool deadline_rule = false;
    // slack_ms (v2): the caller's remaining time budget; an exploration try is made only if a failed try plus the IPM
    // still fit (2 x the IPM time). Unlimited by default (callers without a per-frame deadline).
    Decision decide(std::uint64_t key, bool prior_admm, double predicted_ipm_ms, double slack_ms = std::numeric_limits<double>::infinity()) {
        Decision d;
        d.st = &cache.stats[key];
        d.rate = &admm_rate.try_emplace(key, prior_admm ? 1.0 : 0.0).first->second;
        const bool cached_ipm = d.st->seen >= 3 && *d.rate < 0.3 && d.st->seen % 10 != 0;
        // Learning (switch-learn): where the prior says IPM, ADMM's success rate (start 0) can still earn it the
        // normal treatment: at >= 0.3 the structure is handled as if the prior allowed ADMM. Until then ADMM gets an
        // exploration try on every 10th solve of the structure, its budget the observed (or predicted) IPM time.
        // Structures the prior allows are decided exactly as before.
        const bool learned = !prior_admm && *d.rate >= 0.3;
        const double ipm_ms = d.st->ipm_ms > 0 ? d.st->ipm_ms : predicted_ipm_ms;
        // v2: explore once an IPM time has been observed (the size model's prediction can be far off), on the
        // structure's second solve and then every 10th, so a structure learns early with ADMM's budget = the measured
        // IPM time; only when the caller's slack covers a failed try plus the IPM.
        const bool explore = !prior_admm && !learned && d.st->ipm_ms > 0 && (d.st->seen == 1 || d.st->seen % 10 == 0)
                          && slack_ms >= 2 * ipm_ms;
        d.admm_budget_ms = prior_admm || learned ? std::max(ipm_ms, d.st->admm_ms > 0 ? 3 * d.st->admm_ms : 0.0)
                         : explore ? ipm_ms : 0.0;
        ++d.st->seen;
        d.run_admm = explore ? d.admm_budget_ms > 0 : !cached_ipm && d.admm_budget_ms > 0;
        d.deadline_rule = deadline_rule;
        if (deadline_rule && slack_ms <= ipm_ms) { d.rent = true; d.run_admm = slack_ms > 0; d.admm_budget_ms = slack_ms; }
        d.ws = &warm[key];
        const WarmStat& w = *d.ws;
        if (w.n_warm < 3 || w.n_cold < 3) d.ipm_warm = w.n_warm < w.n_cold;          // sample both (cold first)
        else d.ipm_warm = (w.warm_ms < w.cold_ms) != (w.ipm_calls % 10 == 9);          // the faster, the other every 10th
        d.ipm_infeas = w.infeas_rate >= kInfeasRate;
        return d;
    }
    static void admm_accepted(const Decision& d, double ms) {
        d.st->admm_ms = d.st->admm_ms > 0 ? 0.8 * d.st->admm_ms + 0.2 * ms : ms; ++d.st->admm_wins;
        *d.rate = 0.7 * *d.rate + 0.3;
    }
    static void admm_rejected(const Decision& d) { if (!d.rent) *d.rate *= 0.7; }
    // Deadline rule: a solve stopped by the deadline only raises the IPM time to at least ms (censored).
    static void ipm_time(const Decision& d, double ms, bool out_of_time) {
        if (d.deadline_rule && out_of_time) { d.st->ipm_ms = std::max(d.st->ipm_ms, ms); return; }
        ipm_time(d, ms);
    }
    static void ipm_time(const Decision& d, double ms) {
        d.st->ipm_ms = d.st->ipm_ms > 0 ? 0.8 * d.st->ipm_ms + 0.2 * ms : ms;
        if (!d.ws) return;
        WarmStat& w = *d.ws; ++w.ipm_calls;
        double& m = d.ipm_warm ? w.warm_ms : w.cold_ms; int& n = d.ipm_warm ? w.n_warm : w.n_cold;
        m = m > 0 ? 0.8 * m + 0.2 * ms : ms; ++n;
    }
    static void ipm_accepted(const Decision& d) { ++d.st->ipm_wins; }
    static void ipm_outcome(const Decision& d, bool certified_infeasible) {   // v3
        if (d.ws) d.ws->infeas_rate = 0.8 * d.ws->infeas_rate + 0.2 * (certified_infeasible ? 1.0 : 0.0);
    }
};

// Frame portfolio (--switch-portfolio, off by default; engine_closed_loop --convex adaptive and arm_closed_loop
// --method <..>_inloop --switch-time-limit). Each planning frame runs one of two frame policies:
//   kSwitch -- the in-loop switch above (ADMM under the ski-rental budget, then the IPM), unchanged;
//   kAdmm   -- ADMM alone, exactly as the robot's ADMM-only planner runs it (the drone's --convex admm solve path, the
//              arm's built-in engine), so it keeps ADMM's warm start across frames.
// The choice is made per regime, because the two engines fail differently:
//   bootstrap frames (no retained tail, so any certified plan is accepted: first frame, terminal re-anchor, after the
//   tail is lost or the robot braked to rest). The IPM is one-shot: cold, it repeats its failure on the nearly unchanged
//   problem of the next frame, while ADMM accumulates progress over consecutive frames. In a run of bootstrap frames
//   without an executed plan, kSwitch runs while its decayed success rate in the run (start 1, x 0.7 per failed frame)
//   is >= 0.3, i.e. on the run's first four frames; then kAdmm, with kSwitch re-explored on every 10th frame of the run.
//   tail frames (a new plan must arrive no later and cost no more than the retained tail): per-frame counts per policy
//   (frames run, frames whose new plan was executed), persisting over the run; the policy with the higher rate
//   (wins + 1) / (frames + 2) runs (ties: kSwitch), the other on every 10th tail frame.
// The constants (start 1, 0.7, 0.3, every 10th) are the in-loop switch's own; nothing is tuned. The caller reports each
// frame's outcome (its new plan executed or not) with report(). Bookkeeping only.
struct FramePortfolio {
    enum Policy { kSwitch = 0, kAdmm = 1 };
    enum Regime { kBootstrap = 0, kTail = 1 };
    struct Count { long frames = 0, wins = 0; };
    Count tail[2];                 // tail frames, per policy
    long tail_frames = 0;          // tail frames decided (exploration clock)
    long boot_run = 0;             // frames so far in the current run of bootstrap frames without an executed plan
    double boot_switch_rate = 1;   // kSwitch's decayed success rate in that run
    long decisions[2][2] = {{0, 0}, {0, 0}};   // [regime][policy], diagnostics
    Policy choose(Regime regime) {
        Policy p;
        if (regime == kBootstrap) {
            p = boot_switch_rate >= 0.3 || boot_run % 10 == 9 ? kSwitch : kAdmm;
        } else {
            const auto rate = [&](int q) { return (tail[q].wins + 1.0) / (tail[q].frames + 2.0); };
            const Policy greedy = rate(kAdmm) > rate(kSwitch) ? kAdmm : kSwitch;
            p = tail_frames++ % 10 == 9 ? Policy(1 - greedy) : greedy;
        }
        ++decisions[regime][p];
        return p;
    }
    void report(Regime regime, Policy p, bool executed) {
        if (regime == kBootstrap) {
            if (executed) { boot_run = 0; boot_switch_rate = 1; return; }   // the run ends with an executed plan
            ++boot_run;
            if (p == kSwitch) boot_switch_rate *= 0.7;
        } else {
            ++tail[p].frames; tail[p].wins += executed;
            boot_run = 0; boot_switch_rate = 1;   // a tail frame ends any bootstrap run
        }
    }
};

struct AdaptiveSettings {
    double beta = 0.75;         // ADMM budget as a fraction of the predicted IPM time (no prior)
    bool structure_prior = true;  // beta_admm / beta_ipm from the structure rule (prefer_admm)
    double beta_admm = 1.0, beta_ipm = 0.0;  // trust the prior's IPM verdicts (its errors in our data are false "ADMM")
    int warmup_iterations = 40; // no extrapolation before this (Anderson makes early progress irregular)
    double abort_margin = 1.5;  // abort only if the extrapolated finish exceeds margin x budget
    double abort_floor = 0.5;   // never abort before abort_floor x budget (keeps the competitive bound; see below)
    double explore_beta = 1.0;  // budget while a structure is still being learned (no early abort)
    int cache_after = 3;        // observations per structure before trusting the cache
    double admm_tolerance = 1e-5;
    int admm_max_iterations = 20000;
    IpmSettings ipm;
};

inline HybridResult solve_adaptive(const Model<double>& m, SwitchCache* cache = nullptr, const AdaptiveSettings& s = {}, bool infeas_checks = false) {
    using Clock = tinysdp::PlanClock;
    const auto ms = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const std::uint64_t key = structure_key(m);
    SwitchCache::Stat dummy;
    SwitchCache::Stat& st = cache ? cache->stats[key] : dummy;
    const double t_ipm_pred = st.ipm_ms > 0 ? st.ipm_ms : predict_ipm_ms(m);
    const bool decided = cache && st.seen >= s.cache_after;
    HybridResult r;
    const auto t0 = Clock::now();
    const auto run_ipm = [&](const char* label) {
        Ipm ipm; ipm.setup(m, s.ipm);
        if (infeas_checks) ipm.set_infeasibility_checks(true);
        const auto ti = Clock::now();
        const auto info = ipm.solve();
        (void)ti;
        r.algorithm = label; r.converged = info.converged; r.objective = info.objective; r.iterations += info.iterations;
        r.status = info.status; r.primal_infeasible = info.primal_infeasible; r.dual_infeasible = info.dual_infeasible;
        r.z.assign(ipm.x().data(), ipm.x().data() + ipm.x().size());
    };
    if (decided && st.ipm_wins > st.admm_wins) {
        run_ipm("ipm (cached)");
        const double t = ms(t0); st.ipm_ms = st.ipm_ms > 0 ? 0.8 * st.ipm_ms + 0.2 * t : t; ++st.seen; ++st.ipm_wins;
        return r;
    }
    // Ski rental over ADMM.
    // Exploring a structure (cache present, not yet decided): full ski budget, no early abort,
    // so the cache learns ADMM's real behaviour instead of an early guess.
    const bool exploring = cache && !decided;
    // Structure prior: the old hand rule sets how much ADMM gets before the switch
    // (a wrong prior now costs a bounded budget, not a 3000-iteration run).
    double beta = s.beta;
    const bool prior_admm = !s.structure_prior || prefer_admm(m, HybridSettings{});
    if (s.structure_prior) beta = prior_admm ? s.beta_admm : (std::getenv("BETA_IPM") ? std::atof(std::getenv("BETA_IPM")) : s.beta_ipm);
    // Explore (full budget) only where the prior says ADMM: the prior's "IPM" verdicts are trusted.
    const double budget = decided ? std::max(beta * t_ipm_pred, 3.0 * st.admm_ms)
                                  : ((exploring && prior_admm) ? std::max(beta, s.explore_beta) : beta) * t_ipm_pred;
    int abort_votes = 0;
    Settings<double> as; as.absolute_tolerance = s.admm_tolerance; as.relative_tolerance = s.admm_tolerance; as.max_iterations = s.admm_max_iterations;
    Solver<double> admm;
    // No ADMM budget: skip its setup too (the KKT factorization is not free).
    bool ready = budget > 0 && admm.setup(m, as, 1);
    Model<double> converted;
    if (!ready && budget > 0) { converted = admm_ready(m); ready = admm.setup(converted, as, 1); }
    bool admm_done = false;
    if (ready && ms(t0) < budget) {
        struct Sample { int it; double t, logp; };
        std::vector<Sample> hist;
        int check = 0;
        const auto info = admm.solve(s.admm_max_iterations, [&](const Solver<double>& sv) {
            const double t = ms(t0);
            if (t >= budget) return true;
            const int it = ++check * as.check_interval;
            const double prog = std::max(sv.progress_primal(), sv.progress_dual());
            // Running-minimum envelope of log(progress): Anderson makes the raw residual non-monotone.
            if (prog > 0) { const double lp = std::log(std::max(prog, 1e-300)); hist.push_back({it, t, hist.empty() ? lp : std::min(lp, hist.back().logp)}); }
            if (!decided && it >= s.warmup_iterations && hist.size() >= 6) {
                // Linear rate over the last few checks: log(progress) ~ a + b * it.
                const std::size_t k0 = hist.size() > 8 ? hist.size() - 8 : 0;
                double sx = 0, sy = 0, sxx = 0, sxy = 0; const double n = double(hist.size() - k0);
                for (std::size_t k = k0; k < hist.size(); ++k) { sx += hist[k].it; sy += hist[k].logp; sxx += double(hist[k].it) * hist[k].it; sxy += hist[k].it * hist[k].logp; }
                const double slope = (n * sxy - sx * sy) / std::max(1e-12, n * sxx - sx * sx);
                const double per_it = (hist.back().t - hist[k0].t) / std::max(1, hist.back().it - hist[k0].it);
                const double rem = slope < 0 ? std::max(0.0, hist.back().logp) / -slope : 1e300;
                if (t >= s.abort_floor * budget && t + rem * per_it > (exploring ? 3.0 : s.abort_margin) * budget) { if (++abort_votes >= 2) return true; }
                else abort_votes = 0;
            }
            return false;
        });
        r.iterations = info.iterations;
        if (info.converged) {
            admm_done = true;
            r.algorithm = decided ? "admm (cached)" : "admm"; r.converged = true; r.objective = info.objective;
            const auto z = admm.z(); r.z.assign(z.begin(), z.end());
            const double t = ms(t0); st.admm_ms = st.admm_ms > 0 ? 0.8 * st.admm_ms + 0.2 * t : t; ++st.admm_wins;
        }
    }
    if (!admm_done) {
        const auto ti = Clock::now();
        run_ipm("admm->ipm");
        const double t = ms(ti); st.ipm_ms = st.ipm_ms > 0 ? 0.8 * st.ipm_ms + 0.2 * t : t; ++st.ipm_wins;
    }
    ++st.seen;
    return r;
}

// Cone-layout hash: persistent solver state (warm iterates, factorization structure) is reused only across models
// with the same layout.
inline std::uint64_t layout_key(const Model<double>& m) {
    std::uint64_t h = 1469598103934665603ull;
    const auto mix = [&](std::uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    mix(m.num_variables); mix(m.num_equalities); mix(m.cones.size());
    for (const auto& c : m.cones) mix(std::uint64_t(c.dimension) * 1000003ull + std::uint64_t(c.end - c.begin));
    return h;
}

// The drone's solver configuration for callers that hand over whole models (the pushing server's solver "inloop",
// the arm's "_inloop" inner solver): the in-loop switch (InLoopSwitch), ADMM warm-started across calls of a
// persistence key (1500 iterations within the switch's time budget, which starts after the data update, as in the
// drone's prepare()), the IPM cold (structure kept, no warm start) at its default settings, no infeasibility checks.
// No checker: ADMM is accepted when it converges within its budget, the IPM when it converges. The drone itself
// runs its own ADMM / IPM objects and checker around InLoopSwitch.
class InLoopSolver {
public:
    struct Result {
        bool ok = false; int iterations = 0; double objective = 0;
        double solve_ms = 0;    // solve calls only (ADMM + IPM)
        double update_ms = 0;   // data update / setup of the solvers used
        std::vector<double> z; std::string status;
    };
    Result solve(const std::string& persist_key, const Model<double>& m) { return impl(persist_key, m, nullptr); }
    // v2: extra scalar rows (e.g. the arm's lifted route cuts) passed natively to both solvers, as the drone passes its
    // route cuts, instead of folded into the model: ADMM keeps its structured factorization. Always sets the rows
    // (also when empty), so rows never carry over from an earlier call.
    // checked_iterations > 0 (v2): the caller certifies the result itself (the arm planner's checker after each step,
    // as the drone's gate checks ADMM iterates): ADMM runs that many iterations and a valid iterate is accepted without
    // full convergence, as the arm's built-in engine does; 0: ADMM must converge (callers without a checker).
    // admm_settings: the caller's ADMM settings (tolerances), e.g. the arm planner's own; default: the library's.
    Result solve_rows(const std::string& persist_key, const Model<double>& m, const std::vector<ExtraRow<double>>& rows,
                      int checked_iterations = 0, const Settings<double>* admm_settings = nullptr) {
        return impl(persist_key + "#rows", m, &rows, checked_iterations, admm_settings);
    }
    // Deadline-aware (as the drone's switch): remaining_ms is the caller's planning time left, reserve_ms what it keeps
    // after the solve. The switch decides with that slack, ADMM stops when it runs out, and the IPM is stopped at it by
    // its iteration callback; a checked caller (checked_iterations > 0) gets the stopped IPM iterate to certify itself.
    // No time left at the start: not ok. Without a clock (the overloads above) nothing changes.
    Result solve_rows_timed(const std::string& persist_key, const Model<double>& m, const std::vector<ExtraRow<double>>& rows,
                            const std::function<double()>& remaining_ms, double reserve_ms,
                            int checked_iterations = 0, const Settings<double>* admm_settings = nullptr) {
        const std::function<double()> left = [&] { return remaining_ms() - reserve_ms; };
        return impl(persist_key + "#rows", m, &rows, checked_iterations, admm_settings, &left);
    }
private:
    Result impl(const std::string& persist_key, const Model<double>& m, const std::vector<ExtraRow<double>>* rows,
                int checked_iterations = 0, const Settings<double>* admm_settings = nullptr,
                const std::function<double()>* left = nullptr) {
        if (left && (*left)() <= 0) { Result none; none.status = "inloop no time"; return none; }
        using Clock = tinysdp::PlanClock;
        const auto since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
        const auto wall = [](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
        Loop& L = touch(persist_key);
        if (L.n != m.num_variables) { L = Loop{}; L.n = m.num_variables; }
        const std::uint64_t key = structure_key(m) ^ (rows ? std::uint64_t(rows->size()) * 0x9E3779B97F4A7C15ull : 0);   // as the drone
        // Checked callers: an iteration-capped ADMM try is cheap and its iterate is verified downstream, so ADMM goes
        // first, as on the drone (the size prior guards against ADMM failing to converge, which checking makes moot);
        // the success rate still demotes it where its iterates keep failing.
        const bool prior = checked_iterations > 0 || prefer_admm(m, HybridSettings{});
        const auto d = left ? switch_.decide(key, prior, predict_ipm_ms(m), (*left)()) : switch_.decide(key, prior, predict_ipm_ms(m));
        Result r;
        if (d.run_admm) {
            const auto tu = std::chrono::steady_clock::now();
            bool set = false;
            const int cap = rows ? static_cast<int>(rows->size()) + 1 : 4;   // rows path: as the arm's built-in engine
            if (L.admm) set = L.admm->update(L.admm_convert ? admm_ready(m) : m);
            if (set && rows && (L.admm_convert || !L.admm->set_extra_rows(*rows))) set = false;
            if (!set) {
                L.admm = std::make_unique<Solver<double>>(); Settings<double> st = admm_settings ? *admm_settings : Settings<double>{};
                L.admm_convert = !L.admm->setup(m, st, cap);
                set = !L.admm_convert || L.admm->setup(admm_ready(m), st, cap);
                // rows index the model's variables: not with the converted form (the IPM takes those steps)
                if (set && rows) set = !L.admm_convert && L.admm->set_extra_rows(*rows);
            }
            r.update_ms += wall(tu);
            const auto t_admm = Clock::now();
            if (set) {
                bool timed_out = false;
                const auto ta = std::chrono::steady_clock::now();
                const auto info = L.admm->solve(checked_iterations > 0 ? checked_iterations : 1500, [&](const Solver<double>&) {
                    if (since(t_admm) > d.admm_budget_ms || (left && (*left)() <= 0)) { timed_out = true; return true; }
                    return false;
                });
                r.solve_ms += wall(ta); r.iterations += info.iterations;
                if (!timed_out && (info.converged || (checked_iterations > 0 && info.valid))) {
                    InLoopSwitch::admm_accepted(d, since(t_admm));
                    const auto v = L.admm->z(); r.z.assign(v.begin(), v.end());
                    r.ok = true; r.objective = info.objective; r.status = "inloop admm";
                }
            }
            if (!r.ok) InLoopSwitch::admm_rejected(d);
        }
        if (!r.ok && left && (*left)() <= 0) { r.status = "inloop no time for ipm"; return r; }   // timed: no IPM setup past the deadline
        // Start guard (opt-in, timed only): the IPM can stop only at its iteration callback, and its first callback comes
        // after the update and the starting point (a factorization). Where that has been observed to take longer than
        // the time left, starting the IPM cannot return before the deadline, so it is not started. Re-explored on every
        // 10th refusal per structure, as the switch's other learned verdicts, so an inflated estimate does not stick.
        if (!r.ok && left && ipm_start_guard_) {
            const auto g = ipm_start_ms_.find(key);
            if (g != ipm_start_ms_.end() && (*left)() < g->second.ms && ++g->second.refused % 10 != 0) {
                r.status = "inloop ipm cannot reach its first iterate in time"; return r;
            }
        }
        if (!r.ok) {
            const auto tu = std::chrono::steady_clock::now();
            const auto t_start = Clock::now();
            double first_ms = -1;   // update + starting point: CPU time to the IPM's first callback
            if (L.ipm) L.ipm->update(m); else { L.ipm = std::make_unique<Ipm>(); L.ipm->setup(m); }
            if (rows) L.ipm->set_extra_rows(*rows);
            r.update_ms += wall(tu);
            const auto t_ipm = Clock::now(); const auto ti = std::chrono::steady_clock::now();
            L.ipm->set_warm_start(d.ipm_warm ? InLoopSwitch::kWarmTheta : 0.0);   // v2: learned per structure
            L.ipm->set_infeasibility_checks(d.ipm_infeas);                         // v3: learned per structure
            if (d.ipm_infeas) L.ipm->set_infeasibility_options(2, false);          // ipm_server's defaults for the option
            if (left) L.ipm->set_iteration_callback([left, &first_ms, &t_start, &since](const Eigen::VectorXd&, const IpmInfo&, bool) {
                if (first_ms < 0) first_ms = since(t_start);
                return (*left)() <= 0;
            });
            else L.ipm->set_iteration_callback(nullptr);
            auto info = L.ipm->solve();
            if (left && first_ms >= 0) {   // learned per structure (exponential average, weight 0.2, as the switch's times)
                auto& g = ipm_start_ms_[key];
                g.ms = g.ms > 0 ? 0.8 * g.ms + 0.2 * first_ms : first_ms;
            }
            bool retried = false;
            if (d.ipm_warm && !info.converged && !info.stopped && !info.primal_infeasible && !info.dual_infeasible) {   // stale warm start
                L.ipm->clear_warm_start(); info = L.ipm->solve(); retried = true;
            }
            r.solve_ms += wall(ti); InLoopSwitch::ipm_time(d, since(t_ipm), left && info.stopped);
            InLoopSwitch::ipm_outcome(d, !info.converged && (info.primal_infeasible || info.dual_infeasible));
            r.iterations += info.iterations; r.ok = info.converged; r.objective = info.objective;
            if (!r.ok && left && info.stopped && checked_iterations > 0 && L.ipm->x().allFinite()) r.ok = true;   // stopped on time: caller certifies
            if (r.ok) InLoopSwitch::ipm_accepted(d);
            r.z.assign(L.ipm->x().data(), L.ipm->x().data() + L.ipm->x().size());
            r.status = std::string(d.run_admm ? "inloop admm->ipm " : "inloop ipm ") + (d.ipm_warm ? "warm " : "") + (d.ipm_infeas ? "infeas " : "") + info.status
                     + (retried ? " (cold retry)" : "");
        }
        if (std::getenv("INLOOP_TRACE"))   // measurement only
            std::fprintf(stderr, "inloop key %llx prior %d admm %d convert %d budget %.1f warm %d ok %d it %d ms %.1f rows %d | %s\n",
                         (unsigned long long)key, int(prior), int(d.run_admm), int(L.admm_convert), d.admm_budget_ms,
                         int(d.ipm_warm), int(r.ok), r.iterations, r.solve_ms, rows ? int(rows->size()) : -1, r.status.c_str());
        return r;
    }
private:
    struct Loop { std::unique_ptr<Solver<double>> admm; bool admm_convert = false; std::unique_ptr<Ipm> ipm; int n = -1; };
    // At most kMaxLoops persistence keys, least recently used evicted: a model family with many layouts (the arm's
    // lifted step SDPs, a new layout most steps) would otherwise keep a solver, and its factorization, per layout.
    static constexpr std::size_t kMaxLoops = 16;
    Loop& touch(const std::string& key) {
        auto it = loops_.find(key);
        if (it != loops_.end()) { lru_.splice(lru_.begin(), lru_, it->second.second); return it->second.first; }
        lru_.push_front(key);
        Loop& L = loops_.emplace(key, std::make_pair(Loop{}, lru_.begin())).first->second.first;
        if (loops_.size() > kMaxLoops) { loops_.erase(lru_.back()); lru_.pop_back(); }
        return L;
    }
    std::map<std::string, std::pair<Loop, std::list<std::string>::iterator>> loops_;
    std::list<std::string> lru_;
    InLoopSwitch switch_;
    struct StartStat { double ms = -1; long refused = 0; };
    std::unordered_map<std::uint64_t, StartStat> ipm_start_ms_;   // start guard: per structure key
    bool ipm_start_guard_ = false;
public:
    void set_deadline_rule(bool on) { switch_.deadline_rule = on; }
    void set_ipm_start_guard(bool on) { ipm_start_guard_ = on; }
};

}  // namespace tinysdp::continuous::engine
