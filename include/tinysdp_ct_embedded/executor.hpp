#pragma once

// Receding-horizon execution layer around the frame planner: what a robot
// follows from one control period to the next. No heap, no exceptions, no
// Eigen, no operating-system calls.
//
// Frame k plans from the reference state at the next period boundary (the
// switch time) and, from that boundary, executes the first option that works:
//   0. a new plan, certified in continuous time against every obstacle and
//      ready before the switch time;
//   1. the retained tail of the active trajectory, if it re-certifies against
//      this frame's obstacles;
//   2. a braking trajectory from the reference state, if it certifies;
//   3. failure: nothing new is issued and the active reference continues
//      uncertified. The caller decides what to do (see Result::decision).
//
// Commitment rule (Settings::commit, on by default). The executed
// goal-reaching plan is a commitment with an absolute arrival time. While its
// retained tail still certifies, a new plan's horizon is capped at the
// remaining time, and a certified new plan replaces the tail only if it
// arrives no later and its effort (the integral of |acceleration|^2) is no
// larger. Braking, a reset, or a tail that no longer certifies ends the
// commitment. With commit off, any certified plan replaces the tail.
//
// Scope. The certificate covers the reference trajectory against the
// obstacle predictions passed in. Tracking error and prediction error are the
// caller's: Result::clearance is the deviation the executed trajectory
// tolerates. The object is not thread-safe; if reference() runs in another
// task than step(), guard both calls.

#include <tinysdp_ct_embedded/frame_planner.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

namespace tinysdp_ct_embedded {

// Piecewise cubic Bernstein trajectory: piece k has control points
// p[k][0..3] and duration dur[k]. Plain aggregate (zero-initializable).
template<class S, int D, int MaxPieces = 3>
struct PiecewiseCubic {
    int pieces;
    S p[MaxPieces][4][D];
    S dur[MaxPieces];

    S duration() const {
        S d = 0;
        for (int k = 0; k < pieces; ++k) d += dur[k];
        return d;
    }

    // Position, velocity and acceleration at time tau (s) from the start.
    // Past the end: the final point, at rest.
    void eval(S tau, S* pos, S* vel, S* acc) const {
        int k = 0;
        if (tau < S(0)) tau = S(0);
        while (k + 1 < pieces && tau > dur[k]) { tau -= dur[k]; ++k; }
        const S h = dur[k];
        S s = h > S(0) ? tau / h : S(1);
        if (s > S(1)) s = S(1);
        const S q = S(1) - s;
        for (int c = 0; c < D; ++c) {
            const S p0 = p[k][0][c], p1 = p[k][1][c], p2 = p[k][2][c], p3 = p[k][3][c];
            pos[c] = q * q * q * p0 + S(3) * q * q * s * p1 + S(3) * q * s * s * p2 + s * s * s * p3;
            vel[c] = S(3) / h * (q * q * (p1 - p0) + S(2) * q * s * (p2 - p1) + s * s * (p3 - p2));
            acc[c] = S(6) / (h * h) * (q * (p2 - S(2) * p1 + p0) + s * (p3 - S(2) * p2 + p1));
        }
        if (tau > h && k == pieces - 1)
            for (int c = 0; c < D; ++c) vel[c] = acc[c] = S(0);
    }

    // Integral of |acceleration|^2. On a cubic piece the acceleration is
    // linear between a0 and a1, so the piece contributes
    // h (|a0|^2 + a0.a1 + |a1|^2) / 3 exactly.
    S effort() const {
        S total = 0;
        for (int k = 0; k < pieces; ++k) {
            const S h = dur[k];
            if (!(h > S(0))) continue;
            S aa = 0, ab = 0, bb = 0;
            for (int c = 0; c < D; ++c) {
                const S a0 = S(6) / (h * h) * (p[k][2][c] - S(2) * p[k][1][c] + p[k][0][c]);
                const S a1 = S(6) / (h * h) * (p[k][3][c] - S(2) * p[k][2][c] + p[k][1][c]);
                aa += a0 * a0; ab += a0 * a1; bb += a1 * a1;
            }
            total += h * (aa + ab + bb) / S(3);
        }
        return total;
    }

    // Remainder after time tau (de Casteljau split of the current piece).
    bool tail(S tau, PiecewiseCubic& out) const {
        int k = 0;
        while (k + 1 < pieces && tau >= dur[k]) { tau -= dur[k]; ++k; }
        const S h = dur[k];
        if (!(h > S(0)) || tau >= h) return false;
        const S s = tau / h;
        S right[4][D], tri[4][D];
        for (int i = 0; i < 4; ++i) for (int c = 0; c < D; ++c) tri[i][c] = p[k][i][c];
        for (int c = 0; c < D; ++c) right[3][c] = tri[3][c];
        for (int level = 1; level <= 3; ++level) {
            for (int i = 0; i <= 3 - level; ++i)
                for (int c = 0; c < D; ++c) tri[i][c] = (S(1) - s) * tri[i][c] + s * tri[i + 1][c];
            for (int c = 0; c < D; ++c) right[3 - level][c] = tri[3 - level][c];
        }
        for (int i = 0; i < 4; ++i) for (int c = 0; c < D; ++c) out.p[0][i][c] = right[i][c];
        out.dur[0] = (S(1) - s) * h;
        out.pieces = 1;
        for (int j = k + 1; j < pieces && out.pieces < MaxPieces; ++j) {
            for (int i = 0; i < 4; ++i) for (int c = 0; c < D; ++c) out.p[out.pieces][i][c] = p[j][i][c];
            out.dur[out.pieces] = dur[j];
            ++out.pieces;
        }
        return true;
    }
};

template<class S, int D, int NSeg, int MaxObs, int MaxWorld, int Memory = 5>
class Executor {
public:
    static constexpr int kMaxPieces = NSeg + 1;   // a tail never has more pieces than a plan
    using Frame = FramePlanner<S, D, NSeg, MaxObs, MaxWorld, Memory>;
    using Sphere = typename Frame::Sphere;
    using Trajectory = PiecewiseCubic<S, D, kMaxPieces>;
    using Time = std::int64_t;                    // absolute time, microseconds

    struct Settings {
        typename Frame::Settings planner;
        Time period_us, budget_us;   // control period; planning budget inside it
        S cruise;                    // horizon = distance / cruise, clamped below
        S min_horizon, max_horizon;
        S reset_distance;            // replan from the estimate beyond this deviation
        S brake_fraction;            // braking deceleration / max_acceleration
        S brake_hold;                // hold time appended after braking (s)
        bool commit;                 // commitment rule (see the header comment)

        static Settings defaults() {
            Settings s{};
            s.planner = Frame::Settings::defaults();
            s.period_us = 40000; s.budget_us = 30000;
            s.cruise = S(0.5); s.min_horizon = S(1); s.max_horizon = S(4);
            s.reset_distance = S(0.10);
            s.brake_fraction = S(0.8); s.brake_hold = S(1);
            s.commit = true;
            return s;
        }
    };

    enum class Decision { kNewPlan = 0, kRetainedTail = 1, kBraking = 2, kFailure = 3 };
    enum class Reject { kNone = 0, kLaterThanPromised = 1, kCostlierThanTail = 2 };

    struct Result {
        Decision decision = Decision::kFailure;
        // Certified clearance lower bound (same units as positions, beyond
        // each sphere's radius) of the trajectory executed from the switch
        // time; -inf on failure.
        S clearance = -std::numeric_limits<S>::infinity();
        typename Frame::Stats stats;
        Reject reject = Reject::kNone;   // a certified new plan the rule turned down
        bool reset = false;              // planned from the estimate, not the reference
        bool late = false;               // planning finished after the switch time
        bool committed = false;          // a commitment holds after this frame
        Time arrival_us = 0;             // its arrival time, when committed
        Time planning_us = 0;            // time spent planning, by the caller's clock
    };

    bool init(const Settings& settings = Settings::defaults()) {
        settings_ = settings;
        active_valid_ = pending_valid_ = commit_valid_ = after_reset_plan_ = false;
        recommits_ = 0;
        return settings.period_us > 0 && settings.budget_us >= 0 && settings.cruise > S(0)
            && settings.brake_fraction > S(0) && planner_.init(settings.planner);
    }

    // One planning frame at time frame_us, from the state estimate.
    //   world: spheres predicted to the switch time frame_us + period, with
    //          the robot's radius already added to each radius (count may be 0);
    //   clock: callable returning the current time in microseconds, on the
    //          same clock as frame_us. Planning stops at frame_us + budget.
    template<class Clock>
    Result step(Time frame_us, const S* estimate, const S* estimate_velocity, const S* goal,
                const Sphere* world, int count, Clock&& clock) {
        Result result;
        if (count < 0 || count > MaxWorld) return result;
        const Time switch_us = frame_us + settings_.period_us;
        const S period = seconds(settings_.period_us);
        S x[D], v[D], a[D];

        // Start state: the reference at the switch time, unless the estimate
        // has left it. The previous frame's plan is due now: activate it first.
        activate(frame_us);
        const bool have = pending_valid_ || active_valid_;
        const Trajectory& current = pending_valid_ ? pending_ : active_;
        const Time current_start = pending_valid_ ? pending_start_ : active_start_;
        if (have) {
            current.eval(seconds(switch_us - current_start), x, v, a);
            S reference[D], rv[D], ra[D];
            current.eval(seconds(frame_us - current_start), reference, rv, ra);
            S d2 = 0;
            for (int c = 0; c < D; ++c) d2 += (estimate[c] - reference[c]) * (estimate[c] - reference[c]);
            // A plan made after a reset starts one period late; comparing the
            // estimate with it one frame later would reset again. Skip once.
            if (std::sqrt(d2) > settings_.reset_distance && !after_reset_plan_) result.reset = true;
        }
        if (!have || result.reset)
            for (int c = 0; c < D; ++c) { x[c] = estimate[c] + estimate_velocity[c] * period; v[c] = estimate_velocity[c]; }

        // The planner needs one sphere: with none, place a small one 10 units to the side.
        if (count == 0) {
            for (int c = 0; c < D; ++c) { far_.center[c] = x[c]; far_.velocity[c] = S(0); }
            far_.center[1] += S(10);
            far_.radius = S(0.1);
            world = &far_; count = 1;
        }

        S distance = 0;
        for (int c = 0; c < D; ++c) distance += (goal[c] - x[c]) * (goal[c] - x[c]);
        S horizon = std::sqrt(distance) / settings_.cruise;
        if (horizon < settings_.min_horizon) horizon = settings_.min_horizon;
        if (horizon > settings_.max_horizon) horizon = settings_.max_horizon;

        // Commitment: the retained tail is what a new plan must beat, and a
        // new plan may not end later than the committed arrival.
        const bool have_tail = have && !result.reset && current.tail(seconds(switch_us - current_start), tail_);
        const bool committed = settings_.commit && commit_valid_ && have_tail;
        bool skip_solve = false;
        if (committed) {
            const S left = seconds(commit_arrival_ - switch_us);
            if (left < horizon) horizon = left;
            if (horizon < S(2) * period) skip_solve = true;   // the tail ends within two periods: keep it
        }

        const Time deadline = frame_us + settings_.budget_us;
        bool planned = false;
        if (skip_solve) {
            planner_.set_world(world, count);   // the tail is re-checked against this frame's obstacles
        } else {
            Vec<S, D> position, velocity, target;
            for (int c = 0; c < D; ++c) { position[c] = x[c]; velocity[c] = v[c]; target[c] = goal[c]; }
            typename Frame::Plan plan;
            planned = planner_.plan(position, velocity, target, horizon, world, count, plan, result.stats, [&] {
                const Time now = clock();
                return now >= deadline ? S(-1) : S(deadline - now) * S(1e-3);   // ms left
            });
            if (planned) {
                plan_.pieces = NSeg;
                for (int seg = 0; seg < NSeg; ++seg) {
                    for (int i = 0; i < 4; ++i)
                        for (int c = 0; c < D; ++c) plan_.p[seg][i][c] = plan.controls[c + D * (3 * seg + i)];
                    plan_.dur[seg] = plan.segment_duration;
                }
            }
        }
        const Time done_us = clock();
        result.planning_us = done_us - frame_us;
        result.late = done_us > switch_us;

        const S none = -std::numeric_limits<S>::infinity();
        S rho = none;
        const S tail_rho = have_tail ? clearance(tail_) : none;
        const bool eligible = committed && tail_rho > none;   // the rule applies while the tail certifies
        bool take_new = planned && !result.late && (rho = clearance(plan_)) > none;
        if (take_new && eligible) {
            const Time arrival = switch_us + microseconds(plan_.duration());
            if (arrival > commit_arrival_ + 1000) { take_new = false; result.reject = Reject::kLaterThanPromised; }   // 1 ms rounding slack
            else if (plan_.effort() > tail_.effort()) { take_new = false; result.reject = Reject::kCostlierThanTail; }
        }
        bool issued = false;
        if (take_new) {
            pending_ = plan_; issued = true; result.decision = Decision::kNewPlan;
            if (!eligible) ++recommits_;   // a new promise: the first plan, or after braking / reset / a lost tail
            commit_valid_ = true; commit_arrival_ = switch_us + microseconds(plan_.duration());
        } else if (have_tail && tail_rho > none) {
            rho = tail_rho;
            pending_ = tail_; issued = true; result.decision = Decision::kRetainedTail;   // keeps the committed arrival
        } else {
            braking(x, v, plan_);
            if ((rho = clearance(plan_)) > none) { pending_ = plan_; issued = true; result.decision = Decision::kBraking; }
            else result.decision = Decision::kFailure;
            commit_valid_ = false;   // the next certified plan makes a new promise
        }
        after_reset_plan_ = result.reset && result.decision == Decision::kNewPlan;
        result.clearance = issued ? rho : none;
        result.committed = commit_valid_;
        result.arrival_us = commit_valid_ ? commit_arrival_ : 0;
        if (issued) {
            pending_start_ = switch_us; pending_valid_ = true;
            // First trajectory: hold its start point until the switch time.
            if (!active_valid_) { active_ = pending_; active_start_ = switch_us; active_valid_ = true; }
        }
        return result;
    }

    // Reference at time now_us (activating the pending trajectory when due).
    // False until the first trajectory has been issued.
    bool reference(Time now_us, S* position, S* velocity, S* acceleration) {
        activate(now_us);
        if (!active_valid_) return false;
        active_.eval(seconds(now_us - active_start_), position, velocity, acceleration);
        return true;
    }

    // Certified clearance lower bound of a trajectory against the obstacles
    // of the latest step(); -inf unless certified with the safety margin.
    S clearance(const Trajectory& trajectory) {
        const S none = -std::numeric_limits<S>::infinity();
        S start = 0, controls[4 * D], minimum = std::numeric_limits<S>::infinity();
        for (int k = 0; k < trajectory.pieces; ++k) {
            if (!(trajectory.dur[k] > S(0))) return none;
            for (int i = 0; i < 4; ++i)
                for (int c = 0; c < D; ++c) controls[c + D * i] = trajectory.p[k][i][c];
            const S piece = planner_.clearance(controls, 1, trajectory.dur[k], start);
            if (!(piece > none)) return none;
            if (piece < minimum) minimum = piece;
            start += trajectory.dur[k];
        }
        return trajectory.pieces > 0 ? minimum : none;
    }

    // Trajectory that takes effect at the next switch time, if one is waiting.
    const Trajectory* pending() const { return pending_valid_ ? &pending_ : nullptr; }
    int commitments() const { return recommits_; }
    void reset() { active_valid_ = pending_valid_ = commit_valid_ = after_reset_plan_ = false; recommits_ = 0; }
    static constexpr std::size_t footprint() { return sizeof(Executor); }

private:
    static S seconds(Time us) { return S(us) * S(1e-6); }
    static Time microseconds(S s) { return Time(s * S(1e6)); }

    void activate(Time now_us) {
        if (pending_valid_ && now_us >= pending_start_) {
            active_ = pending_; active_start_ = pending_start_; active_valid_ = true; pending_valid_ = false;
        }
    }

    // Straight-line braking from (x, v), then hold.
    void braking(const S* x, const S* v, Trajectory& out) const {
        S speed = 0;
        for (int c = 0; c < D; ++c) speed += v[c] * v[c];
        speed = std::sqrt(speed);
        const S decel = settings_.brake_fraction * settings_.planner.core.max_acceleration;
        S stop = speed / decel;
        if (stop < S(1e-3)) stop = S(1e-3);
        out.pieces = 2;
        for (int c = 0; c < D; ++c) {
            const S a = speed > S(1e-6) ? -v[c] / speed * decel : S(0);
            const S end = x[c] + v[c] * stop + S(0.5) * a * stop * stop;
            out.p[0][0][c] = x[c];
            out.p[0][1][c] = x[c] + v[c] * stop / S(3);
            out.p[0][2][c] = x[c] + S(2) * v[c] * stop / S(3) + a * stop * stop / S(6);
            out.p[0][3][c] = end;
            for (int i = 0; i < 4; ++i) out.p[1][i][c] = end;
        }
        out.dur[0] = stop; out.dur[1] = settings_.brake_hold;
    }

    Settings settings_;
    Frame planner_;
    Trajectory active_, pending_, plan_, tail_;
    Time active_start_, pending_start_, commit_arrival_;
    Sphere far_;
    int recommits_;
    bool active_valid_, pending_valid_, commit_valid_, after_reset_plan_;
};

}  // namespace tinysdp_ct_embedded
