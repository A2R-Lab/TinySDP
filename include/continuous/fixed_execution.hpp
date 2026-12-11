#pragma once
#include <continuous/fixed_trajectory.hpp>

namespace tinysdp::continuous {

// Allocation-free execution gate for a cubic point-robot double integrator in
// a static sphere snapshot. It checks the entire returned trajectory. Tracking
// error bounds, changing obstacles during execution, and plant actuation are
// caller responsibilities; this is not a recursive-feasibility theorem.
template<int Dimension, int MaxSegments, int MaxObstacles, int MaxDepth = 20>
class FixedExecutionGate {
public:
    static_assert(MaxSegments >= 2, "braking plus terminal hold needs two segments");
    using Trajectory = FixedCubicTrajectory<Dimension,MaxSegments>;
    using Point = typename Trajectory::Point;
    using Checker = FixedSphereChecker<Dimension,MaxObstacles,MaxDepth>;
    using Sphere = typename Checker::Sphere;
    struct State { Point position = Point::Zero(); Point velocity = Point::Zero(); };
    struct Limits {
        Point velocity = Point::Ones();
        Point acceleration = Point::Ones();
        double margin = 0;
        double boundary_tolerance = 1e-7;
        double constraint_tolerance = 1e-7;
        double max_brake_duration = 5;
    };
    enum class Status { kNewPlan, kRetainedSuffix, kBraking, kNoSafePlan };
    struct Result {
        Status status = Status::kNoSafePlan;
        Trajectory trajectory;
        int certificate_nodes = 0;
        double clearance_lower_bound = -std::numeric_limits<double>::infinity();
        bool executable() const { return status != Status::kNoSafePlan; }
    };

    // candidate must begin at now. A late candidate is ignored. work_budget
    // is shared across candidate, retained suffix, and braking certificates;
    // exhaustion yields explicit failure, never an unchecked command.
    Result select(double now, const State& measured, const Sphere* spheres, int count,
                  const Limits& limits, double minimum_duration, int work_budget,
                  const Trajectory* candidate = nullptr, bool candidate_on_time = true) {
        Result result;
        if (!std::isfinite(now) || now < last_call_ || !measured.position.allFinite()
            || !measured.velocity.allFinite() || !valid(limits)
            || !std::isfinite(minimum_duration) || minimum_duration <= 0 || work_budget < 1
            || !checker_.set_spheres(spheres,count)) return result;
        last_call_ = now;
        int remaining = work_budget;
        const auto accept = [&](const Trajectory& plan, Status status) {
            if (remaining < 1 || !dynamics(plan,measured,limits,minimum_duration)) return false;
            const auto certificate = checker_.check(plan,limits.margin,remaining);
            remaining -= certificate.nodes;
            result.certificate_nodes += certificate.nodes;
            if (certificate.status != Checker::Status::kSafe) return false;
            result.status = status;
            result.trajectory = plan;
            result.clearance_lower_bound = certificate.clearance_lower_bound;
            retained_ = plan; retained_at_ = now; has_retained_ = true;
            return true;
        };
        if (candidate && candidate_on_time && accept(*candidate,Status::kNewPlan)) return result;
        Trajectory suffix;
        if (has_retained_ && retained_.suffix(now-retained_at_,suffix)
            && accept(suffix,Status::kRetainedSuffix)) return result;
        Trajectory braking;
        if (make_braking(measured,limits,minimum_duration,braking)
            && accept(braking,Status::kBraking)) return result;
        // The caller receives no executable trajectory or control on failure.
        return result;
    }

private:
    static bool valid(const Limits& limits) {
        return limits.velocity.allFinite() && limits.acceleration.allFinite()
            && (limits.velocity.array() >= 0).all() && (limits.acceleration.array() >= 0).all()
            && std::isfinite(limits.margin) && limits.margin >= 0
            && std::isfinite(limits.boundary_tolerance) && limits.boundary_tolerance >= 0
            && std::isfinite(limits.constraint_tolerance) && limits.constraint_tolerance >= 0
            && std::isfinite(limits.max_brake_duration) && limits.max_brake_duration > 0;
    }
    static bool near(const Point& a,const Point& b,double tolerance) {
        return (a-b).cwiseAbs().maxCoeff() <= tolerance;
    }
    static bool dynamics(const Trajectory& plan,const State& state,
                         const Limits& limits,double minimum_duration) {
        if (plan.size() == 0 || plan.duration() < minimum_duration) return false;
        const auto start = plan.evaluate(0);
        if (!start.valid || !near(start.position,state.position,limits.boundary_tolerance)
            || !near(start.velocity,state.velocity,limits.boundary_tolerance)) return false;
        for (int segment = 0; segment < plan.size(); ++segment) {
            const auto& p = plan.controls(segment);
            const double h = plan.segment_duration(segment);
            for (int j = 0; j < 3; ++j) {
                const Point velocity = (3/h)*(p.col(j+1)-p.col(j));
                if (!velocity.allFinite() || (velocity.cwiseAbs()-limits.velocity).maxCoeff()
                    > limits.constraint_tolerance) return false;
            }
            for (int j = 0; j < 2; ++j) {
                const Point acceleration = (6/(h*h))*(p.col(j+2)-2*p.col(j+1)+p.col(j));
                if (!acceleration.allFinite() || (acceleration.cwiseAbs()-limits.acceleration).maxCoeff()
                    > limits.constraint_tolerance) return false;
            }
            if (segment+1 < plan.size()) {
                const auto& next = plan.controls(segment+1);
                if (!near(p.col(3),next.col(0),limits.boundary_tolerance)
                    || !near((3/h)*(p.col(3)-p.col(2)),
                        (3/plan.segment_duration(segment+1))*(next.col(1)-next.col(0)),
                        limits.boundary_tolerance)) return false;
            }
        }
        return true;
    }
    static bool make_braking(const State& state,const Limits& limits,double hold_duration,
                             Trajectory& output) {
        double duration = hold_duration;
        for (int coordinate = 0; coordinate < Dimension; ++coordinate) {
            if (state.velocity(coordinate) == 0) continue;
            if (limits.acceleration(coordinate) <= 0) return false;
            duration = std::max(duration,std::abs(state.velocity(coordinate))/limits.acceleration(coordinate));
        }
        if (!std::isfinite(duration) || duration > limits.max_brake_duration) return false;
        typename Trajectory::Controls controls;
        controls.col(0) = state.position;
        controls.col(1) = state.position+(duration/3)*state.velocity;
        controls.col(2) = controls.col(3) = state.position+(duration/2)*state.velocity;
        Trajectory candidate;
        if (!candidate.append(controls,duration)) return false;
        controls.col(0) = controls.col(1) = controls.col(2) = controls.col(3);
        if (!candidate.append(controls,hold_duration)) return false;
        output = candidate;
        return true;
    }
    Checker checker_;
    Trajectory retained_;
    double retained_at_ = 0;
    double last_call_ = -std::numeric_limits<double>::infinity();
    bool has_retained_ = false;
};
} // namespace tinysdp::continuous
