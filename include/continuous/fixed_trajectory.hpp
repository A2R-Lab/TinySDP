#pragma once

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <Eigen/Core>

namespace tinysdp::continuous {

// Allocation-free cubic trajectory storage and evaluation. These are physical
// trajectory operations, independent of the dynamically sized conic backend.
template<int Dimension, int MaxSegments, typename Scalar = double>
class FixedCubicTrajectory {
public:
    static_assert(Dimension > 0 && MaxSegments > 0);
    static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>,
                  "trajectory storage supports float or double");
    using Point = Eigen::Matrix<Scalar, Dimension, 1>;
    using Controls = Eigen::Matrix<Scalar, Dimension, 4>;
    struct Sample {
        Point position = Point::Zero();
        Point velocity = Point::Zero();
        Point acceleration = Point::Zero();
        Point jerk = Point::Zero();
        bool valid = false;
    };

    FixedCubicTrajectory() { for(auto& controls:controls_) controls.setZero(); }
    void clear() { count_ = 0; total_duration_ = 0; }
    bool append(const Controls& controls, Scalar duration) {
        if (count_ == MaxSegments || !controls.allFinite() ||
            !std::isfinite(duration) || duration <= 0 ||
            !std::isfinite(total_duration_ + duration)) return false;
        controls_[count_] = controls;
        durations_[count_++] = duration;
        total_duration_ += duration;
        return true;
    }
    int size() const { return count_; }
    Scalar duration() const { return total_duration_; }
    const Controls& controls(int segment) const { return controls_.at(segment); }
    Scalar segment_duration(int segment) const { return durations_.at(segment); }

    // Exact remaining polynomial pieces: no interpolation across knots and
    // no extrapolation past the old horizon. Execution requires revalidation.
    bool suffix(Scalar elapsed, FixedCubicTrajectory& output) const {
        if (&output == this || !count_ || !std::isfinite(elapsed)
            || elapsed < 0 || elapsed >= total_duration_) return false;
        // Snap a knot within roundoff of the requested control tick to that
        // tick. Subtracting identical values then leaves exactly zero, instead
        // of retaining a ~4e-17 s piece after ten 0.04 s slices of a 0.4 s piece.
        // Keep the arithmetic unchanged away from a knot.
        constexpr Scalar min_piece = Scalar(1e-9);
        int first = 0;
        while (first < count_) {
            const Scalar h = durations_[first];
            const Scalar roundoff = Scalar(8) * std::numeric_limits<Scalar>::epsilon()
                * std::max({Scalar(1), std::abs(h), std::abs(elapsed)});
            if (std::abs(h - elapsed) <= roundoff) elapsed = h;
            if (elapsed < h) break;
            elapsed -= h;
            ++first;
        }
        if (first == count_) return false;
        FixedCubicTrajectory remaining;
        const Scalar rest = durations_[first] - elapsed;
        // A sub-tolerance piece is discarded even if it was already present in
        // the input. Revalidation is required after this sub-nanosecond snap.
        if (rest >= min_piece) {
            const Scalar fraction = elapsed / durations_[first];
            Controls work = controls_[first], right;
            right.col(3) = work.col(3);
            for (int level = 1; level <= 3; ++level) {
                for (int column = 0; column <= 3-level; ++column)
                    work.col(column) = ((Scalar(1)-fraction)*work.col(column)
                        + fraction*work.col(column+1)).eval();
                right.col(3-level) = work.col(3-level);
            }
            if (!remaining.append(right, rest)) return false;
        }
        for (int segment = first+1; segment < count_; ++segment)
            if (durations_[segment] >= min_piece
                && !remaining.append(controls_[segment], durations_[segment])) return false;
        if (!remaining.size()) return false;
        output = remaining;
        return true;
    }

    Sample evaluate(Scalar time) const {
        Sample sample;
        if (!count_ || !std::isfinite(time) || time < 0 || time > total_duration_)
            return sample;
        int segment = 0;
        for (; segment + 1 < count_ && time > durations_[segment]; ++segment)
            time -= durations_[segment];
        const Scalar h = durations_[segment];
        const Scalar s = std::clamp(time / h, Scalar(0), Scalar(1));
        const Scalar q = 1 - s;
        const Controls& p = controls_[segment];
        sample.position = q*q*q*p.col(0) + 3*q*q*s*p.col(1)
                        + 3*q*s*s*p.col(2) + s*s*s*p.col(3);
        sample.velocity = (3/h) * (q*q*(p.col(1)-p.col(0))
                        + 2*q*s*(p.col(2)-p.col(1)) + s*s*(p.col(3)-p.col(2)));
        sample.acceleration = (6/(h*h)) * (q*(p.col(2)-2*p.col(1)+p.col(0))
                            + s*(p.col(3)-2*p.col(2)+p.col(1)));
        sample.jerk = (6/(h*h*h)) * (p.col(3)-3*p.col(2)+3*p.col(1)-p.col(0));
        sample.valid = sample.position.allFinite() && sample.velocity.allFinite()
            && sample.acceleration.allFinite() && sample.jerk.allFinite();
        return sample;
    }

    // Shift the warm guess on the original duration grid. Cubic Hermite
    // interpolation is exact when a new segment stays in one original piece;
    // a segment crossing an old knot is only a guess and must be recertified.
    // Beyond the old horizon, extrapolate at the terminal velocity (a hold
    // when the terminal velocity is zero). No safety label is carried over.
    bool shifted_guess(Scalar elapsed, FixedCubicTrajectory& output) const {
        if (&output == this || !count_ || !std::isfinite(elapsed) || elapsed < 0)
            return false;
        FixedCubicTrajectory shifted;
        Scalar time = elapsed;
        for (int segment = 0; segment < count_; ++segment) {
            const Scalar h = durations_[segment];
            const Sample a = extended_sample(time);
            const Sample b = extended_sample(time + h);
            if (!a.valid || !b.valid) return false;
            Controls p;
            p.col(0) = a.position;
            p.col(1) = a.position + (h/3)*a.velocity;
            p.col(2) = b.position - (h/3)*b.velocity;
            p.col(3) = b.position;
            if (!shifted.append(p, h)) return false;
            time += h;
        }
        output = shifted;
        return true;
    }

private:
    Sample extended_sample(Scalar time) const {
        if (time <= total_duration_) return evaluate(time);
        Sample result = evaluate(total_duration_);
        result.position += (time-total_duration_) * result.velocity;
        result.acceleration.setZero(); result.jerk.setZero();
        result.valid = result.valid && std::isfinite(time) && result.position.allFinite();
        return result;
    }
    std::array<Controls, MaxSegments> controls_{};
    std::array<Scalar, MaxSegments> durations_{};
    int count_ = 0;
    Scalar total_duration_ = 0;
};

// A conservative continuous sphere checker using interval de Casteljau
// subdivision. AABB separation proves each whole subcurve clear. It has fixed
// stack capacity and a caller-specified node budget; unresolved is never safe.
// Outward rounding requires normal IEEE arithmetic (no -ffast-math).
template<int Dimension, int MaxObstacles, int MaxDepth = 20>
class FixedSphereChecker {
public:
    static_assert(Dimension > 0 && MaxObstacles > 0 && MaxDepth > 0);
    static_assert(std::numeric_limits<double>::is_iec559);
#ifdef __FAST_MATH__
#error "FixedSphereChecker requires IEEE arithmetic without fast-math"
#endif
    using Point = Eigen::Matrix<double, Dimension, 1>;
    using Controls = Eigen::Matrix<double, Dimension, 4>;
    struct Sphere { Point center = Point::Zero(); double radius = 0; };
    enum class Status { kSafe, kUnresolved, kInvalid };
    struct Result {
        Status status = Status::kInvalid;
        int nodes = 0;
        double clearance_lower_bound = -std::numeric_limits<double>::infinity();
    };

    bool set_spheres(const Sphere* spheres, int count) {
        if (count < 0 || count > MaxObstacles || (count && !spheres)) return false;
        for (int i = 0; i < count; ++i)
            if (!spheres[i].center.allFinite() || !std::isfinite(spheres[i].radius)
                || spheres[i].radius <= 0) return false;
        for (int i = 0; i < count; ++i) spheres_[i] = spheres[i];
        count_ = count;
        return true;
    }

    template<int MaxSegments, typename Scalar>
    Result check(const FixedCubicTrajectory<Dimension, MaxSegments, Scalar>& trajectory,
                 double margin, int node_budget) {
        Result result;
        if (trajectory.size() == 0 || !std::isfinite(margin) || margin < 0 || node_budget < 1)
            return result;
        double minimum = std::numeric_limits<double>::infinity();
        for (int segment = 0; segment < trajectory.size(); ++segment) {
            for (int obstacle = 0; obstacle < count_; ++obstacle) {
                const Sphere& sphere = spheres_[obstacle];
                const double radius = up(sphere.radius + margin);
                const double required_squared = up(radius * radius);
                if (!std::isfinite(required_squared)) return result;
                int used = 1;
                stack_[0].lo = trajectory.controls(segment).template cast<double>();
                stack_[0].hi = stack_[0].lo;
                stack_[0].depth = 0;
                while (used) {
                    if (result.nodes >= node_budget) {
                        result.status = Status::kUnresolved;
                        return result;
                    }
                    const Node node = stack_[--used];
                    ++result.nodes;
                    double distance_squared = 0;
                    for (int coordinate = 0; coordinate < Dimension; ++coordinate) {
                        const double lower = node.lo.row(coordinate).minCoeff();
                        const double upper = node.hi.row(coordinate).maxCoeff();
                        double distance = 0;
                        if (sphere.center(coordinate) < lower)
                            distance = std::max(0.0, down(lower - sphere.center(coordinate)));
                        else if (sphere.center(coordinate) > upper)
                            distance = std::max(0.0, down(sphere.center(coordinate) - upper));
                        distance_squared = std::max(0.0,
                            down(distance_squared + std::max(0.0, down(distance*distance))));
                    }
                    if (distance_squared > required_squared) {
                        minimum = std::min(minimum,
                            down(down(std::sqrt(distance_squared)) - sphere.radius));
                        continue;
                    }
                    if (node.depth == MaxDepth) {
                        result.status = Status::kUnresolved;
                        return result;
                    }
                    Node left, right;
                    split(node, left, right);
                    stack_[used++] = right;
                    stack_[used++] = left;
                }
            }
        }
        result.status = Status::kSafe;
        result.clearance_lower_bound = minimum;
        return result;
    }

private:
    struct Node { Controls lo = Controls::Zero(), hi = Controls::Zero(); int depth = 0; };
    static double down(double value) {
        return std::nextafter(value, -std::numeric_limits<double>::infinity());
    }
    static double up(double value) {
        return std::nextafter(value, std::numeric_limits<double>::infinity());
    }
    static void split(const Node& source, Node& left, Node& right) {
        Controls lo = source.lo, hi = source.hi;
        left.depth = right.depth = source.depth + 1;
        left.lo.col(0) = lo.col(0); left.hi.col(0) = hi.col(0);
        right.lo.col(3) = lo.col(3); right.hi.col(3) = hi.col(3);
        for (int level = 1; level <= 3; ++level) {
            for (int column = 0; column <= 3-level; ++column) {
                for (int coordinate = 0; coordinate < Dimension; ++coordinate) {
                    lo(coordinate, column) = down(down(lo(coordinate, column)
                        + lo(coordinate, column+1)) * 0.5);
                    hi(coordinate, column) = up(up(hi(coordinate, column)
                        + hi(coordinate, column+1)) * 0.5);
                }
            }
            left.lo.col(level) = lo.col(0); left.hi.col(level) = hi.col(0);
            right.lo.col(3-level) = lo.col(3-level);
            right.hi.col(3-level) = hi.col(3-level);
        }
    }
    std::array<Sphere, MaxObstacles> spheres_{};
    std::array<Node, MaxDepth + 1> stack_{};
    int count_ = 0;
};

}  // namespace tinysdp::continuous
