#pragma once

// Nondimensionalized planning problems. The lifted moment matrix
// [1 x^T; x X] mixes entries of order 1, L, and L^2 for coordinates of size
// L, so every SDP solver loses accuracy as the scene grows. Planning in
// coordinates x_hat = (x - origin) / length keeps those entries O(1).
// Durations are unchanged; velocities and accelerations scale by 1/length.
// The objective scales by 1/length^2, which does not change its minimizers.

#include <continuous/chain_problem.hpp>

#include <algorithm>

namespace tinysdp::continuous::engine {

struct Normalization {
    Vector origin;
    tinytype length = 1;

    // Physical control points from normalized ones.
    Matrix physical(const Matrix& normalized_gamma) const {
        return (length * normalized_gamma).colwise() + origin;
    }
};

// Origin at the start-goal midpoint, length half the start-goal distance but
// at least `minimum_length`. Receding-horizon callers should pass a floor on
// the scene scale: near the goal start and goal coincide, and without one the
// obstacles would be pushed to huge normalized distances.
inline Normalization make_normalization(const PolynomialPlanningProblem& p,
                                        tinytype minimum_length = tinytype(1e-9)) {
    Normalization n;
    n.origin = 0.5 * (p.start + p.goal);
    n.length = std::max(minimum_length, tinytype(0.5) * (p.goal - p.start).norm());
    return n;
}

inline PolynomialPlanningProblem normalize(const PolynomialPlanningProblem& p, const Normalization& n) {
    PolynomialPlanningProblem q = p;
    q.start = (p.start - n.origin) / n.length;
    q.goal = (p.goal - n.origin) / n.length;
    q.safety_margin = p.safety_margin / n.length;
    for (auto& sphere : q.spheres) {
        sphere.center = (sphere.center - n.origin) / n.length;
        sphere.radius /= n.length;
        if (sphere.velocity.size()) sphere.velocity /= n.length;
    }
    for (auto& route : q.route_restrictions) route.margin /= n.length;
    return q;
}

inline ChainKinematicConstraints normalize(const ChainKinematicConstraints& k, const Normalization& n) {
    ChainKinematicConstraints q = k;
    if (q.start_velocity.size()) q.start_velocity /= n.length;
    if (q.goal_velocity.size()) q.goal_velocity /= n.length;
    if (q.max_velocity.size()) q.max_velocity /= n.length;
    if (q.max_acceleration.size()) q.max_acceleration /= n.length;
    q.max_thrust_acceleration /= n.length;
    if (q.gravity.size()) q.gravity /= n.length;
    return q;
}

}  // namespace tinysdp::continuous::engine
