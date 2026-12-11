#pragma once

#include <limits>
#include <string>
#include <vector>

#include <continuous/polynomial_problem.hpp>

namespace tinysdp::continuous {

enum class PhysicalStatus {
    kCertified,
    kCollision,
    kInconclusive,
};

const char* physical_status_name(PhysicalStatus status);

struct PhysicalCertificate {
    PhysicalStatus status = PhysicalStatus::kInconclusive;
    // Independent minimum of distance^2 - radius^2 across all spheres.
    // The witness below instead identifies minimum_clearance.
    tinytype minimum_squared_margin =
        std::numeric_limits<tinytype>::infinity();
    tinytype minimum_clearance =
        std::numeric_limits<tinytype>::infinity();
    tinytype required_clearance_margin =
        std::numeric_limits<tinytype>::infinity();
    int worst_segment = -1;
    int worst_obstacle = -1;
    tinytype local_s = 0;
    tinytype global_time = 0;
};

// Finds every stationary point of every degree-2d squared-distance
// polynomial and checks both interval endpoints. No time sampling is used.
PhysicalCertificate certify_sphere_avoidance(
    const PolynomialPlanningProblem& problem,
    const Matrix& gamma,
    bool numerical_solution_valid,
    tinytype verification_tolerance = tinytype(1e-7));

// Exact stationary-point check of p + v*t + a*t^2/2, 0 <= t <= duration.
PhysicalCertificate certify_constant_acceleration(
    const Vector& position, const Vector& velocity, const Vector& acceleration,
    tinytype duration, const std::vector<SphereObstacle>& spheres,
    tinytype safety_margin = 0);

std::vector<tinytype> real_unit_interval_roots(
    std::vector<tinytype> power_coefficients,
    tinytype coefficient_tolerance = tinytype(1e-12),
    tinytype imaginary_tolerance = tinytype(1e-9));

}  // namespace tinysdp::continuous
