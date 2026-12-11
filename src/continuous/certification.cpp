#include <continuous/certification.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

#include <Eigen/Eigenvalues>

namespace tinysdp::continuous {

namespace {

// Relative position (trajectory minus center controls) in Bernstein form.
std::vector<tinytype> squared_distance_polynomial(
        const Matrix& relative, const SphereObstacle& sphere) {
    const int degree = static_cast<int>(relative.cols()) - 1;
    std::vector<tinytype> margin(2 * degree + 1, tinytype(0));
    for (int coordinate = 0; coordinate < relative.rows(); ++coordinate) {
        Vector bernstein = relative.row(coordinate).transpose();
        std::vector<tinytype> power = bernstein_to_power(bernstein);
        for (int left = 0; left <= degree; ++left) {
            for (int right = 0; right <= degree; ++right) {
                margin[left + right] += power[left] * power[right];
            }
        }
    }
    margin[0] -= sphere.radius * sphere.radius;
    return margin;
}

}  // namespace

const char* physical_status_name(PhysicalStatus status) {
    switch (status) {
        case PhysicalStatus::kCertified:
            return "certified";
        case PhysicalStatus::kCollision:
            return "collision";
        case PhysicalStatus::kInconclusive:
            return "inconclusive";
    }
    return "inconclusive";
}

PhysicalCertificate certify_constant_acceleration(
        const Vector& position, const Vector& velocity, const Vector& acceleration,
        tinytype duration, const std::vector<SphereObstacle>& spheres,
        tinytype safety_margin) {
    if (position.size() != velocity.size() || position.size() != acceleration.size()
        || !position.allFinite() || !velocity.allFinite() || !acceleration.allFinite()
        || !std::isfinite(duration) || duration <= 0) {
        throw std::invalid_argument("invalid constant acceleration interval");
    }
    PolynomialPlanningProblem problem;
    problem.dimension = position.size(); problem.degree = 2;
    problem.start = position;
    problem.goal = position + duration * velocity + tinytype(0.5) * duration * duration * acceleration;
    problem.segment_durations = {duration}; problem.spheres = spheres;
    problem.safety_margin = safety_margin;
    Matrix gamma(problem.dimension, 3);
    gamma.col(0) = position;
    gamma.col(1) = position + tinytype(0.5) * duration * velocity;
    gamma.col(2) = problem.goal;
    return certify_sphere_avoidance(problem, gamma, true);
}

std::vector<tinytype> real_unit_interval_roots(
        std::vector<tinytype> coefficients,
        tinytype coefficient_tolerance,
        tinytype imaginary_tolerance) {
    while (coefficients.size() > 1
           && std::abs(coefficients.back()) <= coefficient_tolerance) {
        coefficients.pop_back();
    }
    const int degree = static_cast<int>(coefficients.size()) - 1;
    std::vector<tinytype> roots;
    if (degree <= 0) return roots;
    const tinytype leading = coefficients.back();
    Matrix companion = Matrix::Zero(degree, degree);
    for (int row = 1; row < degree; ++row) companion(row, row - 1) = 1;
    for (int row = 0; row < degree; ++row) {
        companion(row, degree - 1) = -coefficients[row] / leading;
    }
    Eigen::EigenSolver<Matrix> eigensolver(companion, false);
    if (eigensolver.info() != Eigen::Success) {
        throw std::runtime_error("stationary-point root solve failed");
    }
    for (int index = 0; index < degree; ++index) {
        const std::complex<tinytype> root = eigensolver.eigenvalues()(index);
        if (std::abs(root.imag()) <= imaginary_tolerance
            && root.real() >= -coefficient_tolerance
            && root.real() <= tinytype(1) + coefficient_tolerance) {
            roots.push_back(std::clamp(
                root.real(), tinytype(0), tinytype(1)));
        }
    }
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end(),
                            [coefficient_tolerance](tinytype left,
                                                    tinytype right) {
                                return std::abs(left - right)
                                    <= coefficient_tolerance;
                            }),
                roots.end());
    return roots;
}

PhysicalCertificate certify_sphere_avoidance(
        const PolynomialPlanningProblem& problem,
        const Matrix& gamma,
        bool numerical_solution_valid,
        tinytype verification_tolerance) {
    problem.validate();
    const int expected_points = problem.degree * problem.num_segments + 1;
    if (gamma.rows() != problem.dimension || gamma.cols() != expected_points) {
        throw std::invalid_argument(
            "trajectory has the wrong shape for physical certification");
    }
    if (!gamma.allFinite() || !std::isfinite(verification_tolerance)
        || verification_tolerance < 0) {
        throw std::invalid_argument("non-finite trajectory or invalid certificate tolerance");
    }
    PhysicalCertificate certificate;
    tinytype segment_start_time = 0;
    for (int segment = 0; segment < problem.num_segments; ++segment) {
        const Matrix local = gamma.middleCols(
            segment * problem.degree, problem.degree + 1);
        for (std::size_t obstacle = 0;
             obstacle < problem.spheres.size(); ++obstacle) {
            const Matrix relative = local - problem.sphere_center_controls(
                static_cast<int>(obstacle), segment);
            const std::vector<tinytype> polynomial =
                squared_distance_polynomial(relative, problem.spheres[obstacle]);
            std::vector<tinytype> derivative(polynomial.size() - 1);
            for (std::size_t order = 1; order < polynomial.size(); ++order) {
                derivative[order - 1] = tinytype(order) * polynomial[order];
            }
            std::vector<tinytype> candidates{tinytype(0), tinytype(1)};
            const std::vector<tinytype> roots =
                real_unit_interval_roots(std::move(derivative));
            candidates.insert(candidates.end(), roots.begin(), roots.end());
            for (tinytype s : candidates) {
                const tinytype margin =
                    evaluate_power_polynomial(polynomial, s);
                certificate.minimum_squared_margin = std::min(
                    certificate.minimum_squared_margin, margin);
                // Squared margins have a radius-dependent scale. The witness
                // and acceptance decision must use the least physical clearance.
                const tinytype clearance = (
                    relative * bernstein_basis(problem.degree, s)).norm()
                    - problem.spheres[obstacle].radius;
                if (clearance < certificate.minimum_clearance) {
                    certificate.minimum_clearance = clearance;
                    certificate.required_clearance_margin =
                        certificate.minimum_clearance - problem.safety_margin;
                    certificate.worst_segment = segment;
                    certificate.worst_obstacle = static_cast<int>(obstacle);
                    certificate.local_s = s;
                    certificate.global_time = segment_start_time
                        + s * problem.segment_durations[segment];
                }
            }
        }
        segment_start_time += problem.segment_durations[segment];
    }

    if (certificate.minimum_clearance < -verification_tolerance) {
        certificate.status = PhysicalStatus::kCollision;
    } else if (numerical_solution_valid
               && certificate.required_clearance_margin
                  > verification_tolerance) {
        certificate.status = PhysicalStatus::kCertified;
    } else {
        certificate.status = PhysicalStatus::kInconclusive;
    }
    return certificate;
}

}  // namespace tinysdp::continuous
