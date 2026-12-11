#include <continuous/polynomial_problem.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

#include <continuous/sos.hpp>

namespace tinysdp::continuous {

namespace {

Matrix reconstruct_y(const PolynomialSDPLayout& layout, const Vector& z) {
    Matrix y(layout.dimension, layout.latent_points);
    for (int column = 0; column < layout.latent_points; ++column) {
        for (int row = 0; row < layout.dimension; ++row) {
            y(row, column) = z(column * layout.dimension + row);
        }
    }
    return y;
}

Matrix local_block(const Matrix& matrix, int degree, int segment) {
    return matrix.block(segment * degree, segment * degree,
                        degree + 1, degree + 1);
}

Matrix local_gamma(const Matrix& gamma, int degree, int segment) {
    return gamma.middleCols(segment * degree, degree + 1);
}

Matrix obstacle_polynomial_matrix(const PolynomialPlanningProblem& problem,
                                  const PolynomialSDPLayout& layout,
                                  const Vector& z,
                                  int segment,
                                  int obstacle) {
    const Matrix gamma = local_gamma(
        reconstruct_gamma(layout, z), layout.degree, segment);
    const Matrix x = local_block(
        reconstruct_lifted_gram(layout, z), layout.degree, segment);
    const SphereObstacle& sphere = problem.spheres.at(obstacle);
    const tinytype radius = sphere.radius + problem.safety_margin;
    const Vector ones = Vector::Ones(layout.degree + 1);
    const Vector gamma_center = gamma.transpose() * sphere.center;
    return x - gamma_center * ones.transpose()
         - ones * gamma_center.transpose()
         + (sphere.center.squaredNorm() - radius * radius)
         * (ones * ones.transpose());
}

Vector coefficient_residual(const PolynomialPlanningProblem& problem,
                            const PolynomialSDPLayout& layout,
                            const Vector& z) {
    const int obstacle_count = static_cast<int>(problem.spheres.size());
    Vector residual(layout.num_segments * obstacle_count
                    * layout.coefficient_equalities);
    for (int segment = 0; segment < layout.num_segments; ++segment) {
        for (int obstacle = 0; obstacle < obstacle_count; ++obstacle) {
            const int pair = layout.pair_index(
                segment, obstacle, obstacle_count);
            const Matrix q0 = unpack_symmetric(
                z, layout.q0_offset(segment, obstacle, obstacle_count),
                layout.degree + 1);
            const Matrix q1 = unpack_symmetric(
                z, layout.q1_offset(segment, obstacle, obstacle_count),
                layout.degree);
            residual.segment(pair * layout.coefficient_equalities,
                             layout.coefficient_equalities) =
                bernstein_product_coefficients(
                    obstacle_polynomial_matrix(
                        problem, layout, z, segment, obstacle),
                    layout.degree)
                - bernstein_product_coefficients(q0, layout.degree)
                - bernstein_interval_multiplier_coefficients(
                    q1, layout.degree);
        }
    }
    return residual;
}

tinytype lifted_objective(const PolynomialPlanningProblem& problem,
                          const PolynomialSDPLayout& layout,
                          const Vector& z) {
    const Matrix x = reconstruct_lifted_gram(layout, z);
    const Matrix cost = derivative_cost_gram(
        layout.degree, problem.derivative_cost_order);
    tinytype objective = 0;
    for (int segment = 0; segment < layout.num_segments; ++segment) {
        const tinytype duration = problem.segment_durations[segment];
        const tinytype duration_scale = std::pow(
            duration, tinytype(1 - 2 * problem.derivative_cost_order));
        objective += duration_scale
                   * (cost * local_block(x, layout.degree, segment)).trace();
    }
    return objective;
}

TinyAffinePSD make_trajectory_block(const PolynomialSDPLayout& layout,
                                    int num_variables) {
    TinyAffinePSD block;
    block.name = "trajectory_moment";
    block.dimension = layout.dimension + layout.latent_points;
    block.constant = Matrix::Zero(block.dimension, block.dimension);
    block.constant.topLeftCorner(layout.dimension, layout.dimension).setIdentity();
    block.coefficients.assign(
        num_variables, Matrix::Zero(block.dimension, block.dimension));
    for (int column = 0; column < layout.latent_points; ++column) {
        for (int row = 0; row < layout.dimension; ++row) {
            const int variable = column * layout.dimension + row;
            block.coefficients[variable](
                row, layout.dimension + column) = 1;
            block.coefficients[variable](
                layout.dimension + column, row) = 1;
        }
    }
    for (int local = 0; local < layout.w_variables; ++local) {
        block.coefficients[layout.y_variables + local]
            .bottomRightCorner(layout.latent_points, layout.latent_points) =
            symmetric_basis_matrix(layout.latent_points, local);
    }
    return block;
}

tinytype route_value(const PolynomialPlanningProblem& problem,
                     const PolynomialSDPLayout& layout,
                     const Vector& z,
                     const RouteRestriction& restriction) {
    const Matrix gamma = local_gamma(
        reconstruct_gamma(layout, z), layout.degree, restriction.segment);
    const Vector position = gamma
        * bernstein_basis(layout.degree, restriction.s);
    const SphereObstacle& sphere = problem.spheres.at(restriction.obstacle);
    return restriction.direction.dot(position - sphere.center)
         - sphere.radius - restriction.margin;
}

}  // namespace

void PolynomialPlanningProblem::add_sphere(const Vector& center,
                                           tinytype radius) {
    if (center.size() != dimension) {
        throw std::invalid_argument("sphere center has the wrong dimension");
    }
    if (!(radius > tinytype(0))) {
        throw std::invalid_argument("sphere radius must be positive");
    }
    spheres.push_back({center, radius});
}

void PolynomialPlanningProblem::add_moving_sphere(const Vector& center, const Vector& velocity,
                                                  tinytype radius) {
    add_sphere(center, radius);
    if (velocity.size() != dimension || !velocity.allFinite())
        throw std::invalid_argument("sphere velocity has the wrong dimension");
    spheres.back().velocity = velocity;
}

void PolynomialPlanningProblem::require_static_spheres() const {
    for (const SphereObstacle& sphere : spheres)
        if (sphere.moving()) throw std::invalid_argument("this formulation requires static spheres");
}

tinytype PolynomialPlanningProblem::segment_start_time(int segment) const {
    tinytype time = 0;
    for (int i = 0; i < segment; ++i) time += segment_durations[i];
    return time;
}

Matrix PolynomialPlanningProblem::sphere_center_controls(int obstacle, int segment) const {
    const SphereObstacle& sphere = spheres[obstacle];
    Matrix controls(dimension, degree + 1);
    const tinytype start = segment_start_time(segment);
    // A linear function's Bernstein controls interpolate its endpoint values.
    for (int k = 0; k <= degree; ++k)
        controls.col(k) = sphere.center_at(start + segment_durations[segment] * tinytype(k) / degree);
    return controls;
}

void PolynomialPlanningProblem::add_route_restriction(
        int segment, tinytype s, const Vector& direction, int obstacle,
        tinytype margin) {
    route_restrictions.push_back(
        {segment, s, direction, obstacle, margin});
}

void PolynomialPlanningProblem::validate() const {
    if (dimension <= 0 || degree < 1 || num_segments < 1) {
        throw std::invalid_argument("invalid polynomial trajectory dimensions");
    }
    if (continuity_order < 0 || continuity_order >= degree) {
        throw std::invalid_argument("invalid continuity order");
    }
    if (derivative_cost_order < 0 || derivative_cost_order > degree) {
        throw std::invalid_argument("invalid derivative cost order");
    }
    if (start.size() != dimension || goal.size() != dimension
        || !start.allFinite() || !goal.allFinite()) {
        throw std::invalid_argument("invalid start or goal");
    }
    if (segment_durations.size() != static_cast<std::size_t>(num_segments)) {
        throw std::invalid_argument("one duration is required per segment");
    }
    for (tinytype duration : segment_durations) {
        if (!(duration > tinytype(0)) || !std::isfinite(duration)) {
            throw std::invalid_argument("segment durations must be positive");
        }
    }
    if (spheres.empty()) {
        throw std::invalid_argument("at least one sphere is required");
    }
    for (const SphereObstacle& sphere : spheres) {
        if (sphere.center.size() != dimension || !sphere.center.allFinite()
            || !(sphere.radius > tinytype(0)) || !std::isfinite(sphere.radius)
            || (sphere.velocity.size() != 0 && (sphere.velocity.size() != dimension
                                                || !sphere.velocity.allFinite()))) {
            throw std::invalid_argument("invalid sphere obstacle");
        }
    }
    for (const RouteRestriction& restriction : route_restrictions) {
        if (restriction.segment < 0 || restriction.segment >= num_segments
            || restriction.obstacle < 0
            || restriction.obstacle >= static_cast<int>(spheres.size())
            || !std::isfinite(restriction.s)
            || restriction.s < tinytype(0) || restriction.s > tinytype(1)
            || restriction.direction.size() != dimension
            || !restriction.direction.allFinite()
            || restriction.direction.norm() <= tinytype(0)
            || restriction.margin < tinytype(0)
            || !std::isfinite(restriction.margin)) {
            throw std::invalid_argument("invalid route restriction");
        }
    }
    if (safety_margin < tinytype(0) || !std::isfinite(safety_margin)) {
        throw std::invalid_argument("safety margin must be nonnegative");
    }
}

int PolynomialSDPLayout::pair_index(int segment, int obstacle,
                                    int obstacle_count) const {
    return segment * obstacle_count + obstacle;
}

int PolynomialSDPLayout::q0_offset(int segment, int obstacle,
                                   int obstacle_count) const {
    return common_variables
         + pair_index(segment, obstacle, obstacle_count)
         * obstacle_pair_variables;
}

int PolynomialSDPLayout::q1_offset(int segment, int obstacle,
                                   int obstacle_count) const {
    return q0_offset(segment, obstacle, obstacle_count) + q0_variables;
}

Matrix reconstruct_gamma(const PolynomialSDPLayout& layout, const Vector& z) {
    if (z.size() < layout.common_variables) {
        throw std::invalid_argument("solution vector is too small");
    }
    return layout.constant_control_points
         + reconstruct_y(layout, z) * layout.nullspace_basis.transpose();
}

Matrix reconstruct_lifted_gram(const PolynomialSDPLayout& layout,
                               const Vector& z) {
    if (z.size() < layout.common_variables) {
        throw std::invalid_argument("solution vector is too small");
    }
    const Matrix y = reconstruct_y(layout, z);
    const Matrix w = unpack_symmetric(
        z, layout.y_variables, layout.latent_points);
    const Matrix& c = layout.constant_control_points;
    const Matrix& f = layout.nullspace_basis;
    return c.transpose() * c + c.transpose() * y * f.transpose()
         + f * y.transpose() * c + f * w * f.transpose();
}

BuiltPolynomialSDP build_continuous_sdp(
        const PolynomialPlanningProblem& problem) {
    problem.validate();
    problem.require_static_spheres();
    BuiltPolynomialSDP built;
    PolynomialSDPLayout& layout = built.layout;
    layout.dimension = problem.dimension;
    layout.degree = problem.degree;
    layout.num_segments = problem.num_segments;
    layout.control_points = problem.degree * problem.num_segments + 1;
    const int affine_constraints = 2
        + problem.continuity_order * (problem.num_segments - 1);
    layout.latent_points = layout.control_points - affine_constraints;
    if (layout.latent_points <= 0) {
        throw std::invalid_argument(
            "endpoint/continuity conditions eliminate every control point");
    }
    layout.y_variables = problem.dimension * layout.latent_points;
    layout.w_variables = symmetric_variable_count(layout.latent_points);
    layout.common_variables = layout.y_variables + layout.w_variables;
    layout.q0_variables = symmetric_variable_count(problem.degree + 1);
    layout.q1_variables = symmetric_variable_count(problem.degree);
    layout.obstacle_pair_variables =
        layout.q0_variables + layout.q1_variables;
    layout.coefficient_equalities = 2 * problem.degree + 1;

    Matrix constraints = Matrix::Zero(
        affine_constraints, layout.control_points);
    constraints(0, 0) = 1;
    constraints(1, layout.control_points - 1) = 1;
    int constraint_row = 2;
    for (int junction = 1; junction < problem.num_segments; ++junction) {
        for (int order = 1; order <= problem.continuity_order; ++order) {
            const tinytype derivative_scale =
                falling_factorial(problem.degree, order);
            const tinytype left_scale = derivative_scale
                / std::pow(problem.segment_durations[junction - 1], order);
            const tinytype right_scale = derivative_scale
                / std::pow(problem.segment_durations[junction], order);
            const int left_start = (junction - 1) * problem.degree;
            const int right_start = junction * problem.degree;
            for (int term = 0; term <= order; ++term) {
                const tinytype sign = ((order - term) % 2 == 0)
                    ? tinytype(1) : tinytype(-1);
                constraints(constraint_row,
                            left_start + problem.degree - order + term) +=
                    left_scale * sign * binomial(order, term);
                constraints(constraint_row, right_start + term) -=
                    right_scale * sign * binomial(order, term);
            }
            ++constraint_row;
        }
    }
    layout.constant_control_points = Matrix::Zero(
        problem.dimension, layout.control_points);
    if (problem.continuity_order == 0) {
        // Preserve the original Phase 1/2 affine coordinates exactly: fixed
        // endpoints are the particular solution and every interior control
        // point is a canonical free variable. This matters on non-unique
        // optimal faces because ADMM's selected optimum is coordinate-sensitive.
        layout.constant_control_points.col(0) = problem.start;
        layout.constant_control_points.col(layout.control_points - 1) =
            problem.goal;
        layout.nullspace_basis = Matrix::Zero(
            layout.control_points, layout.latent_points);
        layout.nullspace_basis.block(
            1, 0, layout.latent_points, layout.latent_points).setIdentity();
    } else {
        Eigen::FullPivLU<Matrix> constraint_lu(constraints);
        if (constraint_lu.rank() != affine_constraints) {
            throw std::runtime_error(
                "endpoint/continuity constraint matrix is rank deficient");
        }
        layout.nullspace_basis = constraint_lu.kernel();
        tinytype total_duration = 0;
        for (tinytype duration : problem.segment_durations) {
            total_duration += duration;
        }
        tinytype segment_start_time = 0;
        for (int segment = 0; segment < problem.num_segments; ++segment) {
            for (int local = 0; local <= problem.degree; ++local) {
                const tinytype time = segment_start_time
                    + problem.segment_durations[segment]
                    * tinytype(local) / tinytype(problem.degree);
                const tinytype fraction = time / total_duration;
                layout.constant_control_points.col(
                    segment * problem.degree + local) =
                    (tinytype(1) - fraction) * problem.start
                    + fraction * problem.goal;
            }
            segment_start_time += problem.segment_durations[segment];
        }
    }
    if (layout.nullspace_basis.cols() != layout.latent_points
        || (constraints * layout.nullspace_basis).norm() > tinytype(1e-10)) {
        throw std::runtime_error("invalid spline nullspace parameterization");
    }
    if (affine_constraints > 2
        && (constraints.bottomRows(affine_constraints - 2)
            * layout.constant_control_points.transpose()).norm()
           > tinytype(1e-9)) {
        throw std::runtime_error(
            "straight-line particular spline violates boundary conditions");
    }

    const int obstacle_count = static_cast<int>(problem.spheres.size());
    TinyContinuousProblem& conic = built.conic;
    conic.num_variables = layout.common_variables
        + problem.num_segments * obstacle_count
        * layout.obstacle_pair_variables;
    const int equalities = problem.num_segments * obstacle_count
                         * layout.coefficient_equalities;
    const Vector zero = Vector::Zero(conic.num_variables);
    conic.objective_constant = lifted_objective(problem, layout, zero);
    conic.objective = Vector::Zero(conic.num_variables);
    conic.Aeq = Matrix::Zero(equalities, conic.num_variables);
    const Vector residual_constant = coefficient_residual(problem, layout, zero);
    for (int variable = 0; variable < conic.num_variables; ++variable) {
        Vector unit = Vector::Zero(conic.num_variables);
        unit(variable) = 1;
        conic.objective(variable) =
            lifted_objective(problem, layout, unit) - conic.objective_constant;
        conic.Aeq.col(variable) =
            coefficient_residual(problem, layout, unit) - residual_constant;
    }
    conic.beq = -residual_constant;

    conic.psd_blocks.push_back(
        make_trajectory_block(layout, conic.num_variables));
    for (int segment = 0; segment < problem.num_segments; ++segment) {
        for (int obstacle = 0; obstacle < obstacle_count; ++obstacle) {
            TinyAffinePSD q0;
            q0.name = "sos_q0_s" + std::to_string(segment)
                    + "_o" + std::to_string(obstacle);
            q0.dimension = problem.degree + 1;
            q0.constant = Matrix::Zero(q0.dimension, q0.dimension);
            q0.coefficients.assign(
                conic.num_variables,
                Matrix::Zero(q0.dimension, q0.dimension));
            for (int local = 0; local < layout.q0_variables; ++local) {
                q0.coefficients[layout.q0_offset(
                    segment, obstacle, obstacle_count) + local] =
                    symmetric_basis_matrix(q0.dimension, local);
            }
            conic.psd_blocks.push_back(std::move(q0));

            TinyAffinePSD q1;
            q1.name = "sos_q1_s" + std::to_string(segment)
                    + "_o" + std::to_string(obstacle);
            q1.dimension = problem.degree;
            q1.constant = Matrix::Zero(q1.dimension, q1.dimension);
            q1.coefficients.assign(
                conic.num_variables,
                Matrix::Zero(q1.dimension, q1.dimension));
            for (int local = 0; local < layout.q1_variables; ++local) {
                q1.coefficients[layout.q1_offset(
                    segment, obstacle, obstacle_count) + local] =
                    symmetric_basis_matrix(q1.dimension, local);
            }
            conic.psd_blocks.push_back(std::move(q1));
        }
    }
    for (std::size_t route = 0;
         route < problem.route_restrictions.size(); ++route) {
        TinyAffinePSD scalar;
        scalar.name = "route_" + std::to_string(route);
        scalar.dimension = 1;
        scalar.constant = Matrix::Constant(
            1, 1, route_value(problem, layout, zero,
                              problem.route_restrictions[route]));
        scalar.coefficients.assign(
            conic.num_variables, Matrix::Zero(1, 1));
        for (int variable = 0; variable < conic.num_variables; ++variable) {
            Vector unit = Vector::Zero(conic.num_variables);
            unit(variable) = 1;
            scalar.coefficients[variable](0, 0) =
                route_value(problem, layout, unit,
                            problem.route_restrictions[route])
                - scalar.constant(0, 0);
        }
        conic.psd_blocks.push_back(std::move(scalar));
    }
    conic.validate();
    return built;
}

}  // namespace tinysdp::continuous
