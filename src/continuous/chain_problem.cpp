#include <continuous/chain_problem.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <Eigen/QR>

#include <continuous/sos.hpp>

namespace tinysdp::continuous {
namespace {

int gamma_variable(const ChainPolynomialSDPLayout& layout, int segment,
                   int row, int column) {
    return layout.gamma_offsets.at(segment)
         + column * layout.dimension + row;
}

int cross_variable(const ChainPolynomialSDPLayout& layout, int junction,
                   int row, int column) {
    const int points = layout.degree + 1;
    return layout.cross_offsets.at(junction) + row * points + column;
}

Matrix endpoint_map(int degree, int order, tinytype duration, bool at_end) {
    const int points = degree + 1;
    Matrix map = Matrix::Zero(points, order + 1);
    for (int derivative = 0; derivative <= order; ++derivative) {
        const tinytype scale = falling_factorial(degree, derivative)
            / std::pow(duration, derivative);
        for (int term = 0; term <= derivative; ++term) {
            const int control = at_end
                ? degree - derivative + term : term;
            const tinytype sign = (derivative - term) % 2 == 0
                ? tinytype(1) : tinytype(-1);
            map(control, derivative) += scale * sign
                * binomial(derivative, term);
        }
    }
    return map;
}

void add_row(std::vector<Vector>& rows, std::vector<tinytype>& rhs,
             const Vector& row, tinytype value) {
    rows.push_back(row);
    rhs.push_back(value);
}

TinyAffinePSD empty_block(const std::string& name, int dimension,
                          int /* variables */) {
    TinyAffinePSD block;
    block.name = name;
    block.dimension = dimension;
    block.constant = Matrix::Zero(dimension, dimension);
    return block;
}

void put_gamma(TinyAffinePSD& block,
               const ChainPolynomialSDPLayout& layout,
               int segment, int column_offset) {
    const int points = layout.degree + 1;
    for (int control = 0; control < points; ++control) {
        for (int row = 0; row < layout.dimension; ++row) {
            Matrix& coefficient = block.sparse_coefficient(
                gamma_variable(layout, segment, row, control));
            coefficient(row, column_offset + control) = 1;
            coefficient(column_offset + control, row) = 1;
        }
    }
}

void put_gram(TinyAffinePSD& block,
              const ChainPolynomialSDPLayout& layout,
              int segment, int column_offset) {
    const int points = layout.degree + 1;
    for (int local = 0; local < symmetric_variable_count(points); ++local) {
        block.sparse_coefficient(layout.gram_offsets[segment] + local)
            .block(column_offset, column_offset, points, points) =
            symmetric_basis_matrix(points, local);
    }
}

}  // namespace

void ChainKinematicConstraints::validate(const PolynomialPlanningProblem& problem) const {
    const auto check = [&](const Vector& value, bool bound) {
        if (value.size() == 0) return;
        if (value.size() != problem.dimension || !value.allFinite()
            || (bound && (value.array() < 0).any()))
            throw std::invalid_argument("invalid chain kinematic condition");
    };
    check(start_velocity, false); check(goal_velocity, false);
    check(max_velocity, true); check(max_acceleration, true);
    if (max_thrust_acceleration < 0 || (max_thrust_acceleration > 0 && gravity.size() != problem.dimension))
        throw std::invalid_argument("invalid thrust cone");
    const bool enabled = start_velocity.size() || goal_velocity.size()
        || max_velocity.size() || max_acceleration.size();
    if (enabled && (problem.degree < 3 ||
        (problem.num_segments > 1 && problem.continuity_order < 1)))
        throw std::invalid_argument("chain kinematics require degree >= 3 and C1 junctions");
}

std::vector<TinyAffinePSD> build_chain_route_constraints(
        const PolynomialPlanningProblem& problem,
        const ChainPolynomialSDPLayout& layout) {
    problem.validate();
    problem.require_static_spheres();
    if (layout.dimension != problem.dimension || layout.degree != problem.degree
        || layout.num_segments != problem.num_segments
        || layout.obstacle_count != static_cast<int>(problem.spheres.size())) {
        throw std::invalid_argument("route problem does not match chain layout");
    }
    std::vector<TinyAffinePSD> blocks;
    for (std::size_t route = 0; route < problem.route_restrictions.size();
         ++route) {
        const RouteRestriction& restriction = problem.route_restrictions[route];
        const SphereObstacle& sphere = problem.spheres[restriction.obstacle];
        const Vector basis = bernstein_basis(problem.degree, restriction.s);
        TinyAffinePSD scalar = empty_block(
            "route_" + std::to_string(route), 1, layout.num_variables);
        scalar.constant(0, 0) = -restriction.direction.dot(sphere.center)
            - sphere.radius - restriction.margin;
        for (int control = 0; control <= problem.degree; ++control) {
            for (int coordinate = 0; coordinate < problem.dimension;
                 ++coordinate) {
                scalar.sparse_coefficient(gamma_variable(
                    layout, restriction.segment, coordinate, control))(0, 0) =
                    basis(control) * restriction.direction(coordinate);
            }
        }
        blocks.push_back(std::move(scalar));
    }

    return blocks;
}

Matrix reconstruct_chain_segment_gamma(
        const ChainPolynomialSDPLayout& layout, const Vector& z,
        int segment) {
    const int points = layout.degree + 1;
    Matrix gamma(layout.dimension, points);
    for (int control = 0; control < points; ++control) {
        for (int row = 0; row < layout.dimension; ++row) {
            gamma(row, control) = z(gamma_variable(
                layout, segment, row, control));
        }
    }
    return gamma;
}

Matrix reconstruct_chain_segment_gram(
        const ChainPolynomialSDPLayout& layout, const Vector& z,
        int segment) {
    return unpack_symmetric(
        z, layout.gram_offsets.at(segment), layout.degree + 1);
}

Matrix reconstruct_chain_cross_gram(
        const ChainPolynomialSDPLayout& layout, const Vector& z,
        int junction) {
    const int points = layout.degree + 1;
    Matrix cross(points, points);
    for (int row = 0; row < points; ++row) {
        for (int column = 0; column < points; ++column) {
            cross(row, column) = z(cross_variable(
                layout, junction, row, column));
        }
    }
    return cross;
}

Matrix reconstruct_chain_gamma(
        const ChainPolynomialSDPLayout& layout, const Vector& z) {
    Matrix gamma(layout.dimension,
                 layout.degree * layout.num_segments + 1);
    gamma.leftCols(layout.degree + 1) =
        reconstruct_chain_segment_gamma(layout, z, 0);
    for (int segment = 1; segment < layout.num_segments; ++segment) {
        gamma.middleCols(segment * layout.degree + 1, layout.degree) =
            reconstruct_chain_segment_gamma(layout, z, segment)
                .rightCols(layout.degree);
    }
    return gamma;
}

tinytype chain_junction_residual(
        const PolynomialPlanningProblem& problem,
        const ChainPolynomialSDPLayout& layout, const Vector& z) {
    tinytype residual = 0;
    for (int junction = 0; junction + 1 < layout.num_segments;
         ++junction) {
        const Matrix left_map = endpoint_map(
            layout.degree, problem.continuity_order,
            problem.segment_durations[junction], true);
        const Matrix right_map = endpoint_map(
            layout.degree, problem.continuity_order,
            problem.segment_durations[junction + 1], false);
        const Matrix left_gamma = reconstruct_chain_segment_gamma(
            layout, z, junction);
        const Matrix right_gamma = reconstruct_chain_segment_gamma(
            layout, z, junction + 1);
        const Matrix left_x = reconstruct_chain_segment_gram(
            layout, z, junction);
        const Matrix right_x = reconstruct_chain_segment_gram(
            layout, z, junction + 1);
        const Matrix cross = reconstruct_chain_cross_gram(
            layout, z, junction);
        residual = std::max(residual,
            (left_gamma * left_map - right_gamma * right_map)
                .cwiseAbs().maxCoeff());
        residual = std::max(residual,
            (left_x * left_map - cross * right_map)
                .cwiseAbs().maxCoeff());
        residual = std::max(residual,
            (cross.transpose() * left_map - right_x * right_map)
                .cwiseAbs().maxCoeff());
    }
    return residual;
}

ChainKinematicCertificate certify_chain_kinematics(
        const PolynomialPlanningProblem& problem,
        const ChainPolynomialSDPLayout& layout, const Vector& z,
        const ChainKinematicConstraints& kinematics, tinytype tolerance) {
    problem.validate();
    kinematics.validate(problem);
    if (!std::isfinite(tolerance) || tolerance < 0 || !z.allFinite()
        || z.size() != layout.num_variables || layout.dimension != problem.dimension
        || layout.degree != problem.degree || layout.num_segments != problem.num_segments)
        throw std::invalid_argument("invalid chain kinematic certificate input");
    ChainKinematicCertificate certificate;
    for (int side = 0; side < 2; ++side) {
        const int segment = side == 0 ? 0 : problem.num_segments - 1;
        const Matrix gamma = reconstruct_chain_segment_gamma(layout, z, segment);
        const Vector& position = side == 0 ? problem.start : problem.goal;
        const Vector& velocity = side == 0 ? kinematics.start_velocity : kinematics.goal_velocity;
        const Matrix map = endpoint_map(problem.degree, 1,
            problem.segment_durations[segment], side != 0);
        certificate.boundary_residual = std::max(certificate.boundary_residual,
            (gamma * map.col(0) - position).lpNorm<Eigen::Infinity>());
        if (velocity.size())
            certificate.boundary_residual = std::max(certificate.boundary_residual,
                (gamma * map.col(1) - velocity).lpNorm<Eigen::Infinity>());
    }
    for (int segment = 0; segment < problem.num_segments; ++segment) {
        const Matrix gamma = reconstruct_chain_segment_gamma(layout, z, segment);
        for (int order : {1, 2}) {
            const Vector& limit = order == 1 ? kinematics.max_velocity : kinematics.max_acceleration;
            if (!limit.size()) continue;
            const Matrix derivative = falling_factorial(problem.degree, order)
                * std::pow(problem.segment_durations[segment], -order)
                * gamma * derivative_map(problem.degree, order);
            const tinytype violation = (derivative.cwiseAbs().colwise() - limit).maxCoeff();
            tinytype& stored = order == 1 ? certificate.velocity_violation : certificate.acceleration_violation;
            stored = std::max(stored, violation);
        }
        if (segment + 1 < problem.num_segments) {
            const Matrix next_gamma = reconstruct_chain_segment_gamma(layout, z, segment + 1);
            const int order = std::max(kinematics.start_velocity.size() || kinematics.goal_velocity.size()
                || kinematics.max_velocity.size() || kinematics.max_acceleration.size() ? 1 : 0,
                problem.continuity_order);
            const Matrix left = gamma * endpoint_map(problem.degree, order,
                problem.segment_durations[segment], true);
            const Matrix right = next_gamma * endpoint_map(problem.degree, order,
                problem.segment_durations[segment + 1], false);
            certificate.junction_residual = std::max(certificate.junction_residual,
                (left - right).cwiseAbs().maxCoeff());
        }
    }
    certificate.feasible = certificate.boundary_residual <= tolerance
        && certificate.junction_residual <= tolerance
        && certificate.velocity_violation <= tolerance
        && certificate.acceleration_violation <= tolerance;
    return certificate;
}

BuiltChainPolynomialSDP build_chain_continuous_sdp(
        const PolynomialPlanningProblem& problem,
        const ChainKinematicConstraints& kinematics) {
    problem.validate();
    problem.require_static_spheres();
    kinematics.validate(problem);
    BuiltChainPolynomialSDP built;
    ChainPolynomialSDPLayout& layout = built.layout;
    layout.dimension = problem.dimension;
    layout.degree = problem.degree;
    layout.num_segments = problem.num_segments;
    layout.obstacle_count = static_cast<int>(problem.spheres.size());
    const int points = problem.degree + 1;
    const int q0_count = symmetric_variable_count(points);
    const int q1_count = symmetric_variable_count(problem.degree);
    const int gram_count = symmetric_variable_count(points);
    int next = 0;
    for (int segment = 0; segment < problem.num_segments; ++segment) {
        layout.gamma_offsets.push_back(next);
        next += problem.dimension * points;
        layout.gram_offsets.push_back(next);
        next += gram_count;
        for (int obstacle = 0; obstacle < layout.obstacle_count; ++obstacle) {
            layout.q0_offsets.push_back(next);
            next += q0_count;
            layout.q1_offsets.push_back(next);
            next += q1_count;
        }
        if (segment + 1 < problem.num_segments) {
            layout.cross_offsets.push_back(next);
            next += points * points;
        }
    }
    layout.num_variables = next;
    TinyContinuousProblem& conic = built.conic;
    conic.num_variables = next;
    conic.objective = Vector::Zero(next);
    conic.objective_constant = 0;
    const Matrix cost = derivative_cost_gram(
        problem.degree, problem.derivative_cost_order);
    for (int segment = 0; segment < problem.num_segments; ++segment) {
        const tinytype scale = std::pow(
            problem.segment_durations[segment],
            tinytype(1 - 2 * problem.derivative_cost_order));
        for (int local = 0; local < gram_count; ++local) {
            conic.objective(layout.gram_offsets[segment] + local) = scale
                * (cost * symmetric_basis_matrix(points, local)).trace();
        }
    }

    // Pairwise PSD cliques overlap on each segment's [I Gamma_i; Gamma_i^T X_i].
    // For a path graph this is the chordal PSD-completion representation.
    for (int junction = 0;
         junction < std::max(1, problem.num_segments - 1); ++junction) {
        const bool pair = problem.num_segments > 1;
        const int dimension = problem.dimension + points * (pair ? 2 : 1);
        TinyAffinePSD block = empty_block(
            pair ? "junction_moment_" + std::to_string(junction)
                 : "segment_moment_0",
            dimension, next);
        block.constant.topLeftCorner(
            problem.dimension, problem.dimension).setIdentity();
        put_gamma(block, layout, junction, problem.dimension);
        put_gram(block, layout, junction, problem.dimension);
        if (pair) {
            put_gamma(block, layout, junction + 1,
                      problem.dimension + points);
            put_gram(block, layout, junction + 1,
                     problem.dimension + points);
            for (int row = 0; row < points; ++row) {
                for (int column = 0; column < points; ++column) {
                    Matrix& coefficient = block.sparse_coefficient(
                        cross_variable(layout, junction, row, column));
                    coefficient(problem.dimension + row,
                                problem.dimension + points + column) = 1;
                    coefficient(problem.dimension + points + column,
                                problem.dimension + row) = 1;
                }
            }
        }
        conic.psd_blocks.push_back(std::move(block));
    }

    std::vector<Vector> rows;
    std::vector<tinytype> rhs;
    for (int segment = 0; segment < problem.num_segments; ++segment) {
        for (int obstacle = 0; obstacle < layout.obstacle_count; ++obstacle) {
            const int pair = layout.obstacle_index(segment, obstacle);
            const SphereObstacle& sphere = problem.spheres[obstacle];
            const tinytype radius = sphere.radius + problem.safety_margin;
            const Vector ones = Vector::Ones(points);
            const Matrix constant =
                (sphere.center.squaredNorm() - radius * radius)
                * (ones * ones.transpose());
            Matrix identity = Matrix::Zero(2 * problem.degree + 1, next);
            for (int control = 0; control < points; ++control) {
                for (int row = 0; row < problem.dimension; ++row) {
                    Matrix contribution = Matrix::Zero(points, points);
                    contribution.row(control).array() -= sphere.center(row);
                    contribution.col(control).array() -= sphere.center(row);
                    identity.col(gamma_variable(
                        layout, segment, row, control)) =
                        bernstein_product_coefficients(
                            contribution, problem.degree);
                }
            }
            for (int local = 0; local < gram_count; ++local) {
                identity.col(layout.gram_offsets[segment] + local) =
                    bernstein_product_coefficients(
                        symmetric_basis_matrix(points, local),
                        problem.degree);
            }
            for (int local = 0; local < q0_count; ++local) {
                identity.col(layout.q0_offsets[pair] + local) =
                    -bernstein_product_coefficients(
                        symmetric_basis_matrix(points, local),
                        problem.degree);
            }
            for (int local = 0; local < q1_count; ++local) {
                identity.col(layout.q1_offsets[pair] + local) =
                    -bernstein_interval_multiplier_coefficients(
                        symmetric_basis_matrix(problem.degree, local),
                        problem.degree);
            }
            const Vector constants = bernstein_product_coefficients(
                constant, problem.degree);
            for (int coefficient = 0; coefficient < identity.rows();
                 ++coefficient) {
                add_row(rows, rhs, identity.row(coefficient).transpose(),
                        -constants(coefficient));
            }
            TinyAffinePSD q0 = empty_block(
                "sos_q0_s" + std::to_string(segment) + "_o"
                + std::to_string(obstacle), points, next);
            for (int local = 0; local < q0_count; ++local) {
                q0.sparse_coefficient(layout.q0_offsets[pair] + local) =
                    symmetric_basis_matrix(points, local);
            }
            conic.psd_blocks.push_back(std::move(q0));
            TinyAffinePSD q1 = empty_block(
                "sos_q1_s" + std::to_string(segment) + "_o"
                + std::to_string(obstacle), problem.degree, next);
            for (int local = 0; local < q1_count; ++local) {
                q1.sparse_coefficient(layout.q1_offsets[pair] + local) =
                    symmetric_basis_matrix(problem.degree, local);
            }
            conic.psd_blocks.push_back(std::move(q1));
        }
    }

    for (int coordinate = 0; coordinate < problem.dimension; ++coordinate) {
        Vector start = Vector::Zero(next);
        start(gamma_variable(layout, 0, coordinate, 0)) = 1;
        add_row(rows, rhs, start, problem.start(coordinate));
        Vector goal = Vector::Zero(next);
        goal(gamma_variable(layout, problem.num_segments - 1,
                            coordinate, problem.degree)) = 1;
        add_row(rows, rhs, goal, problem.goal(coordinate));
    }
    // Fixed endpoint directions are deterministic in the lift as well.
    for (int side = 0; side < 2; ++side) {
        const int segment = side == 0 ? 0 : problem.num_segments - 1;
        const int endpoint = side == 0 ? 0 : problem.degree;
        const Vector& position = side == 0 ? problem.start : problem.goal;
        for (int row = 0; row < points; ++row) {
            Vector equation = Vector::Zero(next);
            for (int local = 0; local < gram_count; ++local) {
                equation(layout.gram_offsets[segment] + local) =
                    symmetric_basis_matrix(points, local)(row, endpoint);
            }
            for (int coordinate = 0; coordinate < problem.dimension;
                 ++coordinate) {
                equation(gamma_variable(
                    layout, segment, coordinate, row)) -=
                    position(coordinate);
            }
            add_row(rows, rhs, equation, 0);
        }
    }

    // A deterministic endpoint velocity also has zero lifted variance in
    // that direction: Gamma*d=v and X*d=Gamma^T*v. This preserves the same
    // strengthened endpoint interpretation as the position constraints.
    for (int side = 0; side < 2; ++side) {
        const Vector& velocity = side == 0
            ? kinematics.start_velocity : kinematics.goal_velocity;
        if (!velocity.size()) continue;
        const int segment = side == 0 ? 0 : problem.num_segments - 1;
        const Vector map = endpoint_map(problem.degree, 1,
            problem.segment_durations[segment], side != 0).col(1);
        for (int coordinate = 0; coordinate < problem.dimension; ++coordinate) {
            Vector equation = Vector::Zero(next);
            for (int control = 0; control < points; ++control)
                equation(gamma_variable(layout, segment, coordinate, control)) = map(control);
            add_row(rows, rhs, equation, velocity(coordinate));
        }
        for (int row = 0; row < points; ++row) {
            Vector equation = Vector::Zero(next);
            for (int local = 0; local < gram_count; ++local)
                equation(layout.gram_offsets[segment] + local) =
                    symmetric_basis_matrix(points, local).row(row).dot(map);
            for (int coordinate = 0; coordinate < problem.dimension; ++coordinate)
                equation(gamma_variable(layout, segment, coordinate, row)) -= velocity(coordinate);
            add_row(rows, rhs, equation, 0);
        }
    }

    for (int order : {1, 2}) {
        const Vector& limit = order == 1
            ? kinematics.max_velocity : kinematics.max_acceleration;
        if (!limit.size()) continue;
        const Matrix map = falling_factorial(problem.degree, order)
            * derivative_map(problem.degree, order);
        for (int segment = 0; segment < problem.num_segments; ++segment) {
            const tinytype scale = std::pow(problem.segment_durations[segment], -order);
            for (int control = 0; control < map.cols(); ++control) {
                for (int coordinate = 0; coordinate < problem.dimension; ++coordinate) {
                    for (int sign : {-1, 1}) {
                        TinyAffinePSD bound = empty_block(
                            "derivative_" + std::to_string(order) + "_s" + std::to_string(segment)
                            + "_c" + std::to_string(control) + "_x" + std::to_string(coordinate)
                            + "_" + std::to_string(sign), 1, next);
                        bound.constant(0, 0) = limit(coordinate);
                        for (int point = 0; point < points; ++point) {
                            const tinytype coefficient = sign * scale * map(point, control);
                            if (coefficient != 0)
                                bound.sparse_coefficient(gamma_variable(layout, segment, coordinate, point))(0, 0)
                                    = coefficient;
                        }
                        conic.psd_blocks.push_back(std::move(bound));
                    }
                }
            }
        }
    }

    for (int junction = 0; junction + 1 < problem.num_segments;
         ++junction) {
        const Matrix left_map = endpoint_map(
            problem.degree, problem.continuity_order,
            problem.segment_durations[junction], true);
        const Matrix right_map = endpoint_map(
            problem.degree, problem.continuity_order,
            problem.segment_durations[junction + 1], false);
        for (int derivative = 0; derivative <= problem.continuity_order;
             ++derivative) {
            for (int coordinate = 0; coordinate < problem.dimension;
                 ++coordinate) {
                Vector equation = Vector::Zero(next);
                for (int control = 0; control < points; ++control) {
                    equation(gamma_variable(
                        layout, junction, coordinate, control)) +=
                        left_map(control, derivative);
                    equation(gamma_variable(
                        layout, junction + 1, coordinate, control)) -=
                        right_map(control, derivative);
                }
                add_row(rows, rhs, equation, 0);
            }
            for (int row = 0; row < points; ++row) {
                Vector left_equation = Vector::Zero(next);
                Vector right_equation = Vector::Zero(next);
                for (int local = 0; local < gram_count; ++local) {
                    const Matrix basis = symmetric_basis_matrix(points, local);
                    left_equation(layout.gram_offsets[junction] + local) +=
                        basis.row(row).dot(left_map.col(derivative));
                    right_equation(layout.gram_offsets[junction + 1] + local) -=
                        basis.row(row).dot(right_map.col(derivative));
                }
                for (int control = 0; control < points; ++control) {
                    left_equation(cross_variable(
                        layout, junction, row, control)) -=
                        right_map(control, derivative);
                    right_equation(cross_variable(
                        layout, junction, control, row)) +=
                        left_map(control, derivative);
                }
                add_row(rows, rhs, left_equation, 0);
                add_row(rows, rhs, right_equation, 0);
            }
        }
    }

    for (auto& block : build_chain_route_constraints(problem, layout)) {
        conic.psd_blocks.push_back(std::move(block));
    }

    Matrix all_rows(rows.size(), next);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        all_rows.row(row) = rows[row].transpose();
    }
    Eigen::ColPivHouseholderQR<Matrix> qr(all_rows.transpose());
    qr.setThreshold(tinytype(1e-11));
    const int rank = qr.rank();
    conic.Aeq.resize(rank, next);
    conic.beq.resize(rank);
    for (int row = 0; row < rank; ++row) {
        const int original = qr.colsPermutation().indices()(row);
        conic.Aeq.row(row) = all_rows.row(original);
        conic.beq(row) = rhs[original];
    }
    conic.validate();
    return built;
}

}  // namespace tinysdp::continuous
