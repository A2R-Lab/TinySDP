#include <continuous/reduced_chain.hpp>
#include <continuous/sos.hpp>

#include <Eigen/QR>
#include <cmath>
#include <stdexcept>

namespace tinysdp::continuous {
namespace {
TinyAffinePSD block(const std::string& name, int dimension) {
    TinyAffinePSD result;
    result.name = name;
    result.dimension = dimension;
    result.constant = Matrix::Zero(dimension, dimension);
    return result;
}
void retain_constant_map(TinyAffinePSD& cone) {
    // The generic representation requires an explicit coefficient even when
    // all trajectory directions in this constraint have been eliminated.
    if (cone.sparse_coefficients.empty()) cone.sparse_coefficient(0).setZero();
}
void pack(Vector& z, int offset, const Matrix& matrix) {
    int index = offset;
    for (int column = 0; column < matrix.cols(); ++column)
        for (int row = column; row < matrix.rows(); ++row)
            z(index++) = matrix(row, column);
}
void append_bounds(TinyContinuousProblem& conic, const PolynomialSDPLayout& layout,
                   const PolynomialPlanningProblem& problem,
                   const ChainKinematicConstraints& kinematics) {
    for (int order : {1, 2}) {
        const Vector& limit = order == 1 ? kinematics.max_velocity : kinematics.max_acceleration;
        if (!limit.size()) continue;
        const Matrix derivative = falling_factorial(problem.degree, order)
                                * derivative_map(problem.degree, order);
        for (int segment = 0; segment < problem.num_segments; ++segment) {
            const int first = segment * problem.degree;
            const Matrix map = derivative * std::pow(problem.segment_durations[segment], -order);
            const Matrix fixed = layout.constant_control_points.middleCols(first, problem.degree+1) * map;
            const Matrix free = layout.nullspace_basis.middleRows(first, problem.degree+1).transpose() * map;
            for (int control = 0; control < map.cols(); ++control) {
                for (int coordinate = 0; coordinate < problem.dimension; ++coordinate) {
                    for (int sign : {-1, 1}) {
                        auto cone = block("derivative_" + std::to_string(order) + "_s"
                            + std::to_string(segment) + "_c" + std::to_string(control)
                            + "_x" + std::to_string(coordinate) + "_" + std::to_string(sign), 1);
                        cone.constant(0, 0) = limit(coordinate) + sign * fixed(coordinate, control);
                        for (int latent = 0; latent < layout.latent_points; ++latent) {
                            const tinytype value = sign * free(latent, control);
                            if (value != 0)
                                cone.sparse_coefficient(latent * problem.dimension + coordinate)(0, 0) = value;
                        }
                        retain_constant_map(cone);
                        conic.psd_blocks.push_back(std::move(cone));
                    }
                }
            }
        }
    }
    if (kinematics.max_thrust_acceleration > 0) {
        // Thrust cone per acceleration control point: [T r^T; r T I] >= 0 with r = a - gravity.
        const int d = problem.dimension;
        const tinytype T = kinematics.max_thrust_acceleration;
        const Matrix derivative = falling_factorial(problem.degree, 2) * derivative_map(problem.degree, 2);
        for (int segment = 0; segment < problem.num_segments; ++segment) {
            const int first = segment * problem.degree;
            const Matrix map = derivative * std::pow(problem.segment_durations[segment], -2);
            const Matrix fixed = layout.constant_control_points.middleCols(first, problem.degree + 1) * map;
            const Matrix free = layout.nullspace_basis.middleRows(first, problem.degree + 1).transpose() * map;
            for (int control = 0; control < map.cols(); ++control) {
                auto cone = block("thrust_s" + std::to_string(segment) + "_c" + std::to_string(control), d + 1);
                for (int i = 0; i <= d; ++i) cone.constant(i, i) = T;
                for (int k = 0; k < d; ++k) {
                    const tinytype r0 = fixed(k, control) - kinematics.gravity(k);
                    cone.constant(0, k + 1) = cone.constant(k + 1, 0) = r0;
                    for (int latent = 0; latent < layout.latent_points; ++latent) {
                        const tinytype value = free(latent, control);
                        if (value == 0) continue;
                        Matrix& coefficient = cone.sparse_coefficient(latent * d + k);
                        coefficient(0, k + 1) = coefficient(k + 1, 0) = value;
                    }
                }
                retain_constant_map(cone);
                conic.psd_blocks.push_back(std::move(cone));
            }
        }
    }
}
}

ReducedChainBuilder::ReducedChainBuilder(const PolynomialPlanningProblem& topology,
                                        const ChainKinematicConstraints& kinematics)
    : topology_(topology), conditions_(kinematics) {
    topology.validate();
    kinematics.validate(topology);
    auto& l = layout_;
    l.dimension = topology.dimension;
    l.degree = topology.degree;
    l.num_segments = topology.num_segments;
    l.control_points = l.degree * l.num_segments + 1;
    const int rows = 2 + topology.continuity_order * (l.num_segments - 1)
        + (kinematics.start_velocity.size() != 0) + (kinematics.goal_velocity.size() != 0);
    Matrix boundary = Matrix::Zero(rows, l.control_points);
    boundary(0, 0) = 1;
    boundary(1, l.control_points - 1) = 1;
    int row = 2;
    if (kinematics.start_velocity.size()) {
        boundary(row, 0) = -l.degree / topology.segment_durations.front();
        boundary(row++, 1) = l.degree / topology.segment_durations.front();
    }
    if (kinematics.goal_velocity.size()) {
        boundary(row, l.control_points - 2) = -l.degree / topology.segment_durations.back();
        boundary(row++, l.control_points - 1) = l.degree / topology.segment_durations.back();
    }
    for (int junction = 1; junction < l.num_segments; ++junction) {
        for (int order = 1; order <= topology.continuity_order; ++order) {
            const tinytype left = falling_factorial(l.degree, order)
                * std::pow(topology.segment_durations[junction-1], -order);
            const tinytype right = falling_factorial(l.degree, order)
                * std::pow(topology.segment_durations[junction], -order);
            for (int term = 0; term <= order; ++term) {
                const tinytype factor = ((order-term)%2 ? -1 : 1) * binomial(order, term);
                boundary(row, junction*l.degree-order+term) += left * factor;
                boundary(row, junction*l.degree+term) -= right * factor;
            }
            ++row;
        }
    }
    if (rows > l.control_points || Eigen::FullPivLU<Matrix>(boundary).rank() != rows)
        throw std::invalid_argument("reduced chain boundary constraints are rank deficient");
    l.latent_points = l.control_points - rows;
    Eigen::HouseholderQR<Matrix> qr(boundary.transpose());
    const Matrix q = qr.householderQ() * Matrix::Identity(l.control_points, l.control_points);
    const Matrix r = qr.matrixQR().topLeftCorner(rows, rows).triangularView<Eigen::Upper>();
    boundary_right_inverse_ = q.leftCols(rows)
        * r.transpose().triangularView<Eigen::Lower>().solve(Matrix::Identity(rows, rows));
    l.nullspace_basis = q.rightCols(l.latent_points);
    l.constant_control_points = Matrix::Zero(l.dimension, l.control_points);
    if ((boundary*l.nullspace_basis).norm() > 1e-9
        || (boundary*boundary_right_inverse_-Matrix::Identity(rows,rows)).norm() > 1e-9)
        throw std::runtime_error("invalid reduced chain boundary parameterization");
    l.y_variables = l.dimension * l.latent_points;
    l.w_variables = symmetric_variable_count(l.latent_points);
    l.common_variables = l.y_variables + l.w_variables;
    l.q0_variables = symmetric_variable_count(l.degree+1);
    l.q1_variables = symmetric_variable_count(l.degree);
    l.obstacle_pair_variables = l.q0_variables + l.q1_variables;
    l.coefficient_equalities = 2*l.degree+1;
    const int obstacles = static_cast<int>(topology.spheres.size());
    auto& conic = prototype_;
    conic.num_variables = l.common_variables + l.num_segments*obstacles*l.obstacle_pair_variables;
    conic.objective = Vector::Zero(conic.num_variables);
    conic.Aeq = Matrix::Zero(l.num_segments*obstacles*l.coefficient_equalities, conic.num_variables);
    conic.beq = Vector::Zero(conic.Aeq.rows());
    cost_ = Matrix::Zero(l.control_points, l.control_points);
    const Matrix local_cost = derivative_cost_gram(l.degree, topology.derivative_cost_order);
    for (int segment = 0; segment < l.num_segments; ++segment)
        cost_.block(segment*l.degree, segment*l.degree, l.degree+1, l.degree+1) +=
            std::pow(topology.segment_durations[segment], 1-2*topology.derivative_cost_order) * local_cost;
    const Matrix reduced_cost = l.nullspace_basis.transpose()*cost_*l.nullspace_basis;
    if (l.latent_points) {
        // Center free coordinates at the unconstrained minimum-energy spline.
        // This is an affine coordinate change on the same PSD face. It avoids
        // large canceling constant/linear objective terms as boundary data
        // changes. COD also covers semidefinite higher-derivative costs.
        const Matrix correction = reduced_cost.completeOrthogonalDecomposition().solve(
            l.nullspace_basis.transpose()*cost_*boundary_right_inverse_);
        boundary_right_inverse_ -= l.nullspace_basis*correction;
        if ((boundary*boundary_right_inverse_-Matrix::Identity(rows,rows)).norm() > 1e-8)
            throw std::runtime_error("invalid minimum-energy boundary parameterization");
    }
    for (int local = 0; local < l.w_variables; ++local)
        conic.objective(l.y_variables+local) =
            (reduced_cost * symmetric_basis_matrix(l.latent_points, local)).trace();
    if (l.latent_points) {
        auto moment = block("reduced_trajectory_moment", l.dimension+l.latent_points);
        moment.constant.topLeftCorner(l.dimension,l.dimension).setIdentity();
        for (int latent = 0; latent < l.latent_points; ++latent)
            for (int coordinate = 0; coordinate < l.dimension; ++coordinate) {
                auto& map = moment.sparse_coefficient(latent*l.dimension+coordinate);
                map(coordinate,l.dimension+latent) = 1;
                map(l.dimension+latent,coordinate) = 1;
            }
        for (int local = 0; local < l.w_variables; ++local)
            moment.sparse_coefficient(l.y_variables+local).bottomRightCorner(l.latent_points,l.latent_points)
                = symmetric_basis_matrix(l.latent_points,local);
        conic.psd_blocks.push_back(std::move(moment));
    }
    for (int segment = 0; segment < l.num_segments; ++segment) {
        const Matrix n = l.nullspace_basis.middleRows(segment*l.degree,l.degree+1);
        for (int obstacle = 0; obstacle < obstacles; ++obstacle) {
            const int first = l.pair_index(segment,obstacle,obstacles)*l.coefficient_equalities;
            for (int local = 0; local < l.w_variables; ++local)
                conic.Aeq.block(first,l.y_variables+local,l.coefficient_equalities,1) =
                    bernstein_product_coefficients(n*symmetric_basis_matrix(l.latent_points,local)*n.transpose(),l.degree);
            auto q0 = block("sos_q0_s"+std::to_string(segment)+"_o"+std::to_string(obstacle),l.degree+1);
            for (int local = 0; local < l.q0_variables; ++local) {
                const Matrix map = symmetric_basis_matrix(l.degree+1,local);
                const int variable = l.q0_offset(segment,obstacle,obstacles)+local;
                q0.sparse_coefficient(variable) = map;
                conic.Aeq.block(first,variable,l.coefficient_equalities,1) = -bernstein_product_coefficients(map,l.degree);
            }
            conic.psd_blocks.push_back(std::move(q0));
            auto q1 = block("sos_q1_s"+std::to_string(segment)+"_o"+std::to_string(obstacle),l.degree);
            for (int local = 0; local < l.q1_variables; ++local) {
                const Matrix map = symmetric_basis_matrix(l.degree,local);
                const int variable = l.q1_offset(segment,obstacle,obstacles)+local;
                q1.sparse_coefficient(variable) = map;
                conic.Aeq.block(first,variable,l.coefficient_equalities,1) = -bernstein_interval_multiplier_coefficients(map,l.degree);
            }
            conic.psd_blocks.push_back(std::move(q1));
        }
    }
}

BuiltPolynomialSDP ReducedChainBuilder::build(const PolynomialPlanningProblem& problem,
                                             const ChainKinematicConstraints& kinematics) const {
    problem.validate();
    kinematics.validate(problem);
    if (problem.dimension != topology_.dimension || problem.degree != topology_.degree
        || problem.num_segments != topology_.num_segments || problem.continuity_order != topology_.continuity_order
        || problem.derivative_cost_order != topology_.derivative_cost_order
        || problem.segment_durations != topology_.segment_durations || problem.spheres.size() != topology_.spheres.size()
        || kinematics.start_velocity.size() != conditions_.start_velocity.size()
        || kinematics.goal_velocity.size() != conditions_.goal_velocity.size()
        || kinematics.max_velocity.size() != conditions_.max_velocity.size()
        || kinematics.max_acceleration.size() != conditions_.max_acceleration.size()
        || (kinematics.max_thrust_acceleration > 0) != (conditions_.max_thrust_acceleration > 0))
        throw std::invalid_argument("reduced chain topology changed");
    BuiltPolynomialSDP built{prototype_,layout_};
    auto& l = built.layout;
    auto& conic = built.conic;
    Matrix values = Matrix::Zero(l.dimension,boundary_right_inverse_.cols());
    values.col(0) = problem.start;
    values.col(1) = problem.goal;
    int column = 2;
    if (kinematics.start_velocity.size()) values.col(column++) = kinematics.start_velocity;
    if (kinematics.goal_velocity.size()) values.col(column++) = kinematics.goal_velocity;
    l.constant_control_points = values * boundary_right_inverse_.transpose();
    const auto& c = l.constant_control_points;
    conic.objective_constant = (c*cost_*c.transpose()).trace();
    const Matrix linear_cost = 2*c*cost_*l.nullspace_basis;
    for (int latent = 0; latent < l.latent_points; ++latent)
        for (int coordinate = 0; coordinate < l.dimension; ++coordinate)
            conic.objective(latent*l.dimension+coordinate) = linear_cost(coordinate,latent);
    const int obstacles = static_cast<int>(problem.spheres.size());
    for (int segment = 0; segment < l.num_segments; ++segment) {
        const Matrix n = l.nullspace_basis.middleRows(segment*l.degree,l.degree+1);
        for (int obstacle = 0; obstacle < obstacles; ++obstacle) {
            const auto& sphere = problem.spheres[obstacle];
            const tinytype radius = sphere.radius+problem.safety_margin;
            const Matrix h = c.middleCols(segment*l.degree,l.degree+1)
                - problem.sphere_center_controls(obstacle, segment);
            const int first = l.pair_index(segment,obstacle,obstacles)*l.coefficient_equalities;
            conic.beq.segment(first,l.coefficient_equalities) = -bernstein_product_coefficients(
                h.transpose()*h-Matrix::Constant(l.degree+1,l.degree+1,radius*radius),l.degree);
            for (int latent = 0; latent < l.latent_points; ++latent)
                for (int coordinate = 0; coordinate < l.dimension; ++coordinate) {
                    const Matrix cross = h.row(coordinate).transpose()*n.col(latent).transpose();
                    conic.Aeq.block(first,latent*l.dimension+coordinate,l.coefficient_equalities,1) =
                        bernstein_product_coefficients(cross+cross.transpose(),l.degree);
                }
        }
    }
    append_bounds(conic,l,problem,kinematics);
    for (auto& route : build_reduced_chain_route_constraints(problem,l))
        conic.psd_blocks.push_back(std::move(route));
    conic.validate();
    return built;
}

BuiltPolynomialSDP build_reduced_chain_continuous_sdp(const PolynomialPlanningProblem& p,
                                                      const ChainKinematicConstraints& k) {
    return ReducedChainBuilder(p,k).build(p,k);
}

std::vector<TinyAffinePSD> build_reduced_chain_route_constraints(
        const PolynomialPlanningProblem& problem, const PolynomialSDPLayout& l) {
    problem.validate();
    if (problem.dimension != l.dimension || problem.degree != l.degree || problem.num_segments != l.num_segments)
        throw std::invalid_argument("route problem does not match reduced layout");
    std::vector<TinyAffinePSD> result;
    for (std::size_t i = 0; i < problem.route_restrictions.size(); ++i) {
        const auto& route = problem.route_restrictions[i];
        const auto& sphere = problem.spheres[route.obstacle];
        const Vector basis = bernstein_basis(l.degree,route.s);
        const Vector fixed = l.constant_control_points.middleCols(route.segment*l.degree,l.degree+1)*basis;
        const Vector free = l.nullspace_basis.middleRows(route.segment*l.degree,l.degree+1).transpose()*basis;
        auto cone = block("route_"+std::to_string(i),1);
        const Vector center = problem.sphere_center_controls(route.obstacle, route.segment)*basis;
        cone.constant(0,0) = route.direction.dot(fixed-center)-sphere.radius-route.margin;
        for (int latent = 0; latent < l.latent_points; ++latent)
            for (int coordinate = 0; coordinate < l.dimension; ++coordinate) {
                const tinytype value = route.direction(coordinate)*free(latent);
                if (value != 0) cone.sparse_coefficient(latent*l.dimension+coordinate)(0,0) = value;
            }
        retain_constant_map(cone);
        result.push_back(std::move(cone));
    }
    return result;
}

Vector expand_reduced_chain_solution(const PolynomialSDPLayout& l, const Vector& z,
                                     const ChainPolynomialSDPLayout& chain) {
    if (l.dimension != chain.dimension || l.degree != chain.degree || l.num_segments != chain.num_segments
        || z.size() != l.common_variables+l.num_segments*chain.obstacle_count*l.obstacle_pair_variables
        || !z.allFinite()) throw std::invalid_argument("incompatible reduced and chain layouts");
    const Matrix gamma = reconstruct_gamma(l,z);
    const Matrix gram = reconstruct_lifted_gram(l,z);
    Vector expanded = Vector::Zero(chain.num_variables);
    const int points = l.degree+1;
    for (int segment = 0; segment < l.num_segments; ++segment) {
        for (int point = 0; point < points; ++point)
            for (int coordinate = 0; coordinate < l.dimension; ++coordinate)
                expanded(chain.gamma_offsets[segment]+point*l.dimension+coordinate) = gamma(coordinate,segment*l.degree+point);
        pack(expanded,chain.gram_offsets[segment],gram.block(segment*l.degree,segment*l.degree,points,points));
        if (segment+1 < l.num_segments)
            for (int row = 0; row < points; ++row)
                for (int column = 0; column < points; ++column)
                    expanded(chain.cross_offsets[segment]+row*points+column) =
                        gram(segment*l.degree+row,(segment+1)*l.degree+column);
        for (int obstacle = 0; obstacle < chain.obstacle_count; ++obstacle) {
            const int pair = chain.obstacle_index(segment,obstacle);
            expanded.segment(chain.q0_offsets[pair],l.q0_variables) = z.segment(l.q0_offset(segment,obstacle,chain.obstacle_count),l.q0_variables);
            expanded.segment(chain.q1_offsets[pair],l.q1_variables) = z.segment(l.q1_offset(segment,obstacle,chain.obstacle_count),l.q1_variables);
        }
    }
    return expanded;
}

}  // namespace tinysdp::continuous
