#pragma once

#include <continuous/polynomial_problem.hpp>

namespace tinysdp::continuous {

// Local-moment, chain-sparse alternative to the compatibility formulation.
// Each segment owns Gamma_i and X_i; each junction owns Z_i. Adjacent pair
// PSD blocks and lifted junction equalities provide the chordal completion.
struct ChainPolynomialSDPLayout {
    int dimension = 0;
    int degree = 0;
    int num_segments = 0;
    int obstacle_count = 0;
    int num_variables = 0;
    std::vector<int> gamma_offsets;
    std::vector<int> gram_offsets;
    std::vector<int> cross_offsets;
    std::vector<int> q0_offsets;
    std::vector<int> q1_offsets;

    int obstacle_index(int segment, int obstacle) const {
        return segment * obstacle_count + obstacle;
    }
};

// Optional double-integrator conditions for native receding-horizon planning.
// Empty vectors omit a condition. Bounds are per-coordinate absolute limits.
// Bounding every Bernstein derivative control point is sufficient for the
// whole segment, and can be conservative relative to exact derivative extrema.
struct ChainKinematicConstraints {
    Vector start_velocity;
    Vector goal_velocity;
    Vector max_velocity;
    Vector max_acceleration;
    // Optional thrust cone ||a - gravity|| <= max_thrust_acceleration on every
    // acceleration control point (second-order cone; 0 = off). Sufficient for
    // the whole segment by the convex hull property.
    tinytype max_thrust_acceleration = 0;
    Vector gravity;  // e.g. (0, 0, -9.81); required when the thrust cone is on

    void validate(const PolynomialPlanningProblem& problem) const;
};

struct ChainKinematicCertificate {
    tinytype boundary_residual = 0;
    tinytype junction_residual = 0;
    tinytype velocity_violation = 0;
    tinytype acceleration_violation = 0;
    bool feasible = false;
};

struct BuiltChainPolynomialSDP {
    TinyContinuousProblem conic;
    ChainPolynomialSDPLayout layout;
};

BuiltChainPolynomialSDP build_chain_continuous_sdp(
    const PolynomialPlanningProblem& problem,
    const ChainKinematicConstraints& kinematics = {});

// Assemble only the route rows using an existing chain variable layout.
// Feed these to TinyContinuousSolver::set_scalar_constraints for branch reuse.
std::vector<TinyAffinePSD> build_chain_route_constraints(
    const PolynomialPlanningProblem& problem,
    const ChainPolynomialSDPLayout& layout);

// Checks physical position/velocity boundaries, C1 junctions when kinematics
// are present, and the same sufficient continuous derivative bounds used by
// the conic model. Does not infer collision safety from lifted feasibility.
ChainKinematicCertificate certify_chain_kinematics(
    const PolynomialPlanningProblem& problem,
    const ChainPolynomialSDPLayout& layout, const Vector& z,
    const ChainKinematicConstraints& kinematics,
    tinytype tolerance = tinytype(1e-7));

Matrix reconstruct_chain_segment_gamma(
    const ChainPolynomialSDPLayout& layout, const Vector& z, int segment);
Matrix reconstruct_chain_segment_gram(
    const ChainPolynomialSDPLayout& layout, const Vector& z, int segment);
Matrix reconstruct_chain_cross_gram(
    const ChainPolynomialSDPLayout& layout, const Vector& z, int junction);
Matrix reconstruct_chain_gamma(
    const ChainPolynomialSDPLayout& layout, const Vector& z);

// The maximum residual of physical and lifted junction equalities. The full
// pairwise PSD block is checked by the generic conic validator.
tinytype chain_junction_residual(
    const PolynomialPlanningProblem& problem,
    const ChainPolynomialSDPLayout& layout, const Vector& z);

}  // namespace tinysdp::continuous
