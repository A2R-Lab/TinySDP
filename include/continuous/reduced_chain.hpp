#pragma once

#include <continuous/chain_problem.hpp>

namespace tinysdp::continuous {

// Exact facial reduction of the native chain, intended for short horizons.
// Gamma = C + Y N^T and X = C^T C + C^T Y N^T + N Y^T C + N W N^T.
// Position, junction, and requested endpoint velocity conditions hold in both
// Gamma and X by construction. The remaining moment cone is [I Y; Y^T W].
// Its dimension grows with the horizon; the local chain remains preferable
// for long horizons. This assembler allocates and is not an embedded kernel.
class ReducedChainBuilder {
public:
    ReducedChainBuilder(const PolynomialPlanningProblem& topology,
                        const ChainKinematicConstraints& kinematics = {});

    // Reuses the boundary nullspace and constant SOS/moment maps. State,
    // obstacle geometry, limits, and route restrictions may change. Topology,
    // durations, derivative cost order, and presence of limits must not change.
    BuiltPolynomialSDP build(const PolynomialPlanningProblem& problem,
                             const ChainKinematicConstraints& kinematics = {}) const;

private:
    PolynomialPlanningProblem topology_;
    ChainKinematicConstraints conditions_;
    PolynomialSDPLayout layout_;
    Matrix boundary_right_inverse_;
    Matrix cost_;
    TinyContinuousProblem prototype_;
};

BuiltPolynomialSDP build_reduced_chain_continuous_sdp(
    const PolynomialPlanningProblem& problem,
    const ChainKinematicConstraints& kinematics = {});

std::vector<TinyAffinePSD> build_reduced_chain_route_constraints(
    const PolynomialPlanningProblem& problem, const PolynomialSDPLayout& layout);

// Expand a reduced solution into the reference chain's coordinates, including
// all local/cross moments and SOS witnesses, for independent validation.
Vector expand_reduced_chain_solution(const PolynomialSDPLayout& reduced,
                                     const Vector& z,
                                     const ChainPolynomialSDPLayout& chain);

}  // namespace tinysdp::continuous
