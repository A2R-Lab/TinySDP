#pragma once

#include <vector>

#include <continuous/affine_sdp.hpp>

namespace tinysdp::continuous {

// A sphere, optionally moving with constant velocity from `center` at plan
// time 0. Its center is then linear in time, so the distance polynomial keeps
// the trajectory's degree and continuous-time certificates stay exact.
// Only the reduced (facial) formulation and the physical certifier accept
// moving spheres; the legacy chain and dense builders require static ones.
struct SphereObstacle {
    Vector center;
    tinytype radius = 0;
    Vector velocity;  // empty = static

    bool moving() const { return velocity.size() != 0 && velocity.squaredNorm() > 0; }
    Vector center_at(tinytype time) const { return moving() ? Vector(center + time * velocity) : center; }
};

struct RouteRestriction {
    int segment = 0;
    tinytype s = 0;
    Vector direction;
    int obstacle = 0;
    tinytype margin = 0;
};

// Point-robot polynomial trajectory planning data. V0.1 supports static
// spheres; polynomial moving obstacles and derivative bounds can be added as
// additional affine/SOS blocks without changing the backend API.
struct PolynomialPlanningProblem {
    int dimension = 3;
    int degree = 3;
    int num_segments = 1;
    int continuity_order = 0;
    int derivative_cost_order = 1;
    Vector start;
    Vector goal;
    std::vector<tinytype> segment_durations;
    std::vector<SphereObstacle> spheres;
    std::vector<RouteRestriction> route_restrictions;
    tinytype safety_margin = 0;

    void add_sphere(const Vector& center, tinytype radius);
    void add_moving_sphere(const Vector& center, const Vector& velocity, tinytype radius);
    // Throws if any sphere moves (for formulations without moving support).
    void require_static_spheres() const;
    // Bernstein control points (dimension x degree+1) of a sphere's center
    // over one segment; constant columns for a static sphere.
    Matrix sphere_center_controls(int obstacle, int segment) const;
    tinytype segment_start_time(int segment) const;
    void add_route_restriction(int segment, tinytype s,
                               const Vector& direction, int obstacle,
                               tinytype margin);
    void validate() const;
};

// The layout is retained alongside the generic SDP so solver vectors can be
// decoded without making the conic backend aware of Bernstein trajectories.
struct PolynomialSDPLayout {
    int dimension = 0;
    int degree = 0;
    int num_segments = 0;
    int control_points = 0;
    int latent_points = 0;
    int y_variables = 0;
    int w_variables = 0;
    int common_variables = 0;
    int q0_variables = 0;
    int q1_variables = 0;
    int obstacle_pair_variables = 0;
    int coefficient_equalities = 0;
    Matrix constant_control_points;
    Matrix nullspace_basis;

    int pair_index(int segment, int obstacle, int obstacle_count) const;
    int q0_offset(int segment, int obstacle, int obstacle_count) const;
    int q1_offset(int segment, int obstacle, int obstacle_count) const;
};

struct BuiltPolynomialSDP {
    TinyContinuousProblem conic;
    PolynomialSDPLayout layout;
};

// Assemble a native multi-segment formulation. Adjacent polynomial pieces
// share their endpoint control point, and C^eta junction equalities are
// eliminated from both Gamma and X through a common facial parameterization.
BuiltPolynomialSDP build_continuous_sdp(
    const PolynomialPlanningProblem& planning_problem);

Matrix reconstruct_gamma(const PolynomialSDPLayout& layout, const Vector& z);
Matrix reconstruct_lifted_gram(const PolynomialSDPLayout& layout,
                               const Vector& z);

}  // namespace tinysdp::continuous
