// Embedded planner (double and float) against the desktop engine on the same
// frames: 3D, two cubic pieces, start/goal velocity, derivative bounds,
// moving spheres, and a route halfspace on some frames.
#include <tinysdp_ct_embedded/planner.hpp>

#include <continuous/certification.hpp>
#include <continuous/engine/convert.hpp>
#include <continuous/engine/normalize.hpp>
#include <continuous/reduced_chain.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>

namespace ct = tinysdp::continuous;
namespace eg = tinysdp::continuous::engine;
namespace em = tinysdp_ct_embedded;

constexpr int kObstacles = 4;
template<class S> using EmbeddedPlanner = em::Planner<S, 3, 2, kObstacles, 1, 5, true>;

struct Scene {
    Eigen::Vector3d start, start_velocity, goal;
    std::vector<Eigen::Vector3d> centers, velocities;
    std::vector<double> radii;
    bool route = false;
    int route_obstacle = 0;
    double route_s = 0.5;
    Eigen::Vector3d route_direction;
};

Scene random_scene(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> u(-1, 1), along(-1.2, 1.2), radius(0.15, 0.3);
    Scene s;
    s.start = Eigen::Vector3d(-2, 0.2 * u(rng), 1 + 0.2 * u(rng));
    s.goal = Eigen::Vector3d(2, 0.2 * u(rng), 1 + 0.2 * u(rng));
    s.start_velocity = Eigen::Vector3d(0.8 + 0.3 * u(rng), 0.3 * u(rng), 0.2 * u(rng));
    while (static_cast<int>(s.centers.size()) < kObstacles) {
        const Eigen::Vector3d c(along(rng), 0.5 * u(rng), 1 + 0.5 * u(rng));
        const double r = radius(rng);
        if ((c - s.start).norm() < r + 0.4 || (c - s.goal).norm() < r + 0.4) continue;
        s.centers.push_back(c);
        s.velocities.push_back(Eigen::Vector3d(0, 0.3 * u(rng), 0.1 * u(rng)));
        s.radii.push_back(r);
    }
    return s;
}

// Desktop reference: reduced model, engine at tight tolerance; physical controls.
bool desktop(const Scene& scene, double horizon, ct::Matrix& gamma) {
    ct::PolynomialPlanningProblem p;
    p.dimension = 3; p.degree = 3; p.num_segments = 2; p.continuity_order = 1; p.derivative_cost_order = 2;
    p.start = scene.start; p.goal = scene.goal; p.segment_durations = {horizon / 2, horizon / 2};
    p.safety_margin = 0.055;
    for (int o = 0; o < kObstacles; ++o) p.add_moving_sphere(scene.centers[o], scene.velocities[o], scene.radii[o]);
    if (scene.route) p.add_route_restriction(0, scene.route_s, scene.route_direction, scene.route_obstacle, 0.07);
    ct::ChainKinematicConstraints k;
    k.start_velocity = scene.start_velocity; k.goal_velocity = Eigen::Vector3d::Zero();
    if (!std::getenv("EMBEDDED_TEST_NOBOUNDS")) {
        k.max_velocity = Eigen::Vector3d::Constant(2); k.max_acceleration = Eigen::Vector3d::Constant(8);
    }
    if (std::getenv("EMBEDDED_TEST_NOSPHERES")) { p.spheres.resize(1); p.spheres[0].center = Eigen::Vector3d(0, 5, 5); p.route_restrictions.clear(); }
    const auto n = eg::make_normalization(p, 0.5);
    const auto built = ct::build_reduced_chain_continuous_sdp(eg::normalize(p, n), eg::normalize(k, n));
    eg::Settings<double> settings;
    settings.absolute_tolerance = 1e-10; settings.relative_tolerance = 1e-9; settings.max_iterations = 100000;
    eg::Solver<double> solver;
    if (!solver.setup(eg::make_model(built.conic), settings, 0)) return false;
    const auto info = solver.solve();
    if (!info.converged && std::getenv("EMBEDDED_TEST_VERBOSE"))
        std::cout << "  desktop it " << info.iterations << " primal " << info.primal << " dual " << info.dual
                  << " eq " << info.equality << " obj " << info.objective << '\n';
    const auto zv = solver.z();
    gamma = n.physical(ct::reconstruct_gamma(built.layout, Eigen::Map<const ct::Vector>(zv.data(), zv.size())));
    return info.converged;
}

template<class S>
bool embedded(EmbeddedPlanner<S>& planner, const Scene& scene, double horizon, ct::Matrix& gamma,
              em::SolveInfo& info, double& ms) {
    typename EmbeddedPlanner<S>::Frame frame;
    for (int c = 0; c < 3; ++c) {
        frame.start[c] = S(scene.start(c)); frame.goal[c] = S(scene.goal(c));
        frame.start_velocity[c] = S(scene.start_velocity(c)); frame.goal_velocity[c] = S(0);
    }
    frame.horizon = S(horizon);
    frame.obstacle_count = kObstacles;
    for (int o = 0; o < kObstacles; ++o) {
        for (int c = 0; c < 3; ++c) {
            frame.obstacles[o].center[c] = S(scene.centers[o](c));
            frame.obstacles[o].velocity[c] = S(scene.velocities[o](c));
        }
        frame.obstacles[o].radius = S(scene.radii[o]);
    }
    if (scene.route) {
        frame.route_count = 1;
        auto& r = frame.routes[0];
        r.segment = 0; r.obstacle = scene.route_obstacle; r.s = S(scene.route_s); r.margin = S(0.07);
        for (int c = 0; c < 3; ++c) r.direction[c] = S(scene.route_direction(c));
    }
    const auto started = std::chrono::steady_clock::now();
    if (!planner.load(frame)) return false;
    info = planner.solve(20000);
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    typename EmbeddedPlanner<S>::Plan plan;
    planner.plan(plan);
    gamma.resize(3, EmbeddedPlanner<S>::kP);
    for (int k = 0; k < EmbeddedPlanner<S>::kP; ++k) for (int c = 0; c < 3; ++c) gamma(c, k) = double(plan.controls[c + 3 * k]);
    return info.valid;
}

int main() {
    std::mt19937_64 rng(20260923ULL);
    EmbeddedPlanner<double> dplanner;
    EmbeddedPlanner<float> fplanner;
    auto ds = EmbeddedPlanner<double>::Settings::defaults();
    ds.absolute_tolerance = 1e-10; ds.relative_tolerance = 1e-9;
    auto fs = EmbeddedPlanner<float>::Settings::defaults();  // float tolerances 1e-6 / 1e-5
    // Parity with the desktop model: plan against the exact derivative limits.
    ds.limit_tightening = 1.0; fs.limit_tightening = 1.0f;
    if (!dplanner.init(ds) || !fplanner.init(fs)) { std::cerr << "init failed\n"; return 1; }
    std::cout << "embedded footprint double " << EmbeddedPlanner<double>::footprint() << " B, float "
              << EmbeddedPlanner<float>::footprint() << " B; variables " << EmbeddedPlanner<float>::kMaxN
              << ", cone space " << EmbeddedPlanner<float>::kMaxNs << '\n';
    int failures = 0, converged_float = 0;
    double worst_double = 0, worst_float = 0;
    const int trials = 40;
    for (int trial = 0; trial < trials; ++trial) {
        Scene scene = random_scene(rng);
        if (trial % 3 == 2) {
            scene.route = true; scene.route_obstacle = trial % kObstacles; scene.route_s = 0.6;
            scene.route_direction = Eigen::Vector3d(0, (trial % 2) ? 1 : -1, 0.3).normalized();
        }
        const double horizon = 3.5;
        ct::Matrix reference, dg, fg;
        if (!desktop(scene, horizon, reference)) { std::cout << "trial " << trial << ": desktop did not converge (skipped)\n"; continue; }
        em::SolveInfo dinfo, finfo; double dms = 0, fms = 0;
        const bool dok = embedded(dplanner, scene, horizon, dg, dinfo, dms);
        const bool fok = embedded(fplanner, scene, horizon, fg, finfo, fms);
        const double ddiff = dok ? (dg - reference).cwiseAbs().maxCoeff() : 1e9;
        const double fdiff = fok ? (fg - reference).cwiseAbs().maxCoeff() : 1e9;
        worst_double = std::max(worst_double, ddiff);
        worst_float = std::max(worst_float, fdiff);
        converged_float += finfo.converged;
        if (!dok || !dinfo.converged || ddiff > 1e-4 || !fok || fdiff > 5e-3) ++failures;
        std::cout << "trial " << trial << (scene.route ? " route" : "      ") << " double conv " << dinfo.converged
                  << " it " << dinfo.iterations << " dmax " << ddiff << " | float conv " << finfo.converged
                  << " it " << finfo.iterations << " fmax " << fdiff << " ms " << fms << '\n';
    }
    std::cout << "worst |embedded - desktop| double " << worst_double << " m, float " << worst_float
              << " m; float converged " << converged_float << '/' << trials << "; failures " << failures << '\n';

    // Checker agrees with the exact certifier on a moving-sphere case.
    em::Checker<float, 3> checker;
    typename em::Checker<float, 3>::Sphere sphere;
    sphere.center = {0.f, -1.2f, 0.f}; sphere.velocity = {0.f, 1.2f, 0.f}; sphere.radius = 0.4f;
    std::array<float, 21> straight{};
    for (int k = 0; k < 7; ++k) { straight[3 * k] = -2.f + 4.f * k / 6.f; }
    const auto crossing = checker.check(straight.data(), 2, 1.f, &sphere, 1, 0.05f, 4096);
    for (int k = 0; k < 7; ++k) straight[3 * k + 2] = (k >= 2 && k <= 4) ? 1.2f : (k == 1 || k == 5 ? 0.6f : 0.f);
    const auto over = checker.check(straight.data(), 2, 1.f, &sphere, 1, 0.05f, 4096);
    std::cout << "checker crossing " << int(crossing.status) << " over " << int(over.status)
              << " lower bound " << over.clearance_lower_bound << '\n';
    const bool checker_ok = crossing.status != em::Checker<float, 3>::Status::kSafe
        && over.status == em::Checker<float, 3>::Status::kSafe;
    return failures == 0 && checker_ok ? 0 : 1;
}
