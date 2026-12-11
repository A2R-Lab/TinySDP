// Moving spheres: the reduced SDP, engine solve, and continuous-time
// certificate against dense sampling of ||q(t) - c(t)|| - r.
#include <continuous/engine/convert.hpp>
#include <continuous/engine/normalize.hpp>
#include <continuous/certification.hpp>
#include <continuous/reduced_chain.hpp>

#include <cmath>
#include <iostream>

namespace ct = tinysdp::continuous;
namespace eg = tinysdp::continuous::engine;

int main() {
    ct::PolynomialPlanningProblem p;
    p.dimension = 3; p.degree = 3; p.num_segments = 2; p.continuity_order = 1;
    p.derivative_cost_order = 1;
    p.start = Eigen::Vector3d(-2, 0, 0); p.goal = Eigen::Vector3d(2, 0, 0);
    p.segment_durations = {1, 1}; p.safety_margin = 0.05;
    // Crosses the straight line near its midpoint at t = 1.
    p.add_moving_sphere(Eigen::Vector3d(0, -1.2, 0), Eigen::Vector3d(0, 1.2, 0), 0.4);
    p.add_sphere(Eigen::Vector3d(1.2, 0.8, 0.3), 0.3);

    const auto n = eg::make_normalization(p);
    const auto built = ct::build_reduced_chain_continuous_sdp(eg::normalize(p, n));
    eg::Solver<double> solver;
    if (!solver.setup(eg::make_model(built.conic), eg::Settings<double>{}, 0)) {
        std::cerr << solver.error() << '\n'; return 1;
    }
    const auto info = solver.solve();
    const auto zv = solver.z();
    const ct::Vector z = Eigen::Map<const ct::Vector>(zv.data(), static_cast<Eigen::Index>(zv.size()));
    const ct::Matrix gamma = n.physical(ct::reconstruct_gamma(built.layout, z));
    const auto certificate = ct::certify_sphere_avoidance(p, gamma, info.converged);

    // Dense sampling of the physical clearance.
    double sampled = std::numeric_limits<double>::infinity();
    for (int segment = 0; segment < 2; ++segment)
        for (int i = 0; i <= 20000; ++i) {
            const double s = i / 20000.0, t = segment + s;
            const Eigen::Vector3d q = gamma.middleCols(3 * segment, 4) * ct::bernstein_basis(3, s);
            for (const auto& sphere : p.spheres)
                sampled = std::min(sampled, (q - sphere.center_at(t)).norm() - sphere.radius);
        }
    // The static-obstacle interpretation of the same trajectory must differ.
    auto frozen = p; frozen.spheres[0].velocity.resize(0);
    const auto static_view = ct::certify_sphere_avoidance(frozen, gamma, info.converged);

    std::cout << "converged " << info.converged << " iterations " << info.iterations
              << " certificate " << certificate.minimum_clearance << " sampled " << sampled
              << " static-view " << static_view.minimum_clearance << '\n';
    bool ok = info.converged
        && std::abs(certificate.minimum_clearance - sampled) < 1e-6
        && std::abs(static_view.minimum_clearance - certificate.minimum_clearance) > 1e-3;

    // Route repair: pass above the moving sphere where it crosses (t = 1).
    auto routed = p;
    routed.add_route_restriction(1, 0.0, Eigen::Vector3d(0, 0, 1), 0, 0.07);
    const auto routed_built = ct::build_reduced_chain_continuous_sdp(eg::normalize(routed, n));
    eg::Solver<double> repaired;
    ok = ok && repaired.setup(eg::make_model(routed_built.conic), eg::Settings<double>{}, 0);
    const auto routed_info = repaired.solve();
    const auto rz = repaired.z();
    const ct::Vector r = Eigen::Map<const ct::Vector>(rz.data(), static_cast<Eigen::Index>(rz.size()));
    const auto routed_certificate = ct::certify_sphere_avoidance(
        p, n.physical(ct::reconstruct_gamma(routed_built.layout, r)), routed_info.converged);
    std::cout << "routed converged " << routed_info.converged << " clearance "
              << routed_certificate.minimum_clearance << " status "
              << ct::physical_status_name(routed_certificate.status) << '\n';
    ok = ok && routed_info.converged && routed_certificate.status == ct::PhysicalStatus::kCertified;
    // Legacy chain builder must refuse moving spheres.
    bool refused = false;
    try { ct::build_chain_continuous_sdp(p); } catch (const std::invalid_argument&) { refused = true; }
    if (!ok || !refused) { std::cerr << "moving sphere test failed\n"; return 1; }
    return 0;
}
