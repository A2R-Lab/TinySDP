#include <continuous/polynomial_problem.hpp>

#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
    namespace ct = tinysdp::continuous;
    try {
        ct::PolynomialPlanningProblem planning;
        planning.dimension = 3;
        planning.degree = 3;
        planning.num_segments = 1;
        planning.continuity_order = 0;
        planning.derivative_cost_order = 1;
        planning.start = Eigen::Vector3d(-2, 0, 0);
        planning.goal = Eigen::Vector3d(2, 0, 0);
        planning.segment_durations = {1};
        planning.add_sphere(Eigen::Vector3d(0, 0, 0), 0.75);

        const ct::BuiltPolynomialSDP built = ct::build_continuous_sdp(planning);
        require(built.conic.num_variables == 25,
                "cubic fixture must have 25 variables");
        require(built.conic.Aeq.rows() == 7,
                "cubic fixture must have seven coefficient equalities");
        require(built.conic.psd_blocks.size() == 3,
                "cubic fixture must have three PSD blocks");
        require(built.conic.psd_blocks[0].dimension == 5
                && built.conic.psd_blocks[1].dimension == 4
                && built.conic.psd_blocks[2].dimension == 3,
                "cubic fixture PSD dimensions changed");
        require(built.conic.Aeq.fullPivLu().rank() == 7,
                "cubic fixture equalities are rank deficient");

        const ct::Vector zero = ct::Vector::Zero(built.conic.num_variables);
        const ct::Matrix gamma = ct::reconstruct_gamma(built.layout, zero);
        require((gamma.col(0) - planning.start).norm() < 1e-14
                && (gamma.col(3) - planning.goal).norm() < 1e-14,
                "facial parameterization lost endpoint conditions");
        require(gamma.middleCols(1, 2).norm() < 1e-14,
                "legacy C0 affine origin must preserve Phase 1 coordinates");
        require(ct::minimum_eigenvalue(
                    built.conic.psd_blocks[0].evaluate(zero)) > -1e-14,
                "zero latent trajectory block must be PSD");

        std::cout << "polynomial_problem_test passed\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "polynomial_problem_test failed: "
                  << exception.what() << '\n';
        return 1;
    }
}
