#include <continuous/bernstein.hpp>
#include <continuous/sos.hpp>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main() {
    namespace ct = tinysdp::continuous;
    try {
        std::mt19937_64 generator(20260918ULL);
        std::normal_distribution<tinytype> normal(0, 1);
        ct::Matrix control(3, 4);
        for (int row = 0; row < control.rows(); ++row) {
            for (int column = 0; column < control.cols(); ++column) {
                control(row, column) = normal(generator);
            }
        }

        const ct::Matrix pieces = ct::subdivide_bernstein_equal(control, 3);
        tinytype maximum_curve_error = 0;
        for (int sample = 0; sample <= 1000; ++sample) {
            const tinytype s = tinytype(sample) / tinytype(1000);
            const Eigen::Vector3d expected = control * ct::bernstein_basis(3, s);
            const int piece = std::min(2, static_cast<int>(s * 3));
            const tinytype local = s == tinytype(1)
                ? tinytype(1) : 3 * s - piece;
            const Eigen::Vector3d actual = pieces.middleCols(piece * 3, 4)
                * ct::bernstein_basis(3, local);
            maximum_curve_error = std::max(
                maximum_curve_error, (actual - expected).norm());
        }
        require(maximum_curve_error < tinytype(1e-12),
                "de Casteljau subdivision changed the curve");

        const ct::Matrix cost = ct::derivative_cost_gram(3, 1);
        const tinytype original_cost =
            (cost * control.transpose() * control).trace();
        tinytype split_cost = 0;
        for (int piece = 0; piece < 3; ++piece) {
            const ct::Matrix local = pieces.middleCols(piece * 3, 4);
            split_cost += 3 * (cost * local.transpose() * local).trace();
        }
        require(std::abs(split_cost - original_cost)
                    <= tinytype(1e-12) * std::max(tinytype(1), original_cost),
                "duration-scaled derivative cost changed under subdivision");

        ct::Matrix symmetric = ct::Matrix::Random(4, 4);
        symmetric = tinytype(0.5) * (symmetric + symmetric.transpose());
        const ct::Vector coefficients =
            ct::bernstein_product_coefficients(symmetric, 3);
        for (int sample = 0; sample <= 100; ++sample) {
            const tinytype s = tinytype(sample) / tinytype(100);
            const ct::Vector basis = ct::bernstein_basis(3, s);
            const tinytype direct = basis.dot(symmetric * basis);
            const tinytype expanded = ct::bernstein_basis(6, s).dot(coefficients);
            require(std::abs(direct - expanded) < tinytype(1e-12),
                    "Bernstein product identity failed");
        }

        std::cout << "continuous_math_test passed\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "continuous_math_test failed: " << exception.what() << '\n';
        return 1;
    }
}
