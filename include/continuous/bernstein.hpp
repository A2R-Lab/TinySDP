#pragma once

#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <solver/types.hpp>

namespace tinysdp::continuous {

using Matrix = Eigen::Matrix<tinytype, Eigen::Dynamic, Eigen::Dynamic>;
using Vector = Eigen::Matrix<tinytype, Eigen::Dynamic, 1>;

tinytype binomial(int n, int k);
tinytype falling_factorial(int degree, int order);

Vector bernstein_basis(int degree, tinytype s);
Matrix derivative_map(int degree, int order);
Matrix bernstein_gram(int degree);
Matrix derivative_cost_gram(int degree, int order);

// Convert coefficients in a Bernstein basis into increasing-order power-basis
// coefficients. The represented polynomial is unchanged.
std::vector<tinytype> bernstein_to_power(const Vector& coefficients);
tinytype evaluate_power_polynomial(const std::vector<tinytype>& coefficients,
                                   tinytype s);

// Exact de Casteljau subdivision for a control-point matrix whose columns are
// the Bernstein control points.
std::pair<Matrix, Matrix> subdivide_bernstein(const Matrix& control_points,
                                             tinytype s);
Matrix subdivide_bernstein_equal(const Matrix& control_points, int pieces);

}  // namespace tinysdp::continuous
