#pragma once

#include <continuous/bernstein.hpp>

namespace tinysdp::continuous {

int symmetric_variable_count(int dimension);
Matrix symmetric_basis_matrix(int dimension, int lower_triangular_index);
Matrix unpack_symmetric(const Vector& values, int offset, int dimension);

// If H is (d+1)-by-(d+1), returns the degree-2d Bernstein coefficients of
// b_d(s)^T H b_d(s).
Vector bernstein_product_coefficients(const Matrix& matrix, int degree);

// Returns the degree-2d Bernstein coefficients of
// s(1-s) b_{d-1}(s)^T H b_{d-1}(s).
Vector bernstein_interval_multiplier_coefficients(const Matrix& matrix,
                                                  int degree);

}  // namespace tinysdp::continuous
