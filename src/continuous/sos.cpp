#include <continuous/sos.hpp>

#include <stdexcept>

namespace tinysdp::continuous {

int symmetric_variable_count(int dimension) {
    if (dimension < 0) {
        throw std::invalid_argument("matrix dimension must be nonnegative");
    }
    return dimension * (dimension + 1) / 2;
}

Matrix symmetric_basis_matrix(int dimension, int lower_triangular_index) {
    if (lower_triangular_index < 0
        || lower_triangular_index >= symmetric_variable_count(dimension)) {
        throw std::out_of_range("symmetric basis index out of range");
    }
    Matrix basis = Matrix::Zero(dimension, dimension);
    int index = 0;
    for (int column = 0; column < dimension; ++column) {
        for (int row = column; row < dimension; ++row) {
            if (index++ == lower_triangular_index) {
                basis(row, column) = 1;
                basis(column, row) = 1;
                return basis;
            }
        }
    }
    throw std::logic_error("unreachable symmetric basis index");
}

Matrix unpack_symmetric(const Vector& values, int offset, int dimension) {
    const int count = symmetric_variable_count(dimension);
    if (offset < 0 || offset + count > values.size()) {
        throw std::out_of_range("symmetric matrix exceeds packed vector");
    }
    Matrix matrix = Matrix::Zero(dimension, dimension);
    int index = offset;
    for (int column = 0; column < dimension; ++column) {
        for (int row = column; row < dimension; ++row) {
            matrix(row, column) = values(index);
            matrix(column, row) = values(index++);
        }
    }
    return matrix;
}

Vector bernstein_product_coefficients(const Matrix& matrix, int degree) {
    if (degree < 0 || matrix.rows() != degree + 1
        || matrix.cols() != degree + 1) {
        throw std::invalid_argument(
            "Bernstein product matrix has the wrong shape");
    }
    Vector coefficients = Vector::Zero(2 * degree + 1);
    for (int r = 0; r <= 2 * degree; ++r) {
        for (int i = 0; i <= degree; ++i) {
            const int j = r - i;
            if (j < 0 || j > degree) continue;
            coefficients(r) += binomial(degree, i) * binomial(degree, j)
                             / binomial(2 * degree, r) * matrix(i, j);
        }
    }
    return coefficients;
}

Vector bernstein_interval_multiplier_coefficients(const Matrix& matrix,
                                                  int degree) {
    if (degree < 1 || matrix.rows() != degree || matrix.cols() != degree) {
        throw std::invalid_argument(
            "interval multiplier matrix has the wrong shape");
    }
    const Vector lower = bernstein_product_coefficients(matrix, degree - 1);
    Vector coefficients = Vector::Zero(2 * degree + 1);
    for (int r = 1; r <= 2 * degree - 1; ++r) {
        coefficients(r) = tinytype(r * (2 * degree - r))
                        / tinytype(2 * degree * (2 * degree - 1))
                        * lower(r - 1);
    }
    return coefficients;
}

}  // namespace tinysdp::continuous
