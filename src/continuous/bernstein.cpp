#include <continuous/bernstein.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tinysdp::continuous {

tinytype binomial(int n, int k) {
    if (n < 0 || k < 0 || k > n) return tinytype(0);
    if (k == 0 || k == n) return tinytype(1);
    k = std::min(k, n - k);
    tinytype value = 1;
    for (int i = 1; i <= k; ++i) {
        value *= tinytype(n - k + i) / tinytype(i);
    }
    return value;
}

tinytype falling_factorial(int degree, int order) {
    if (degree < 0 || order < 0 || order > degree) {
        throw std::invalid_argument(
            "falling_factorial requires 0 <= order <= degree");
    }
    tinytype value = 1;
    for (int i = 0; i < order; ++i) value *= tinytype(degree - i);
    return value;
}

Vector bernstein_basis(int degree, tinytype s) {
    if (degree < 0) {
        throw std::invalid_argument("Bernstein degree must be nonnegative");
    }
    Vector basis(degree + 1);
    for (int i = 0; i <= degree; ++i) {
        basis(i) = binomial(degree, i) * std::pow(s, i)
                 * std::pow(tinytype(1) - s, degree - i);
    }
    return basis;
}

Matrix derivative_map(int degree, int order) {
    if (degree < 0 || order < 0 || order > degree) {
        throw std::invalid_argument(
            "derivative_map requires 0 <= order <= degree");
    }
    Matrix map = Matrix::Zero(degree + 1, degree - order + 1);
    for (int column = 0; column <= degree - order; ++column) {
        for (int j = 0; j <= order; ++j) {
            const tinytype sign = ((order - j) % 2 == 0)
                ? tinytype(1) : tinytype(-1);
            map(column + j, column) = sign * binomial(order, j);
        }
    }
    return map;
}

Matrix bernstein_gram(int degree) {
    if (degree < 0) {
        throw std::invalid_argument("Bernstein degree must be nonnegative");
    }
    Matrix gram(degree + 1, degree + 1);
    for (int i = 0; i <= degree; ++i) {
        for (int j = 0; j <= degree; ++j) {
            gram(i, j) = binomial(degree, i) * binomial(degree, j)
                       / (tinytype(2 * degree + 1)
                          * binomial(2 * degree, i + j));
        }
    }
    return gram;
}

Matrix derivative_cost_gram(int degree, int order) {
    const Matrix difference = derivative_map(degree, order);
    const tinytype scale = falling_factorial(degree, order);
    return scale * scale * difference * bernstein_gram(degree - order)
         * difference.transpose();
}

std::vector<tinytype> bernstein_to_power(const Vector& coefficients) {
    if (coefficients.size() == 0) return {};
    const int degree = static_cast<int>(coefficients.size()) - 1;
    std::vector<tinytype> power(degree + 1, tinytype(0));
    for (int i = 0; i <= degree; ++i) {
        for (int k = i; k <= degree; ++k) {
            const tinytype sign = ((k - i) % 2 == 0)
                ? tinytype(1) : tinytype(-1);
            power[k] += coefficients(i) * binomial(degree, i)
                      * binomial(degree - i, k - i) * sign;
        }
    }
    return power;
}

tinytype evaluate_power_polynomial(const std::vector<tinytype>& coefficients,
                                   tinytype s) {
    tinytype result = 0;
    for (auto iterator = coefficients.rbegin();
         iterator != coefficients.rend(); ++iterator) {
        result = result * s + *iterator;
    }
    return result;
}

std::pair<Matrix, Matrix> subdivide_bernstein(const Matrix& control_points,
                                             tinytype s) {
    if (control_points.cols() == 0 || s < tinytype(0) || s > tinytype(1)) {
        throw std::invalid_argument(
            "subdivide_bernstein requires control points and 0 <= s <= 1");
    }
    const int degree = static_cast<int>(control_points.cols()) - 1;
    Matrix left(control_points.rows(), degree + 1);
    Matrix right(control_points.rows(), degree + 1);
    Matrix level = control_points;
    left.col(0) = control_points.col(0);
    right.col(degree) = control_points.col(degree);
    for (int depth = 1; depth <= degree; ++depth) {
        level = ((tinytype(1) - s) * level.leftCols(level.cols() - 1)
              + s * level.rightCols(level.cols() - 1)).eval();
        left.col(depth) = level.col(0);
        right.col(degree - depth) = level.col(level.cols() - 1);
    }
    return {left, right};
}

Matrix subdivide_bernstein_equal(const Matrix& control_points, int pieces) {
    if (pieces < 1) {
        throw std::invalid_argument("subdivision requires at least one piece");
    }
    if (pieces == 1) return control_points;
    const int degree = static_cast<int>(control_points.cols()) - 1;
    Matrix result(control_points.rows(), degree * pieces + 1);
    Matrix remainder = control_points;
    for (int piece = 0; piece < pieces; ++piece) {
        Matrix current;
        if (piece + 1 == pieces) {
            current = remainder;
        } else {
            const tinytype local_split = tinytype(1) / tinytype(pieces - piece);
            auto split = subdivide_bernstein(remainder, local_split);
            current = std::move(split.first);
            remainder = std::move(split.second);
        }
        if (piece == 0) {
            result.leftCols(degree + 1) = current;
        } else {
            result.middleCols(piece * degree + 1, degree) =
                current.rightCols(degree);
        }
    }
    return result;
}

}  // namespace tinysdp::continuous
