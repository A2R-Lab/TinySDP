#include <continuous/affine_sdp.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/Eigenvalues>

namespace tinysdp::continuous {

namespace {

void require_symmetric(const Matrix& matrix, const std::string& label) {
    if (!matrix.allFinite()) throw std::invalid_argument(label + " must be finite");
    const tinytype scale = std::max(tinytype(1), matrix.norm());
    if ((matrix - matrix.transpose()).norm() > tinytype(1e-12) * scale) {
        throw std::invalid_argument(label + " must be symmetric");
    }
}

}  // namespace

Matrix& TinyAffinePSD::sparse_coefficient(int variable) {
    if (!coefficients.empty() || variable < 0) {
        throw std::invalid_argument("sparse affine coefficient is invalid");
    }
    for (TinyAffineTerm& term : sparse_coefficients) {
        if (term.variable == variable) return term.coefficient;
    }
    sparse_coefficients.push_back(
        {variable, Matrix::Zero(dimension, dimension)});
    return sparse_coefficients.back().coefficient;
}

Matrix TinyAffinePSD::evaluate(const Vector& z) const {
    if (!coefficients.empty() && z.size() != static_cast<int>(coefficients.size())) {
        throw std::invalid_argument("affine PSD evaluation has wrong z size");
    }
    Matrix value = constant;
    if (!coefficients.empty()) {
        for (int variable = 0; variable < z.size(); ++variable) {
            if (z(variable) != tinytype(0)) {
                value.noalias() += z(variable) * coefficients[variable];
            }
        }
    } else {
        for (const TinyAffineTerm& term : sparse_coefficients) {
            if (term.variable >= z.size()) {
                throw std::invalid_argument("affine PSD evaluation has wrong z size");
            }
            value.noalias() += z(term.variable) * term.coefficient;
        }
    }
    return value;
}

void TinyAffinePSD::validate(int num_variables) const {
    if (dimension <= 0) {
        throw std::invalid_argument("affine PSD dimension must be positive");
    }
    if (constant.rows() != dimension || constant.cols() != dimension) {
        throw std::invalid_argument("affine PSD constant has the wrong shape");
    }
    if (!coefficients.empty()
        && static_cast<int>(coefficients.size()) != num_variables) {
        throw std::invalid_argument("affine PSD has the wrong variable count");
    }
    if (coefficients.empty() && sparse_coefficients.empty()) {
        throw std::invalid_argument("affine PSD has no coefficients");
    }
    require_symmetric(constant, "affine PSD constant");
    for (const Matrix& coefficient : coefficients) {
        if (coefficient.rows() != dimension
            || coefficient.cols() != dimension) {
            throw std::invalid_argument(
                "affine PSD coefficient has the wrong shape");
        }
        require_symmetric(coefficient, "affine PSD coefficient");
    }
    std::vector<bool> seen(num_variables, false);
    for (const TinyAffineTerm& term : sparse_coefficients) {
        if (!coefficients.empty() || term.variable < 0
            || term.variable >= num_variables || seen[term.variable]
            || term.coefficient.rows() != dimension
            || term.coefficient.cols() != dimension) {
            throw std::invalid_argument("sparse affine PSD term is invalid");
        }
        seen[term.variable] = true;
        require_symmetric(term.coefficient, "sparse affine PSD coefficient");
    }
}

void TinyContinuousProblem::validate() const {
    if (num_variables <= 0) {
        throw std::invalid_argument(
            "continuous problem must have at least one variable");
    }
    if (objective.size() != num_variables || !objective.allFinite()
        || !std::isfinite(objective_constant)) {
        throw std::invalid_argument("continuous objective is invalid");
    }
    if (quadratic_diagonal.size() != 0
        && (quadratic_diagonal.size() != num_variables
            || !quadratic_diagonal.allFinite()
            || (quadratic_diagonal.array() < tinytype(0)).any())) {
        throw std::invalid_argument("continuous quadratic diagonal is invalid");
    }
    if (Aeq.cols() != num_variables || Aeq.rows() != beq.size()
        || !Aeq.allFinite() || !beq.allFinite()) {
        throw std::invalid_argument("continuous equalities are invalid");
    }
    if (psd_blocks.empty()) {
        throw std::invalid_argument(
            "continuous problem must contain at least one PSD block");
    }
    for (const TinyAffinePSD& block : psd_blocks) {
        block.validate(num_variables);
    }
}

tinytype TinyContinuousProblem::objective_value(const Vector& z) const {
    if (z.size() != num_variables) {
        throw std::invalid_argument("objective evaluation has wrong z size");
    }
    tinytype value = objective_constant + objective.dot(z);
    if (quadratic_diagonal.size() != 0) {
        value += tinytype(0.5)
            * quadratic_diagonal.dot(z.cwiseProduct(z));
    }
    return value;
}

tinytype TinyContinuousProblem::equality_residual(const Vector& z) const {
    if (z.size() != num_variables) {
        throw std::invalid_argument("equality evaluation has wrong z size");
    }
    if (Aeq.rows() == 0) return tinytype(0);
    return (Aeq * z - beq).cwiseAbs().maxCoeff();
}

tinytype frobenius_inner_product(const Matrix& left, const Matrix& right) {
    if (left.rows() != right.rows() || left.cols() != right.cols()) {
        throw std::invalid_argument("Frobenius product shape mismatch");
    }
    return (left.array() * right.array()).sum();
}

Vector affine_adjoint(const TinyContinuousProblem& problem,
                      const std::vector<Matrix>& values) {
    if (values.size() != problem.psd_blocks.size()) {
        throw std::invalid_argument("affine adjoint block count mismatch");
    }
    Vector result = Vector::Zero(problem.num_variables);
    for (std::size_t block = 0; block < problem.psd_blocks.size(); ++block) {
        if (values[block].rows() != problem.psd_blocks[block].dimension
            || values[block].cols() != problem.psd_blocks[block].dimension) {
            throw std::invalid_argument("affine adjoint matrix shape mismatch");
        }
        const TinyAffinePSD& affine = problem.psd_blocks[block];
        if (affine.coefficients.empty()) {
            for (const TinyAffineTerm& term : affine.sparse_coefficients) {
                result(term.variable) += frobenius_inner_product(
                    term.coefficient, values[block]);
            }
        } else {
            for (int variable = 0; variable < problem.num_variables; ++variable) {
                result(variable) += frobenius_inner_product(
                    affine.coefficients[variable], values[block]);
            }
        }
    }
    return result;
}

Matrix affine_normal_matrix(const TinyContinuousProblem& problem) {
    Matrix normal = Matrix::Zero(problem.num_variables, problem.num_variables);
    for (const TinyAffinePSD& block : problem.psd_blocks) {
        if (block.coefficients.empty()) {
            for (std::size_t i = 0; i < block.sparse_coefficients.size(); ++i) {
                const TinyAffineTerm& left = block.sparse_coefficients[i];
                for (std::size_t j = i; j < block.sparse_coefficients.size(); ++j) {
                    const TinyAffineTerm& right = block.sparse_coefficients[j];
                    const tinytype value = frobenius_inner_product(
                        left.coefficient, right.coefficient);
                    normal(left.variable, right.variable) += value;
                    if (i != j) normal(right.variable, left.variable) += value;
                }
            }
        } else {
            for (int row = 0; row < problem.num_variables; ++row) {
                for (int column = row; column < problem.num_variables; ++column) {
                    const tinytype value = frobenius_inner_product(
                        block.coefficients[row], block.coefficients[column]);
                    normal(row, column) += value;
                    if (row != column) normal(column, row) += value;
                }
            }
        }
    }
    return normal;
}

tinytype minimum_eigenvalue(const Matrix& symmetric_matrix) {
    if (symmetric_matrix.rows() == 0
        || symmetric_matrix.rows() != symmetric_matrix.cols()) {
        throw std::invalid_argument(
            "minimum_eigenvalue requires a nonempty square matrix");
    }
    const Matrix symmetric = tinytype(0.5)
        * (symmetric_matrix + symmetric_matrix.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix> eigensolver(symmetric);
    if (eigensolver.info() != Eigen::Success) {
        throw std::runtime_error("symmetric eigensolver failed");
    }
    return eigensolver.eigenvalues().minCoeff();
}

Matrix project_psd(const Matrix& symmetric_matrix) {
    if (symmetric_matrix.rows() == 0
        || symmetric_matrix.rows() != symmetric_matrix.cols()) {
        throw std::invalid_argument("PSD projection requires a square matrix");
    }
    const Matrix symmetric = tinytype(0.5)
        * (symmetric_matrix + symmetric_matrix.transpose());
    Eigen::SelfAdjointEigenSolver<Matrix> eigensolver(symmetric);
    if (eigensolver.info() != Eigen::Success) {
        throw std::runtime_error("PSD projection eigensolver failed");
    }
    const Vector eigenvalues =
        eigensolver.eigenvalues().cwiseMax(tinytype(0));
    return eigensolver.eigenvectors() * eigenvalues.asDiagonal()
         * eigensolver.eigenvectors().transpose();
}

}  // namespace tinysdp::continuous
