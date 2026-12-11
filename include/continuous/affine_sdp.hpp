#pragma once

#include <string>
#include <vector>

#include <continuous/bernstein.hpp>

namespace tinysdp::continuous {

// One affine symmetric matrix map
//
//     F(z) = constant + sum_j z_j coefficients[j].
//
// TinySDP-CT treats F(z) >= 0 as one independent PSD cone. Legacy problems
// retain dense coefficients; native chain problems may store only active terms.
struct TinyAffineTerm {
    int variable = -1;
    Matrix coefficient;
};

struct TinyAffinePSD {
    std::string name;
    int dimension = 0;
    Matrix constant;
    std::vector<Matrix> coefficients;
    std::vector<TinyAffineTerm> sparse_coefficients;

    // Used while assembling a sparse affine block. One term per variable.
    Matrix& sparse_coefficient(int variable);

    Matrix evaluate(const Vector& z) const;
    void validate(int num_variables) const;
};

// Solver-independent continuous SDP in affine conic form:
//
//     minimize objective_constant + objective.dot(z)
//              + 0.5 * z.dot(quadratic_diagonal.asDiagonal() * z)
//     subject to Aeq z = beq
//                psd_blocks[k](z) >= 0.
struct TinyContinuousProblem {
    int num_variables = 0;
    tinytype objective_constant = 0;
    Vector objective;
    // Optional nonnegative diagonal convex quadratic term. Empty means zero.
    Vector quadratic_diagonal;
    Matrix Aeq;
    Vector beq;
    std::vector<TinyAffinePSD> psd_blocks;

    void validate() const;
    tinytype objective_value(const Vector& z) const;
    tinytype equality_residual(const Vector& z) const;
};

tinytype frobenius_inner_product(const Matrix& left, const Matrix& right);

Vector affine_adjoint(const TinyContinuousProblem& problem,
                      const std::vector<Matrix>& values);

// Sum_k F_k^* F_k, used by the continuous ADMM z-update.
Matrix affine_normal_matrix(const TinyContinuousProblem& problem);

tinytype minimum_eigenvalue(const Matrix& symmetric_matrix);
Matrix project_psd(const Matrix& symmetric_matrix);

}  // namespace tinysdp::continuous
