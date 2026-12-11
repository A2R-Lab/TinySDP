#include <continuous/affine_sdp.hpp>

#include <cmath>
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
        ct::TinyContinuousProblem problem;
        problem.num_variables = 2;
        problem.objective_constant = 3;
        problem.objective = ct::Vector(2);
        problem.objective << 1, -2;
        problem.Aeq = ct::Matrix::Zero(1, 2);
        problem.Aeq << 1, 1;
        problem.beq = ct::Vector::Constant(1, 2);

        ct::TinyAffinePSD block;
        block.name = "fixture";
        block.dimension = 2;
        block.constant = ct::Matrix::Identity(2, 2);
        block.coefficients.assign(2, ct::Matrix::Zero(2, 2));
        block.coefficients[0](0, 0) = 1;
        block.coefficients[1](0, 1) = 1;
        block.coefficients[1](1, 0) = 1;
        problem.psd_blocks.push_back(block);
        problem.validate();

        ct::Vector z(2);
        z << 1, 1;
        const ct::Matrix value = problem.psd_blocks[0].evaluate(z);
        require((value - (ct::Matrix(2, 2) << 2, 1, 1, 1).finished()).norm()
                    < 1e-14,
                "affine block evaluation failed");
        require(std::abs(problem.objective_value(z) - 2) < 1e-14,
                "affine objective evaluation failed");
        require(problem.equality_residual(z) < 1e-14,
                "affine equality evaluation failed");

        const ct::Matrix normal = ct::affine_normal_matrix(problem);
        require((normal - (ct::Matrix(2, 2) << 1, 0, 0, 2).finished()).norm()
                    < 1e-14,
                "affine normal matrix failed");

        ct::TinyContinuousProblem sparse_problem = problem;
        ct::TinyAffinePSD& sparse = sparse_problem.psd_blocks[0];
        sparse.coefficients.clear();
        sparse.sparse_coefficient(0)(0, 0) = 1;
        sparse.sparse_coefficient(1)(0, 1) = 1;
        sparse.sparse_coefficient(1)(1, 0) = 1;
        sparse_problem.validate();
        require((sparse.evaluate(z) - value).norm() < 1e-14,
                "sparse affine evaluation differs from dense");
        require((ct::affine_normal_matrix(sparse_problem) - normal).norm()
                    < 1e-14,
                "sparse affine normal differs from dense");
        const std::vector<ct::Matrix> values = {value};
        require((ct::affine_adjoint(sparse_problem, values)
                 - ct::affine_adjoint(problem, values)).norm() < 1e-14,
                "sparse affine adjoint differs from dense");

        const ct::Matrix indefinite =
            (ct::Matrix(2, 2) << 1, 2, 2, 1).finished();
        const ct::Matrix projected = ct::project_psd(indefinite);
        require(ct::minimum_eigenvalue(projected) > -1e-12,
                "PSD projection failed");

        std::cout << "affine_sdp_test passed\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "affine_sdp_test failed: " << exception.what() << '\n';
        return 1;
    }
}
