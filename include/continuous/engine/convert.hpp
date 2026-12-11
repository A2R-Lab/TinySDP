#pragma once

// Host-side bridge from the assembled reference model to the engine model.

#include <continuous/affine_sdp.hpp>
#include <continuous/engine/engine.hpp>

#include <stdexcept>

namespace tinysdp::continuous::engine {

// Weight for derivative-bound cones (see Model::cone_weights); chosen from the
// kinematic stress category.
constexpr double kDerivativeBoundWeight = 0.3;

template<class S = tinytype>
Model<S> make_model(const TinyContinuousProblem& problem) {
    if (problem.quadratic_diagonal.size() && problem.quadratic_diagonal.squaredNorm() != 0)
        throw std::invalid_argument("engine requires a linear objective");
    Model<S> model;
    model.num_variables = problem.num_variables;
    model.num_equalities = static_cast<int>(problem.Aeq.rows());
    model.objective_constant = static_cast<S>(problem.objective_constant);
    model.objective.resize(problem.num_variables);
    for (int i = 0; i < problem.num_variables; ++i) model.objective[i] = static_cast<S>(problem.objective(i));
    model.Aeq.resize(static_cast<std::size_t>(model.num_equalities) * model.num_variables);
    for (int r = 0; r < model.num_equalities; ++r)
        for (int c = 0; c < model.num_variables; ++c)
            model.Aeq[static_cast<std::size_t>(r) * model.num_variables + c] = static_cast<S>(problem.Aeq(r, c));
    model.beq.resize(model.num_equalities);
    for (int r = 0; r < model.num_equalities; ++r) model.beq[r] = static_cast<S>(problem.beq(r));
    for (const auto& block : problem.psd_blocks) {
        typename Model<S>::Cone cone;
        cone.dimension = block.dimension;
        cone.begin = static_cast<int>(model.entries.size());
        const auto add = [&](int variable, const Matrix& coefficient) {
            for (int column = 0; column < block.dimension; ++column)
                for (int row = 0; row < block.dimension; ++row)
                    if (coefficient(row, column) != 0)
                        model.entries.push_back({variable, column * block.dimension + row,
                                                 static_cast<S>(coefficient(row, column))});
        };
        if (block.coefficients.empty()) {
            for (const auto& term : block.sparse_coefficients) add(term.variable, term.coefficient);
        } else {
            for (int variable = 0; variable < problem.num_variables; ++variable)
                add(variable, block.coefficients[variable]);
        }
        cone.end = static_cast<int>(model.entries.size());
        for (int column = 0; column < block.dimension; ++column)
            for (int row = 0; row < block.dimension; ++row)
                model.constants.push_back(static_cast<S>(block.constant(row, column)));
        model.cones.push_back(cone);
        model.cone_weights.push_back(static_cast<S>(
            block.name.rfind("derivative_", 0) == 0 ? kDerivativeBoundWeight : 1.0));
    }
    return model;
}

// Scalar route halfspaces from the reference representation.
template<class S = tinytype>
std::vector<ExtraRow<S>> make_extra_rows(const std::vector<TinyAffinePSD>& rows) {
    std::vector<ExtraRow<S>> result;
    for (const auto& block : rows) {
        if (block.dimension != 1) throw std::invalid_argument("extra rows must be scalar");
        ExtraRow<S> row;
        row.constant = static_cast<S>(block.constant(0, 0));
        if (block.coefficients.empty()) {
            for (const auto& term : block.sparse_coefficients)
                if (term.coefficient(0, 0) != 0) row.terms.push_back({term.variable, static_cast<S>(term.coefficient(0, 0))});
        } else {
            for (std::size_t v = 0; v < block.coefficients.size(); ++v)
                if (block.coefficients[v](0, 0) != 0) row.terms.push_back({static_cast<int>(v), static_cast<S>(block.coefficients[v](0, 0))});
        }
        result.push_back(std::move(row));
    }
    return result;
}

}  // namespace tinysdp::continuous::engine
