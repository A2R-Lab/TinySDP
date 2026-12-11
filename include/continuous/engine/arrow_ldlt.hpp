#pragma once

// Explicit block-arrow solve of the existing regularized KKT. The common
// block contains primal variables only. Local components contain primal
// variables followed by equalities, so their unpivoted LDL factors have
// positive primal and negative equality pivots (quasi-definiteness). No
// regularization is introduced here. Unsupported/failed factors are reported
// to the caller, which retains the native factorization as a fallback.
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <map>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace tinysdp::continuous::engine {

class ArrowLDLT {
    struct Entry { int source, row, col; };
    struct Local {
        std::vector<int> vertices, core;
        std::vector<Entry> diagonal_entries, coupling_entries;
        int primal = 0;
        Eigen::MatrixXd matrix, lower, coupling, response;
        Eigen::VectorXd diagonal;
        bool factor() {
            const int n = static_cast<int>(vertices.size());
            lower.setIdentity(n, n); diagonal.resize(n);
            for (int j = 0; j < n; ++j) {
                double d = matrix(j, j);
                for (int k = 0; k < j; ++k) d -= lower(j, k) * lower(j, k) * diagonal[k];
                if (!std::isfinite(d) || (j < primal ? d <= 0 : d >= 0)) return false;
                diagonal[j] = d;
                for (int i = j + 1; i < n; ++i) {
                    double value = matrix(i, j);
                    for (int k = 0; k < j; ++k) value -= lower(i, k) * diagonal[k] * lower(j, k);
                    lower(i, j) = value / d;
                }
            }
            return lower.allFinite();
        }
        Eigen::MatrixXd solve(Eigen::MatrixXd rhs) const {
            lower.template triangularView<Eigen::UnitLower>().solveInPlace(rhs);
            rhs.array().colwise() /= diagonal.array();
            lower.transpose().template triangularView<Eigen::UnitUpper>().solveInPlace(rhs);
            return rhs;
        }
    };
    int n_ = 0, core_ = 0, primal_ = 0;
    bool eligible_ = false, factored_ = false;
    std::string reason_ = "not_analyzed";
    std::vector<int> outer_, inner_;
    std::vector<Entry> common_entries_;
    std::vector<Local> local_;
    Eigen::MatrixXd schur_;
    Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> common_factor_;
    bool fail(const char* why) { reason_ = why; factored_ = false; return false; }
public:
    bool analyzePattern(const Eigen::SparseMatrix<double>& a, int core, int primal) {
        eligible_ = factored_ = false; reason_ = "invalid_partition";
        local_.clear(); common_entries_.clear();
        n_ = static_cast<int>(a.rows()); core_ = core; primal_ = primal;
        if (!a.isCompressed() || a.rows() != a.cols() || core <= 0 || core >= primal || primal > n_) return false;
        outer_.assign(a.outerIndexPtr(), a.outerIndexPtr() + n_ + 1);
        inner_.assign(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros());
        std::vector<int> parent(n_); std::iota(parent.begin(), parent.end(), 0);
        const auto root = [&](int v) { while (parent[v] != v) { parent[v] = parent[parent[v]]; v = parent[v]; } return v; };
        for (int c = 0; c < n_; ++c) for (int p = outer_[c]; p < outer_[c + 1]; ++p) {
            const int r = inner_[p];
            if (r < c) { reason_ = "requires_lower_triangle"; return false; }
            if (c >= core && r != c) { const int u = root(r), v = root(c); parent[std::max(u, v)] = std::min(u, v); }
        }
        std::map<int, int> ids;
        std::vector<int> group(n_, -1), position(n_, -1);
        for (int v = core; v < n_; ++v) {
            const int r = root(v);
            auto it = ids.find(r);
            if (it == ids.end()) { const int id = static_cast<int>(local_.size()); it = ids.emplace(r, id).first; local_.emplace_back(); }
            auto& block = local_[it->second]; group[v] = it->second; position[v] = static_cast<int>(block.vertices.size());
            block.vertices.push_back(v); if (v < primal) ++block.primal;
        }
        for (auto& block : local_) {
            if (block.vertices.size() > 24 || block.primal == 0) { reason_ = "unsupported_local_component"; return false; }
        }
        for (int c = 0; c < core; ++c) for (int p = outer_[c]; p < outer_[c + 1]; ++p)
            if (inner_[p] >= core) local_[group[inner_[p]]].core.push_back(c);
        for (auto& block : local_) {
            std::sort(block.core.begin(), block.core.end()); block.core.erase(std::unique(block.core.begin(), block.core.end()), block.core.end());
            const int d = static_cast<int>(block.vertices.size()), k = static_cast<int>(block.core.size());
            block.matrix.resize(d, d); block.coupling.resize(d, k); block.response.resize(d, k);
        }
        for (int c = 0; c < n_; ++c) for (int p = outer_[c]; p < outer_[c + 1]; ++p) {
            const int r = inner_[p];
            if (r < core) common_entries_.push_back({p, r, c});
            else if (c < core) {
                auto& block = local_[group[r]];
                const int j = static_cast<int>(std::lower_bound(block.core.begin(), block.core.end(), c) - block.core.begin());
                block.coupling_entries.push_back({p, position[r], j});
            } else {
                if (group[r] != group[c]) { reason_ = "cross_local_edge"; return false; }
                local_[group[r]].diagonal_entries.push_back({p, position[r], position[c]});
            }
        }
        schur_.resize(core, core); eligible_ = true; reason_ = "ok"; return true;
    }
    bool factorize(const Eigen::SparseMatrix<double>& a) {
        factored_ = false;
        if (!eligible_) return false;
        if (a.rows() != n_ || a.cols() != n_ || !a.isCompressed() || a.nonZeros() != static_cast<int>(inner_.size()) ||
            !std::equal(outer_.begin(), outer_.end(), a.outerIndexPtr()) || !std::equal(inner_.begin(), inner_.end(), a.innerIndexPtr()))
            return fail("pattern_changed");
        schur_.setZero(); const double* values = a.valuePtr();
        for (const auto& e : common_entries_) schur_(e.row, e.col) = values[e.source];
        for (auto& block : local_) {
            block.matrix.setZero(); block.coupling.setZero();
            for (const auto& e : block.diagonal_entries) block.matrix(e.row, e.col) = values[e.source];
            for (const auto& e : block.coupling_entries) block.coupling(e.row, e.col) = values[e.source];
            if (!block.factor()) return fail("local_pivot_failed");
            block.response = block.solve(block.coupling);
            if (!block.response.allFinite()) return fail("local_solve_nonfinite");
            const Eigen::MatrixXd update = block.coupling.transpose() * block.response;
            for (int c = 0; c < update.cols(); ++c) for (int r = c; r < update.rows(); ++r)
                schur_(block.core[r], block.core[c]) -= update(r, c);
        }
        if (!schur_.allFinite()) return fail("schur_nonfinite");
        common_factor_.compute(schur_.selfadjointView<Eigen::Lower>());
        if (common_factor_.info() != Eigen::Success) return fail("schur_factor_failed");
        factored_ = true; reason_ = "ok"; return true;
    }
    Eigen::VectorXd solve(const Eigen::VectorXd& rhs) const {
        if (!factored_ || rhs.size() != n_) return Eigen::VectorXd::Constant(n_, std::numeric_limits<double>::quiet_NaN());
        Eigen::VectorXd out(n_), reduced = rhs.head(core_);
        for (const auto& block : local_) {
            Eigen::VectorXd b(block.vertices.size());
            for (int i = 0; i < b.size(); ++i) b[i] = rhs[block.vertices[i]];
            const Eigen::VectorXd y = block.solve(b);
            const Eigen::VectorXd correction = block.coupling.transpose() * y;
            for (int j = 0; j < correction.size(); ++j) reduced[block.core[j]] -= correction[j];
            for (int i = 0; i < y.size(); ++i) out[block.vertices[i]] = y[i];
        }
        out.head(core_) = common_factor_.solve(reduced);
        for (const auto& block : local_) {
            Eigen::VectorXd x(block.core.size()); for (int j = 0; j < x.size(); ++j) x[j] = out[block.core[j]];
            const Eigen::VectorXd correction = block.response * x;
            for (int i = 0; i < correction.size(); ++i) out[block.vertices[i]] -= correction[i];
        }
        return out;
    }
    bool eligible() const { return eligible_; }
    const std::string& reason() const { return reason_; }
    int components() const { return static_cast<int>(local_.size()); }
    int max_component() const { int n = 0; for (const auto& b : local_) n = std::max(n, static_cast<int>(b.vertices.size())); return n; }
    int core_size() const { return core_; }
};
}
