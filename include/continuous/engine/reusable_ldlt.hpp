#pragma once

// Reuse the symbolic traversal of Eigen's simplicial LDLT, preserving its
// permutation, scalar elimination order, regularization, and arithmetic.
// Contiguous column prefixes use ordinary multiply/subtract loops so the
// compiler can vectorize independent destinations without a reduction.
// The numeric algorithm follows Eigen's SimplicialCholesky_impl.h, by
// Gael Guennebaud and contributors, licensed under MPL-2.0. This file is
// likewise available under the Mozilla Public License, v. 2.0.

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <vector>

namespace tinysdp::continuous::engine {

class ReusableLDLT : public Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> {
    using Base = Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>>;
    struct Op { int column, begin, end, slot, vector_begin; };
    std::vector<int> input_outer_, input_rows_, input_source_, row_outer_;
    std::vector<Op> operations_;
    std::vector<double> work_;
    bool schedule_ready_ = false;
public:
    void analyzePattern(const Eigen::SparseMatrix<double>& a) {
        Base::analyzePattern(a);
        schedule_ready_ = false;
    }
    long factor_nonzeros() const { return static_cast<long>(m_matrix.nonZeros()); }
    std::size_t scheduled_operations() const { return operations_.size(); }
    std::size_t contiguous_operations() const {
        return std::count_if(operations_.begin(), operations_.end(), [](const Op& op) { return op.vector_begin < op.end; });
    }
    void factorize_reused(const Eigen::SparseMatrix<double>& a) {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
        if (!__builtin_cpu_supports("avx2")) { Base::factorize(a); return; }
#endif
        if (!schedule_ready_) make_schedule(a);
        factorize_numeric(a);
    }
private:
    // Only independent destinations are vectorized; no fused multiply-add or
    // horizontal reduction is allowed to change Eigen's scalar arithmetic.
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __attribute__((target("avx2,no-fma")))
#endif
    void factorize_numeric(const Eigen::SparseMatrix<double>& a) {
        const int size = static_cast<int>(a.rows());
        auto* values = m_matrix.valuePtr();
        const auto* rows = m_matrix.innerIndexPtr();
        const auto* input = a.valuePtr();
        double* y = work_.data();
        std::fill(y, y + size, 0.0);
        m_diag.resize(size);
        bool ok = true;
        for (int k = 0; k < size; ++k) {
            for (int p = input_outer_[k]; p < input_outer_[k + 1]; ++p)
                y[input_rows_[p]] += input[input_source_[p]];
            double d = y[k] * m_shiftScale + m_shiftOffset;
            y[k] = 0.0;
            for (int p = row_outer_[k]; p < row_outer_[k + 1]; ++p) {
                const Op& op = operations_[p];
                const double yi = y[op.column];
                y[op.column] = 0.0;
                const double lki = yi / m_diag[op.column];
                for (int j = op.begin; j < op.vector_begin; ++j) y[rows[j]] -= values[j] * yi;
                if (op.vector_begin < op.end) {
                    double* __restrict dst = y + rows[op.vector_begin];
                    const double* __restrict src = values + op.vector_begin;
                    const int count = op.end - op.vector_begin;
                    for (int j = 0; j < count; ++j) dst[j] -= src[j] * yi;
                }
                d -= lki * yi;
                values[op.slot] = lki;
            }
            m_diag[k] = d;
            if (d == 0.0) { ok = false; break; }
        }
        m_info = ok ? Eigen::Success : Eigen::NumericalIssue;
        m_factorizationIsOk = true;
    }
private:
    void make_schedule(const Eigen::SparseMatrix<double>& a) {
        const int size = static_cast<int>(a.rows());
        // Tag each original CSC entry with its position to recover Eigen's
        // exact permuted input order once, without hashing numeric values.
        Eigen::SparseMatrix<double> tags = a, ap;
        for (int p = 0; p < tags.nonZeros(); ++p) tags.valuePtr()[p] = p + 1;
        ap.selfadjointView<Eigen::Upper>() = tags.selfadjointView<Eigen::Lower>().twistedBy(m_P);
        input_outer_.assign(ap.outerIndexPtr(), ap.outerIndexPtr() + size + 1);
        input_rows_.assign(ap.innerIndexPtr(), ap.innerIndexPtr() + ap.nonZeros());
        input_source_.resize(ap.nonZeros());
        for (int p = 0; p < ap.nonZeros(); ++p) input_source_[p] = static_cast<int>(ap.valuePtr()[p]) - 1;
        const int* lp = m_matrix.outerIndexPtr();
        int* li = m_matrix.innerIndexPtr();
        std::vector<int> count(size, 0), visited(size, -1), pattern(size);
        row_outer_.assign(size + 1, 0); operations_.clear();
        for (int k = 0; k < size; ++k) {
            int top = size; visited[k] = k;
            for (int p = input_outer_[k]; p < input_outer_[k + 1]; ++p) {
                int i = input_rows_[p], len = 0;
                if (i > k) continue;
                for (; visited[i] != k; i = m_parent[i]) { pattern[len++] = i; visited[i] = k; }
                while (len > 0) pattern[--top] = pattern[--len];
            }
            for (; top < size; ++top) {
                const int i = pattern[top], slot = lp[i] + count[i]++;
                operations_.push_back({i, lp[i], slot, slot, slot});
                li[slot] = k;
            }
            row_outer_[k + 1] = static_cast<int>(operations_.size());
        }
        // Every column is sorted by row. Its trailing contiguous run can be
        // vectorized even when earlier local blocks have gaps; keep all earlier
        // scatter updates and their order unchanged.
        std::vector<int> run_start(m_matrix.nonZeros());
        for (int i = 0; i < size; ++i) {
            int start = lp[i];
            for (int p = lp[i]; p < lp[i + 1]; ++p) {
                if (p > lp[i] && li[p] != li[p - 1] + 1) start = p;
                run_start[p] = start;
            }
        }
        for (auto& op : operations_) if (op.end > op.begin) {
            const int start = run_start[op.end - 1];
            if (op.end - start >= 4) op.vector_begin = start;
        }
        work_.resize(size);
        schedule_ready_ = true;
    }
};

} // namespace tinysdp::continuous::engine
