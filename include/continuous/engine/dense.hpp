#pragma once

// Small dense kernels on flat column-major arrays. No allocation, no Eigen,
// templated on the scalar so the same code runs in double on the host and in
// float on a microcontroller.

#include <cmath>

namespace tinysdp::continuous::engine {

// In-place lower Cholesky of an n x n SPD matrix; the upper triangle is
// ignored. Returns false if a pivot is not positive.
template<class S>
bool cholesky_factor(S* a, int n) {
    for (int j = 0; j < n; ++j) {
        S d = a[j + j * n];
        for (int k = 0; k < j; ++k) d -= a[j + k * n] * a[j + k * n];
        if (!(d > S(0))) return false;
        d = std::sqrt(d);
        a[j + j * n] = d;
        const S inverse = S(1) / d;
        for (int i = j + 1; i < n; ++i) {
            S v = a[i + j * n];
            for (int k = 0; k < j; ++k) v -= a[i + k * n] * a[j + k * n];
            a[i + j * n] = v * inverse;
        }
    }
    return true;
}

// Solve (L L^T) x = b in place, with L from cholesky_factor.
template<class S>
void cholesky_solve(const S* l, int n, S* x) {
    for (int i = 0; i < n; ++i) {
        S v = x[i];
        for (int k = 0; k < i; ++k) v -= l[i + k * n] * x[k];
        x[i] = v / l[i + i * n];
    }
    for (int i = n - 1; i >= 0; --i) {
        S v = x[i];
        for (int k = i + 1; k < n; ++k) v -= l[k + i * n] * x[k];
        x[i] = v / l[i + i * n];
    }
}

}  // namespace tinysdp::continuous::engine
