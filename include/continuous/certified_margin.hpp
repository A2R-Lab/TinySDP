#pragma once

// Rigorous continuous-time clearance certificates for Bernstein trajectories
// against (moving) spheres, with finite-precision error accounted for.
//
// Theorem 1 (finite-tolerance certificate). On one segment let
//   g(s) = ||q(s) - c(s)||^2 - R^2,  s in [0, 1]   (degree 2d),
//   h(s) = b_d(s)^T Q0 b_d(s) + s(1-s) b_{d-1}(s)^T Q1 b_{d-1}(s),  Q0, Q1 >= 0,
// and write g - h = sum_k c_k B_k^{2d}. Since B_k >= 0 and sum_k B_k = 1,
//   g(s) >= h(s) + min_k c_k >= min_k c_k   for all s in [0, 1].
// So mu = min_k c_k is a certified lower bound on g, whatever the solver's
// accuracy: an approximate optimizer still yields a rigorous certificate.
// (h = 0 is allowed: then mu is the plain Bernstein bound.)
//
// Implementation, so the bound is rigorous in floating point:
//  - The solver's Gram matrices are replaced by exactly-SOS factors: Q = L L^T
//    with L = V sqrt(max(Lambda, 0)). h = sum_j (l_j^T b)^2 is then SOS for the
//    floating-point L itself; the clamping error goes into the residual.
//  - Every Bernstein coefficient is computed with a forward error bound
//    gamma_k * (the same coefficient of |.| data), gamma_k = k u / (1 - k u).
//  - Optional refinement: de Casteljau midpoint subdivision of the residual;
//    child coefficients are convex combinations, so the bound only tightens.
//    Each level adds its rounding error to the bound.
//
// Theorem 2 (robust execution). If g >= mu on the segment, then
// ||q(t) - c(t)|| >= sqrt(R^2 + mu); an actual relative position within rho of
// the nominal one stays outside the sphere iff mu >= 2 R rho + rho^2, i.e.
//   rho <= rho_max = sqrt(R^2 + mu) - R.
//
// Theorem 3 (certificate transport). For [a, b] in [0, 1] and s = a + (b-a) tau,
//   s(1-s) = a(1-a)(1-tau)^2 + b(1-b) tau^2 + (a+b-2ab) tau(1-tau),
// so h(a + (b-a)tau) = h~(tau) with Gram matrices
//   Q0~ = T0^T Q0 T0 + a(1-a) A0^T Q1b A0 + b(1-b) A1^T Q1b A1,
//   Q1~ = (a + b - 2ab) Q1b,   Q1b = T1^T Q1 T1,
// both PSD by construction (T = restriction matrix of the Bernstein basis,
// A0 / A1 = multiplication by (1-tau) / tau from degree d-1 to d). The residual
// restricts by convex combinations, so its minimum does not decrease: the
// retained tail of a certified plan is certified with no new SDP.
//
// Scope of the floating-point guarantee: IEEE-754 binary64, round to nearest,
// no fast-math. Any non-finite input (control point, duration, start time,
// sphere data) yields mu = rho_max = -inf, i.e. "not certified"; a non-finite
// Gram matrix is ignored (h = 0). The reported mu is
// max(mu(h = 0), mu(h = SOS)), each a valid bound, so the maximum is one too.

#include <continuous/sos.hpp>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#ifdef __FAST_MATH__
#error "certified_margin.hpp relies on IEEE-754 semantics; do not compile with -ffast-math"
#endif
static_assert(std::numeric_limits<double>::is_iec559, "certified_margin.hpp requires IEEE-754 doubles");

namespace tinysdp::continuous::cert {

constexpr double kUnitRoundoff = 1.1102230246251565e-16;  // 2^-53, round to nearest
inline double gamma(int k) { const double ku = k * kUnitRoundoff; return ku / (1.0 - ku); }
// One-ulp step towards -inf: turns a round-to-nearest result into a lower bound.
inline double down(double x) { return std::nextafter(x, -std::numeric_limits<double>::infinity()); }
inline double up(double x) { return std::nextafter(x, std::numeric_limits<double>::infinity()); }

inline double binom(int n, int k) {
    double r = 1;
    for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
    return r;
}

// Bernstein coefficients with a per-coefficient absolute error bound.
struct Coefficients { Vector value, error; };

// g(s) = ||r(s)||^2 - R^2 for a relative curve with control points rel (dim x (d+1)).
// slack (same shape, optional): elementwise bound on the error already present in rel
// (e.g. from forming P - c in floating point, which scales with |P| + |c|, not |rel|).
inline Coefficients clearance_coefficients(const Matrix& rel, double R, const Matrix* slack = nullptr) {
    const int d = static_cast<int>(rel.cols()) - 1, dim = static_cast<int>(rel.rows());
    const Matrix M = rel.transpose() * rel;
    const Matrix Mabs = rel.cwiseAbs().transpose() * rel.cwiseAbs();
    Coefficients out;
    out.value = bernstein_product_coefficients(M, d) - Vector::Constant(2 * d + 1, R * R);
    // Rounding in r (one subtraction per entry), the dot products (dim terms), the
    // weighted sums (<= d+1 terms), R^2, and the Bernstein weights C(d,i)C(d,j)/C(2d,i+j):
    // binomial() takes <= 2 roundings per factor, so each weight is within gamma(4d+2).
    out.error = gamma(dim + 5 * d + 12) * bernstein_product_coefficients(Mabs, d) + Vector::Constant(2 * d + 1, 2 * kUnitRoundoff * R * R);
    if (slack) {
        // True rel = rel + E with |E| <= slack: |(rel+E)^T(rel+E) - rel^T rel| <= |rel|^T S + S^T |rel| + S^T S (entrywise).
        const Matrix& S = *slack;
        const Matrix dM = rel.cwiseAbs().transpose() * S + S.transpose() * rel.cwiseAbs() + S.transpose() * S;
        out.error += (1 + gamma(dim + 5 * d + 12)) * bernstein_product_coefficients(dM, d);
    }
    return out;
}

// Exactly-SOS factor of a symmetric matrix: L = V sqrt(max(Lambda, 0)).
inline Matrix sos_factor(const Matrix& Q) {
    Eigen::SelfAdjointEigenSolver<Matrix> eig(0.5 * (Q + Q.transpose()));
    return eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
}

// h(s) = sum_j (l0_j^T b_d)^2 + s(1-s) sum_j (l1_j^T b_{d-1})^2 from factors L0, L1.
inline Coefficients sos_coefficients(const Matrix& L0, const Matrix& L1, int d) {
    const Matrix Q0 = L0 * L0.transpose(), Q1 = L1 * L1.transpose();
    const Matrix A0 = L0.cwiseAbs() * L0.cwiseAbs().transpose(), A1 = L1.cwiseAbs() * L1.cwiseAbs().transpose();
    Coefficients out;
    out.value = bernstein_product_coefficients(Q0, d) + bernstein_interval_multiplier_coefficients(Q1, d);
    // Same accounting as clearance_coefficients plus the two roundings of the s(1-s) multiplier.
    out.error = gamma(static_cast<int>(L0.cols()) + 5 * d + 14) * (bernstein_product_coefficients(A0, d) + bernstein_interval_multiplier_coefficients(A1, d));
    return out;
}

// Lower bound of sum_k c_k B_k on [0, 1], coefficients known to +- err (scalar).
// Midpoint de Casteljau subdivision while it can still tighten the bound.
struct Bound { double mu = std::numeric_limits<double>::infinity(); int leaves = 0; };
inline void subdivide_bound(const Vector& c, double err, int depth, Bound& out) {
    if (!c.allFinite() || !std::isfinite(err)) { out.mu = -std::numeric_limits<double>::infinity(); ++out.leaves; return; }
    const double lo = down(c.minCoeff() - err);
    const double endpoint = std::min(c(0), c(c.size() - 1)) - err;  // exact values at s = 0, 1 (up to err)
    if (depth == 0 || lo >= endpoint - 1e-15 * (1 + std::abs(endpoint))) {
        out.mu = std::min(out.mu, lo); ++out.leaves; return;
    }
    const int n = static_cast<int>(c.size()) - 1;
    Vector tri = c, left(n + 1), right(n + 1);
    left(0) = tri(0); right(n) = tri(n);
    for (int level = 1; level <= n; ++level) {
        for (int i = 0; i <= n - level; ++i) tri(i) = 0.5 * (tri(i) + tri(i + 1));
        left(level) = tri(0); right(n - level) = tri(n - level);
    }
    const double child_err = up((err + n * kUnitRoundoff * c.cwiseAbs().maxCoeff()) * (1 + 4 * kUnitRoundoff));
    // Both the parent bound lo and the children's bound are valid; keep the larger, so
    // refinement never loosens the result even after the children's rounding is added.
    Bound children;
    subdivide_bound(left, child_err, depth - 1, children);
    subdivide_bound(right, child_err, depth - 1, children);
    out.leaves += children.leaves;
    const double best = children.mu > lo ? children.mu : lo;   // children.mu is never NaN (finite inputs checked above)
    if (best < out.mu) out.mu = best;
}

// Theorem 1 for one (segment, sphere) pair. Q0 / Q1 may be null (h = 0).
inline Bound pair_bound(const Matrix& rel, double R, const Matrix* Q0, const Matrix* Q1, int max_depth = 8, const Matrix* slack = nullptr) {
    const int d = static_cast<int>(rel.cols()) - 1;
    const Coefficients g = clearance_coefficients(rel, R, slack);
    Bound best;
    subdivide_bound(g.value, up(g.error.maxCoeff() * (1 + 4 * kUnitRoundoff)), max_depth, best);  // h = 0: plain Bernstein bound
    if (Q0 && Q1 && Q0->rows() == d + 1 && Q1->rows() == d && Q0->allFinite() && Q1->allFinite()) {
        const Coefficients h = sos_coefficients(sos_factor(*Q0), sos_factor(*Q1), d);
        const Vector r = g.value - h.value;
        // g - h rounds once per coefficient; the error sums round too (inflated by 1 + 4u).
        const double err = up(((g.error + h.error).maxCoeff() + kUnitRoundoff * r.cwiseAbs().maxCoeff()) * (1 + 4 * kUnitRoundoff));
        Bound with_sos;
        subdivide_bound(r, err, max_depth, with_sos);
        if (with_sos.mu > best.mu) best = with_sos;
    }
    return best;
}

// A trajectory and the spheres it must avoid, in physical units.
struct Sphere { Eigen::Vector3d center, velocity; double radius; };   // center at t = 0
// Optional Gram lookup: (segment, sphere) -> (Q0, Q1) in physical units; false if none.
using GramLookup = std::function<bool(int, int, Matrix&, Matrix&)>;

struct Margin {
    double mu = std::numeric_limits<double>::infinity();       // min over pairs of the certified g lower bound (m^2)
    double rho_max = std::numeric_limits<double>::infinity();  // min over pairs of sqrt(R^2 + mu) - R (m)
    int segment = -1, sphere = -1, leaves = 0;
    bool certified(double rho_required = 0) const {
        return std::isfinite(rho_required) && mu > 0 && rho_max >= rho_required;   // false on any NaN
    }
};

// segments[i]: 3 x (d+1) control points of segment i; durations[i]; t0: time of s = 0 of segment 0.
inline Margin certified_margin(const std::vector<Matrix>& segments, const std::vector<double>& durations, double t0,
                               const std::vector<Sphere>& spheres, const GramLookup& grams = nullptr, int max_depth = 8) {
    Margin out;
    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    // Reject non-finite or malformed inputs outright: NaN comparisons are false and
    // std::min may silently drop a NaN, so nothing downstream may see one.
    bool valid = std::isfinite(t0) && durations.size() == segments.size();
    for (std::size_t i = 0; valid && i < segments.size(); ++i)
        valid = segments[i].allFinite() && segments[i].cols() >= 2 && std::isfinite(durations[i]) && durations[i] > 0;
    for (const auto& sp : spheres)
        valid = valid && sp.center.allFinite() && sp.velocity.allFinite() && std::isfinite(sp.radius) && sp.radius >= 0;
    if (!valid) { out.mu = out.rho_max = kNegInf; return out; }
    double t = t0, t_abs = std::abs(t0);   // t_abs = |t0| + sum |durations| so far (bounds the time rounding)
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const Matrix& P = segments[i];
        const int d = static_cast<int>(P.cols()) - 1;
        for (std::size_t o = 0; o < spheres.size(); ++o) {
            const Sphere& sp = spheres[o];
            Matrix rel = P, slack = Matrix::Zero(P.rows(), P.cols());
            // A linear center is a degree-d Bernstein curve with control points at times t + (k/d) h.
            // tk carries i accumulated additions plus 3 operations: |tk - exact| <= gamma(i + 3) (|t0| + sum h);
            // t * v, c + t v and P - c then add 8 u (|P| + |c| + |tk v|) per entry.
            const double time_err = gamma(static_cast<int>(i) + 3) * (t_abs + durations[i]);
            for (int k = 0; k <= d; ++k) {
                const double tk = t + durations[i] * k / d;
                rel.col(k) -= sp.center + tk * sp.velocity;
                slack.col(k) = (1 + gamma(4)) * (8 * kUnitRoundoff * (P.col(k).cwiseAbs() + sp.center.cwiseAbs() + std::abs(tk) * sp.velocity.cwiseAbs())
                                                 + time_err * sp.velocity.cwiseAbs());
            }
            Matrix Q0, Q1;
            const bool have = grams && grams(static_cast<int>(i), static_cast<int>(o), Q0, Q1);
            const Bound b = pair_bound(rel, sp.radius, have ? &Q0 : nullptr, have ? &Q1 : nullptr, max_depth, &slack);
            out.leaves += b.leaves;
            const double R = sp.radius;
            // rho = sqrt(R^2 + mu) - R = mu / (sqrt(R^2 + mu) + R): the quotient form has no cancellation,
            // and its <= 5 roundings are absorbed by scaling with 1 - gamma(6) and one ulp down.
            double rho;
            if (std::isnan(b.mu)) rho = kNegInf;
            else if (std::isinf(b.mu)) rho = b.mu;
            else if (b.mu > 0) rho = R > 0 ? down(b.mu / (std::sqrt(R * R + b.mu) + R) * (1 - gamma(6))) : down(std::sqrt(b.mu) * (1 - gamma(2)));
            else rho = b.mu < -R * R ? -R : std::sqrt(R * R + b.mu) - R;   // mu <= 0 is never certified; rho is diagnostic only
            const double mu = std::isnan(b.mu) ? kNegInf : b.mu;
            if (!(mu >= out.mu)) { out.mu = mu; out.segment = static_cast<int>(i); out.sphere = static_cast<int>(o); }
            if (!(rho >= out.rho_max)) out.rho_max = rho;
        }
        t += durations[i]; t_abs += durations[i];
    }
    return out;
}

// ---------------------------------------------------------------- Theorem 3
// Restriction matrix: B_i^d(a + (b-a) tau) = sum_k T(i, k) B_k^d(tau).
inline Matrix restriction_matrix(int d, double a, double b) {
    Matrix T = Matrix::Zero(d + 1, d + 1);
    for (int i = 0; i <= d; ++i) {
        // Coefficients of B_i^d on [a, b]: blossom values; computed by two de Casteljau splits.
        Vector c = Vector::Zero(d + 1); c(i) = 1;
        const auto split = [&](const Vector& v, double s, bool keep_right) {
            Vector tri = v, left(d + 1), right(d + 1);
            left(0) = tri(0); right(d) = tri(d);
            for (int level = 1; level <= d; ++level) {
                for (int j = 0; j <= d - level; ++j) tri(j) = (1 - s) * tri(j) + s * tri(j + 1);
                left(level) = tri(0); right(d - level) = tri(d - level);
            }
            return keep_right ? right : left;
        };
        Vector on_0b = split(c, b, false);                          // [0, b]
        Vector on_ab = b > 0 ? split(on_0b, a / b, true) : on_0b;   // [a, b] inside [0, b]
        T.row(i) = on_ab.transpose();
    }
    return T;
}

// (1 - tau) b_{d-1}(tau) = A0 b_d(tau),  tau b_{d-1}(tau) = A1 b_d(tau).
inline Matrix multiply_one_minus(int d) { Matrix A = Matrix::Zero(d, d + 1); for (int i = 0; i < d; ++i) A(i, i) = double(d - i) / d; return A; }
inline Matrix multiply_tau(int d) { Matrix A = Matrix::Zero(d, d + 1); for (int i = 0; i < d; ++i) A(i, i + 1) = double(i + 1) / d; return A; }

// Gram matrices of h restricted to [a, b], reparameterized to [0, 1] (both PSD).
inline void transport(const Matrix& Q0, const Matrix& Q1, double a, double b, Matrix& Q0t, Matrix& Q1t) {
    const int d = static_cast<int>(Q0.rows()) - 1;
    const Matrix T0 = restriction_matrix(d, a, b), T1 = restriction_matrix(d - 1, a, b);
    const Matrix Q1b = T1.transpose() * Q1 * T1;
    const Matrix A0 = multiply_one_minus(d), A1 = multiply_tau(d);
    Q0t = T0.transpose() * Q0 * T0 + a * (1 - a) * A0.transpose() * Q1b * A0 + b * (1 - b) * A1.transpose() * Q1b * A1;
    Q1t = (a + b - 2 * a * b) * Q1b;
}

}  // namespace tinysdp::continuous::cert
