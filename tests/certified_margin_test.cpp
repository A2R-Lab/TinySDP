// Tests for include/continuous/certified_margin.hpp (Theorems 1-3).
//  1. Soundness: the certified bound never exceeds the true minimum of g on
//     dense samples, with no Gram, with random (arbitrary) Grams, and with
//     deliberately indefinite Grams (the validation must absorb them).
//  2. Tightness: with subdivision the bound approaches the sampled minimum.
//  3. Transport identity: h restricted to [a, b] equals the transported
//     certificate exactly (to rounding), and the transported Grams are PSD.
//  4. No residual amplification: min coefficient of (g - h) on [a, b] is at
//     least the min coefficient on [0, 1].
//  5. Theorem 2: every perturbation with norm <= rho_max stays outside R.
//  6. Full API (moving spheres, several segments, nonzero start time, the slack
//     path) at degrees 3, 5, 7: mu and rho_max never exceed the sampled truth.
//  7. Non-finite inputs are never certified (Theorem 1 API and embedded checker);
//     a non-finite Gram matrix is ignored rather than trusted.
#include <continuous/certified_margin.hpp>
#include <tinysdp_ct_embedded/checker.hpp>

#include <cstdio>
#include <random>

namespace ct = tinysdp::continuous;
using namespace tinysdp::continuous::cert;
using CMat = ct::Matrix;
using CVec = ct::Vector;
using ct::bernstein_product_coefficients;
using ct::bernstein_interval_multiplier_coefficients;

static double eval_bernstein(const CVec& c, double s) {
    const int n = static_cast<int>(c.size()) - 1;
    double v = 0;
    for (int k = 0; k <= n; ++k) v += c(k) * binom(n, k) * std::pow(s, k) * std::pow(1 - s, n - k);
    return v;
}
static double g_at(const CMat& rel, double R, double s) {
    const int d = static_cast<int>(rel.cols()) - 1;
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    for (int k = 0; k <= d; ++k) p += rel.col(k) * binom(d, k) * std::pow(s, k) * std::pow(1 - s, d - k);
    return p.squaredNorm() - R * R;
}
static CMat random_psd(std::mt19937_64& rng, int n, double scale) {
    std::normal_distribution<double> N(0, 1);
    CMat A(n, n); for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) A(i, j) = N(rng);
    return scale * A * A.transpose() / n;
}

int main() {
    std::mt19937_64 rng(1);
    std::normal_distribution<double> N(0, 1);
    std::uniform_real_distribution<double> U(0, 1);
    int failures = 0;
    double worst_gap = 0, sum_gap = 0; int count = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        const int d = 3;
        CMat rel(3, d + 1);
        for (int k = 0; k <= d; ++k) rel.col(k) = Eigen::Vector3d(N(rng), N(rng), N(rng)) * (0.3 + 2 * U(rng));
        const double R = 0.2 + U(rng);
        double true_min = 1e300;
        for (int i = 0; i <= 4000; ++i) true_min = std::min(true_min, g_at(rel, R, i / 4000.0));
        // 1. soundness: none, random PSD, indefinite
        CMat Q0 = random_psd(rng, d + 1, U(rng)), Q1 = random_psd(rng, d, U(rng));
        CMat Q0bad = Q0 - 0.5 * CMat::Identity(d + 1, d + 1), Q1bad = Q1 - 0.5 * CMat::Identity(d, d);
        const Bound b0 = pair_bound(rel, R, nullptr, nullptr, 0), b8 = pair_bound(rel, R, nullptr, nullptr, 10);
        const Bound bq = pair_bound(rel, R, &Q0, &Q1, 6), bbad = pair_bound(rel, R, &Q0bad, &Q1bad, 6);
        for (double mu : {b0.mu, b8.mu, bq.mu, bbad.mu})
            if (mu > true_min + 1e-9) { ++failures; std::printf("UNSOUND trial %d mu %.12g > min %.12g\n", trial, mu, true_min); }
        // 2. tightness of the subdivided bound
        const double gap = true_min - b8.mu; worst_gap = std::max(worst_gap, gap); sum_gap += gap; ++count;
        // 4. no amplification on a sub-interval
        const Coefficients g = clearance_coefficients(rel, R);
        const Coefficients h = sos_coefficients(sos_factor(Q0), sos_factor(Q1), d);
        const CVec diff = g.value - h.value;
        double a = U(rng), bb = U(rng); if (a > bb) std::swap(a, bb);
        const CMat T = restriction_matrix(2 * d, a, bb);
        const CVec sub = T.transpose() * diff;   // coefficients of (g - h) on [a, b]
        if (sub.minCoeff() < diff.minCoeff() - 1e-10 * (1 + diff.cwiseAbs().maxCoeff())) { ++failures; std::printf("AMPLIFIED trial %d\n", trial); }
        // 3. transport identity and PSD
        CMat Q0t, Q1t; transport(Q0, Q1, a, bb, Q0t, Q1t);
        const CVec ht = bernstein_product_coefficients(Q0t, d) + bernstein_interval_multiplier_coefficients(Q1t, d);
        const CVec hr = T.transpose() * (bernstein_product_coefficients(Q0, d) + bernstein_interval_multiplier_coefficients(Q1, d));
        if ((ht - hr).cwiseAbs().maxCoeff() > 1e-10 * (1 + hr.cwiseAbs().maxCoeff())) { ++failures; std::printf("TRANSPORT trial %d err %.3g\n", trial, (ht - hr).cwiseAbs().maxCoeff()); }
        Eigen::SelfAdjointEigenSolver<CMat> e0(Q0t), e1(Q1t);
        if (e0.eigenvalues().minCoeff() < -1e-12 || e1.eigenvalues().minCoeff() < -1e-12) { ++failures; std::printf("NOT PSD trial %d\n", trial); }
        // spot check the transported polynomial against direct evaluation
        for (double tau : {0.0, 0.3, 0.77, 1.0})
            if (std::abs(eval_bernstein(ht, tau) - eval_bernstein(bernstein_product_coefficients(Q0, d) + bernstein_interval_multiplier_coefficients(Q1, d), a + (bb - a) * tau)) > 1e-9) { ++failures; std::printf("EVAL trial %d\n", trial); break; }
        // 5. Theorem 2
        if (b8.mu > 0) {
            const double rho = std::sqrt(R * R + b8.mu) - R;
            for (int i = 0; i <= 200; ++i) {
                const double s = i / 200.0;
                Eigen::Vector3d p = Eigen::Vector3d::Zero();
                for (int k = 0; k <= d; ++k) p += rel.col(k) * binom(d, k) * std::pow(s, k) * std::pow(1 - s, d - k);
                // worst perturbation: straight toward the sphere center
                const Eigen::Vector3d worst = p - rho * p.normalized();
                if (worst.norm() < R - 1e-9) { ++failures; std::printf("THM2 trial %d\n", trial); break; }
            }
        }
    }
    // 6. full API soundness with moving spheres, several segments, degrees 3, 5, 7
    for (int trial = 0; trial < 600; ++trial) {
        const int d = 3 + 2 * (trial % 3), segs = 1 + trial % 4;
        std::vector<CMat> P; std::vector<double> h;
        for (int i = 0; i < segs; ++i) {
            CMat c(3, d + 1);
            for (int k = 0; k <= d; ++k) c.col(k) = Eigen::Vector3d(N(rng), N(rng), N(rng)) * (0.5 + 2 * U(rng));
            P.push_back(c); h.push_back(0.1 + U(rng));
        }
        const double t0 = 5 * (U(rng) - 0.5);
        std::vector<Sphere> spheres;
        for (int o = 0; o < 3; ++o) spheres.push_back({Eigen::Vector3d(N(rng), N(rng), N(rng)), Eigen::Vector3d(N(rng), N(rng), N(rng)), 0.1 + 0.5 * U(rng)});
        const auto m = certified_margin(P, h, t0, spheres);
        double true_mu = 1e300, true_rho = 1e300, t = t0;
        for (int i = 0; i < segs; ++i) {
            for (int j = 0; j <= 2000; ++j) {
                const double s = j / 2000.0;
                Eigen::Vector3d p = Eigen::Vector3d::Zero();
                for (int k = 0; k <= d; ++k) p += P[i].col(k) * binom(d, k) * std::pow(s, k) * std::pow(1 - s, d - k);
                for (const auto& sp : spheres) {
                    const double dist = (p - sp.center - (t + s * h[i]) * sp.velocity).norm();
                    true_mu = std::min(true_mu, dist * dist - sp.radius * sp.radius);
                    true_rho = std::min(true_rho, dist - sp.radius);
                }
            }
            t += h[i];
        }
        if (m.mu > true_mu + 1e-9 || m.rho_max > true_rho + 1e-9) { ++failures; std::printf("API UNSOUND trial %d d %d mu %.9g/%.9g rho %.9g/%.9g\n", trial, d, m.mu, true_mu, m.rho_max, true_rho); }
    }
    // 7. non-finite inputs
    {
        const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
        CMat c(3, 4); c << 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0;
        const std::vector<Sphere> sp{{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 0.5}};
        if (!certified_margin({c}, {1.0}, 0, sp).certified(0.1)) { ++failures; std::printf("finite baseline not certified\n"); }
        const auto expect_reject = [&](const char* what, const Margin& m) {
            if (m.certified(0) || !(m.mu == -inf)) { ++failures; std::printf("NONFINITE accepted: %s\n", what); }
        };
        for (double bad : {nan, inf, -inf}) {
            CMat cb = c; cb(1, 2) = bad;
            expect_reject("control point", certified_margin({cb}, {1.0}, 0, sp));
            expect_reject("duration", certified_margin({c}, {bad}, 0, sp));
            expect_reject("start time", certified_margin({c}, {1.0}, bad, sp));
            auto s2 = sp; s2[0].radius = bad; expect_reject("radius", certified_margin({c}, {1.0}, 0, s2));
            s2 = sp; s2[0].center(2) = bad; expect_reject("center", certified_margin({c}, {1.0}, 0, s2));
            s2 = sp; s2[0].velocity(0) = bad; expect_reject("velocity", certified_margin({c}, {1.0}, 0, s2));
        }
        expect_reject("negative duration", certified_margin({c}, {-1.0}, 0, sp));
        if (certified_margin({c}, {1.0}, 0, sp).certified(nan)) { ++failures; std::printf("NaN requirement accepted\n"); }
        // a NaN Gram is ignored: the h = 0 bound is still reported
        const GramLookup nan_gram = [&](int, int, CMat& Q0, CMat& Q1) { Q0 = CMat::Constant(4, 4, nan); Q1 = CMat::Constant(3, 3, nan); return true; };
        const auto mg = certified_margin({c}, {1.0}, 0, sp, nan_gram), m0 = certified_margin({c}, {1.0}, 0, sp);
        if (!(mg.mu == m0.mu)) { ++failures; std::printf("NaN Gram changed the bound\n"); }
        // embedded checker
        tinysdp_ct_embedded::Checker<double, 3> checker;
        tinysdp_ct_embedded::Checker<double, 3>::Sphere es{{0, 0, 0}, {0, 0, 0}, 0.5};
        double ctrl[12] = {2, 0, 0, 2, 0, 0, 3, 0, 0, 3, 0, 0};
        using St = tinysdp_ct_embedded::Checker<double, 3>::Status;
        if (checker.check(ctrl, 1, 1.0, &es, 1, 0.1, 10000).status != St::kSafe) { ++failures; std::printf("embedded baseline not safe\n"); }
        for (double bad : {nan, inf}) {
            double cb[12]; std::copy(ctrl, ctrl + 12, cb); cb[4] = bad;
            if (checker.check(cb, 1, 1.0, &es, 1, 0.1, 10000).status == St::kSafe) { ++failures; std::printf("embedded NONFINITE control accepted\n"); }
            auto e2 = es; e2.radius = bad;
            if (checker.check(ctrl, 1, 1.0, &e2, 1, 0.1, 10000).status == St::kSafe) { ++failures; std::printf("embedded NONFINITE radius accepted\n"); }
            e2 = es; e2.velocity[1] = bad;
            if (checker.check(ctrl, 1, 1.0, &e2, 1, 0.1, 10000).status == St::kSafe) { ++failures; std::printf("embedded NONFINITE velocity accepted\n"); }
            if (checker.check(ctrl, 1, 1.0, &es, 1, 0.1, 10000, bad).status == St::kSafe) { ++failures; std::printf("embedded NONFINITE start accepted\n"); }
        }
    }
    std::printf("certified_margin_test: %d failures; subdivided bound gap to sampled min: mean %.2e, worst %.2e\n", failures, sum_gap / count, worst_gap);
    return failures == 0 ? 0 : 1;
}
