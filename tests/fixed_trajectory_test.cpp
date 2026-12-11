#ifdef NDEBUG
#undef NDEBUG
#endif
#define EIGEN_RUNTIME_NO_MALLOC
#include <continuous/fixed_trajectory.hpp>
#include <continuous/certification.hpp>
#include <cstdlib>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>

static bool forbid_new = false;
void* operator new(std::size_t n) {
    if (forbid_new) std::abort();
    if (void* p = std::malloc(n)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
namespace ct = tinysdp::continuous;
using Trajectory = ct::FixedCubicTrajectory<2, 3>;
using Checker = ct::FixedSphereChecker<2, 4, 20>;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
int main() {
    try {
        Trajectory t, shifted;
        Trajectory::Controls p;
        p << -2,-1,1,2, 0,2,2,0;
        require(t.append(p,2), "could not store cubic");
        const auto start=t.evaluate(0), end=t.evaluate(2);
        require(start.valid && (start.velocity-Eigen::Vector2d(1.5,3)).norm()<1e-12,
                "cubic initial derivative incorrect");
        require(end.valid && (end.velocity-Eigen::Vector2d(1.5,-3)).norm()<1e-12,
                "cubic terminal derivative incorrect");
        require(!t.evaluate(-.1).valid && !t.evaluate(2.1).valid, "out of horizon sample accepted");
        require(t.shifted_guess(.2, shifted), "shift failed");
        require((shifted.evaluate(0).position-t.evaluate(.2).position).norm()<1e-12
            && (shifted.evaluate(0).velocity-t.evaluate(.2).velocity).norm()<1e-12,
            "shift does not match advanced state");
        require(!t.shifted_guess(.2,t), "aliased shift accepted");
        Checker checker;
        Checker::Sphere sphere{Eigen::Vector2d::Zero(), .5};
        require(checker.set_spheres(&sphere,1), "invalid obstacle configuration");
        require(checker.check(t,.05,2000).status==Checker::Status::kSafe,
                "clear curved trajectory not certified");
        require(checker.check(t,.05,1).status==Checker::Status::kUnresolved,
                "insufficient certificate budget was accepted");
        Trajectory collision;
        p.row(1).setZero(); collision.append(p,2);
        require(checker.check(collision,.05,2000).status!=Checker::Status::kSafe,
                "collision between endpoints was certified");
        // A tiny input piece and a tiny retained remainder must both disappear.
        Trajectory tiny, cleaned;
        require(tiny.append(p, 5e-10) && tiny.append(p, .4), "tiny fixture failed");
        require(tiny.suffix(0, cleaned) && cleaned.size() == 1
            && cleaned.segment_duration(0) == .4, "tiny input piece retained");
        Trajectory almost; require(almost.append(p, .4), "near-boundary fixture failed");
        require(!almost.suffix(.4 - 5e-10, cleaned), "tiny terminal remainder retained");
        require(!almost.suffix(.4, cleaned) && !almost.suffix(.5, cleaned), "exhausted suffix accepted");
        require(!almost.suffix(-.1, cleaned) && !almost.suffix(0, almost), "invalid suffix accepted");
        require(!almost.suffix(std::numeric_limits<double>::quiet_NaN(), cleaned), "NaN suffix accepted");
        // Away from a knot the old arithmetic and the exact cubic restriction agree.
        require(t.suffix(.17, cleaned), "interior suffix failed");
        for (double x : {0., .1, .9, 1.8}) {
            const auto aa = cleaned.evaluate(x), bb = t.evaluate(x + .17);
            require(aa.valid && bb.valid && (aa.position - bb.position).norm() < 1e-12
                && (aa.velocity - bb.velocity).norm() < 1e-12, "interior suffix changed cubic");
        }
        // Guard both C++ allocations and Eigen's internal allocation path.
        Eigen::internal::set_is_malloc_allowed(false); forbid_new=true;
        const bool shift_ok=t.shifted_guess(.1,shifted);
        const bool suffix_ok=t.suffix(.1,cleaned);
        const auto sample=shifted.evaluate(.5);
        const auto checked=checker.check(t,.05,2000);
        forbid_new=false; Eigen::internal::set_is_malloc_allowed(true);
        require(shift_ok && suffix_ok && sample.valid && checked.status==Checker::Status::kSafe,
                "allocation-free path failed");
        // Compare every positive result with an independent stationary-root
        // implementation, including unsafe curves and near-boundary cases.
        std::mt19937 generator(20260922);
        std::uniform_real_distribution<double> random(-2,2);
        int safe=0;
        for(int trial=0;trial<250;++trial) {
            for(int j=0;j<4;++j) for(int i=0;i<2;++i) p(i,j)=random(generator);
            Trajectory candidate; candidate.append(p,1);
            const auto bounded=checker.check(candidate,.05,2000);
            if(bounded.status!=Checker::Status::kSafe) continue;
            ++safe;
            ct::PolynomialPlanningProblem problem;
            problem.dimension=2; problem.start=p.col(0);problem.goal=p.col(3);
            problem.segment_durations={1};problem.safety_margin=.05;
            problem.add_sphere(Eigen::Vector2d::Zero(),.5);
            const auto independent=ct::certify_sphere_avoidance(problem,p,true);
            require(independent.status==ct::PhysicalStatus::kCertified,
                    "subdivision falsely certified a random curve");
            require(bounded.clearance_lower_bound<=independent.minimum_clearance+1e-12,
                    "subdivision clearance bound is not conservative");
        }
        require(safe>20,"random comparison exercised too few safe curves");
        std::cout << "fixed trajectory/checker passed; safe comparisons=" << safe
                  << " trajectory_bytes=" << sizeof(Trajectory)
                  << " checker_bytes=" << sizeof(Checker) << '\n';
        return 0;
    } catch(const std::exception& error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
