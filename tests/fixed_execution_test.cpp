#ifdef NDEBUG
#undef NDEBUG
#endif
#define EIGEN_RUNTIME_NO_MALLOC
#include <continuous/fixed_execution.hpp>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>

static bool forbid_new = false;
void* operator new(std::size_t n) {
    if(forbid_new) std::abort();
    if(void* p=std::malloc(n)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
using Gate=tinysdp::continuous::FixedExecutionGate<2,3,4>;
void require(bool condition,const char* message) { if(!condition) throw std::runtime_error(message); }
int main() {
    try {
        Gate gate;Gate::Limits limits;
        limits.velocity.setConstant(3);limits.acceleration.setConstant(3);
        Gate::Trajectory plan;Gate::Trajectory::Controls p;
        p << -2,-1,1,2, 1,1,1,1;
        require(plan.append(p,2),"fixture append failed");
        auto initial=plan.evaluate(0);
        Gate::State state{initial.position,initial.velocity};
        Gate::Sphere sphere{Eigen::Vector2d::Zero(),.3};
        Eigen::internal::set_is_malloc_allowed(false);forbid_new=true;
        const auto accepted=gate.select(0,state,&sphere,1,limits,.1,2000,&plan);
        const auto advanced=plan.evaluate(.2);
        state={advanced.position,advanced.velocity};
        const auto retained=gate.select(.2,state,&sphere,1,limits,.1,2000,&plan,false);
        // A state mismatch invalidates the old suffix; use a checked braking arc.
        state.position=Eigen::Vector2d(-1,2);state.velocity=Eigen::Vector2d(1,.3);
        const auto braking=gate.select(.3,state,&sphere,1,limits,.1,2000);
        const auto stopped=braking.trajectory.evaluate(braking.trajectory.duration());
        // An obstacle at the measured position invalidates every fallback.
        sphere.center=state.position;
        const auto failed=gate.select(.4,state,&sphere,1,limits,.1,2000);
        forbid_new=false;Eigen::internal::set_is_malloc_allowed(true);
        require(accepted.status==Gate::Status::kNewPlan,"new plan rejected");
        require(retained.status==Gate::Status::kRetainedSuffix,"late plan did not retain exact suffix");
        for(int i=0;i<=20;++i) {
            const double t=1.8*i/20;
            const auto a=plan.evaluate(.2+t),b=retained.trajectory.evaluate(t);
            require(a.valid && b.valid && (a.position-b.position).norm()<1e-12
                && (a.velocity-b.velocity).norm()<1e-12,"retained suffix changed original curve");
        }
        require(braking.status==Gate::Status::kBraking && stopped.valid && stopped.velocity.norm()<1e-12,
                "braking did not reach a validated stop");
        require(failed.status==Gate::Status::kNoSafePlan && failed.trajectory.size()==0,
                "unsafe fallback returned an executable trajectory");
        Gate budget_gate;
        const auto insufficient=budget_gate.select(0,{initial.position,initial.velocity},&sphere,1,limits,.1,1,&plan);
        require(insufficient.certificate_nodes<=1,"certificate work exceeded shared budget");
        sphere.radius=-1;
        require(!gate.select(.5,state,&sphere,1,limits,.1,1000).executable(),"invalid new world reused old obstacles");
        sphere.radius=.3;sphere.center=Eigen::Vector2d(10,10);
        require(!gate.select(.1,state,&sphere,1,limits,.1,1000).executable(),"time reversal reused a plan");
        std::cout<<"fixed_execution_test passed; gate_bytes="<<sizeof(Gate)<<" result_bytes="<<sizeof(Gate::Result)<<'\n';
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
