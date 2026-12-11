#include <continuous/engine/ipm.hpp>
#include <iostream>
#include <stdexcept>
using namespace tinysdp::continuous::engine;
static void require(bool yes,const char* why){if(!yes)throw std::runtime_error(why);}
static Model<double> bounded(int n) {
    Model<double> m;m.num_variables=n;m.objective.assign(n,1.);m.num_equalities=1;m.aeq_entries={{0,0,1.},{0,1,1.}};m.beq={.5};
    for(int v=0;v<n;++v)for(int sign:{1,-1}){int begin=m.entries.size();m.entries.push_back({v,0,double(sign)});m.cones.push_back({1,begin,begin+1});m.constants.push_back(sign==1?0.:1.);}
    return m;
}
int main(){
    for(int n:{10,100}) {
        const auto m=bounded(n);Ipm native,arrow;IpmSettings settings;settings.arrow=true;
        std::vector<Eigen::VectorXd>a,b;
        native.setup(m);arrow.setup(m,settings);
        native.set_iteration_callback([&](const Eigen::VectorXd& x,const IpmInfo&,bool){a.push_back(x);return false;});
        arrow.set_iteration_callback([&](const Eigen::VectorXd& x,const IpmInfo&,bool){b.push_back(x);return false;});
        const auto x=native.solve(),y=arrow.solve();
        require(x.status==y.status && x.iterations==y.iterations && a.size()==b.size(),"fallback statuses differ");
        require((native.x()-arrow.x()).cwiseAbs().maxCoeff()==0.,"fallback final differs");
        for(std::size_t i=0;i<a.size();++i)require((a[i]-b[i]).cwiseAbs().maxCoeff()==0.,"fallback iterate differs");
        require(arrow.arrow_factorizations_==0,"unexpected arrow use");
        if(n==10)require(arrow.arrow_dense_factors_>0 && arrow.arrow_fallbacks_==0,"dense path not retained");
        else require(arrow.arrow_fallbacks_>0 && arrow.arrow_fallback_reasons_["unsupported_core"]==arrow.arrow_fallbacks_,"unsupported core not recorded");
        std::cout<<"{\"n\":"<<n<<",\"callbacks\":"<<a.size()<<",\"native_fallbacks\":"<<arrow.arrow_fallbacks_<<",\"dense_factors\":"<<arrow.arrow_dense_factors_<<",\"max_iterate_error\":0,\"pass\":true}\n";
    }
    auto bad=bounded(100);bad.entries[0].value=std::numeric_limits<double>::quiet_NaN();
    Ipm solver;IpmSettings settings;settings.arrow=true;solver.setup(bad,settings);
    const auto failure=solver.solve();
    require(!failure.converged && failure.status=="init factor failed","nonfinite native fallback did not fail closed");
    require(solver.arrow_fallback_reasons_["native_solve_nonfinite"]>0,"nonfinite fallback failure not recorded");
    std::cout<<"{\"case\":\"nonfinite_native_fallback\",\"pass\":true}\n";
}
