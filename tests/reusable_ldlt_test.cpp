#include <continuous/engine/reusable_ldlt.hpp>
#include <Eigen/SparseCholesky>
#include <iostream>
#include <random>
#include <stdexcept>
using Sparse = Eigen::SparseMatrix<double>;
int main() {
    std::mt19937 rng(17012026); std::uniform_real_distribution<double> u(-0.2,0.2);
    for (int n : {4,31,129,401}) {
        std::vector<Eigen::Triplet<double>> entries;
        for (int j=0;j<n;++j) {
            entries.push_back({j,j,j%7==0?-3.0:3.0});
            for (int i=j+1;i<n;++i) if ((i<n/3 && j<n/3)||i==j+1||rng()%19==0) entries.push_back({i,j,u(rng)});
        }
        Sparse a(n,n);a.setFromTriplets(entries.begin(),entries.end());a.makeCompressed();
        Eigen::SimplicialLDLT<Sparse,Eigen::Lower,Eigen::AMDOrdering<int>> reference;
        tinysdp::continuous::engine::ReusableLDLT reuse;
        reference.analyzePattern(a);reuse.analyzePattern(a);
        for (int repeat=0;repeat<4;++repeat) {
            for(int k=0;k<a.nonZeros();++k)a.valuePtr()[k]*=1.01;
            reference.factorize(a);reuse.factorize_reused(a);
            if(reference.info()!=reuse.info())throw std::runtime_error("status mismatch");
            const Sparse l0=reference.matrixL(),l1=reuse.matrixL();
            if(l0.nonZeros()!=l1.nonZeros())throw std::runtime_error("structure mismatch");
            for(int k=0;k<l0.nonZeros();++k)if(l0.valuePtr()[k]!=l1.valuePtr()[k])throw std::runtime_error("factor changed");
            if((reference.vectorD().array()!=reuse.vectorD().array()).any())throw std::runtime_error("diagonal changed");
            const Eigen::VectorXd rhs=Eigen::VectorXd::LinSpaced(n,-1,1);
            const Eigen::VectorXd x=reference.solve(rhs),y=reuse.solve(rhs);
            if((x-y).cwiseAbs().maxCoeff()!=0)throw std::runtime_error("solution changed");
        }
        std::cout<<"n="<<n<<" exact=1 scheduled="<<reuse.scheduled_operations()<<" contiguous="<<reuse.contiguous_operations()<<'\n';
    }
}
