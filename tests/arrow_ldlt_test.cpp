#include <continuous/engine/arrow_ldlt.hpp>
#include <Eigen/LU>
#include <iostream>
#include <iomanip>
#include <random>
#include <stdexcept>
using Matrix = Eigen::MatrixXd;
using Sparse = Eigen::SparseMatrix<double>;
using Arrow = tinysdp::continuous::engine::ArrowLDLT;
static void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
static Sparse lower(const Matrix& a) {
    std::vector<Eigen::Triplet<double>> entries;
    for (int c = 0; c < a.cols(); ++c) for (int r = c; r < a.rows(); ++r)
        if (r == c || a(r,c) != 0) entries.emplace_back(r,c,a(r,c));
    Sparse out(a.rows(),a.cols()); out.setFromTriplets(entries.begin(),entries.end()); out.makeCompressed(); return out;
}
int main() {
    std::mt19937 rng(18102026); std::uniform_real_distribution<double> u(-.2,.2);
    double worst_residual=0, worst_difference=0; int solves=0;
    for (int core : {4,31,96,128}) {
        const int count=3, np=17, ne=7, primal=core+count*np+2, n=primal+count*ne;
        Matrix a=Matrix::Zero(n,n); a.diagonal().head(primal).setConstant(8.0); a.diagonal().tail(count*ne).setConstant(-1e-10);
        for (int i=0;i<core;++i) for(int j=0;j<i;++j) a(i,j)=a(j,i)=u(rng);
        for(int b=0;b<count;++b) {
            for(int i=0;i<np;++i) for(int j=0;j<i;++j) a(core+b*np+i,core+b*np+j)=a(core+b*np+j,core+b*np+i)=u(rng);
            for(int i=0;i<ne;++i) {
                const int r=primal+b*ne+i;
                for(int j=0;j<np;++j) a(r,core+b*np+j)=a(core+b*np+j,r)=u(rng)+(i==j?1.:0.);
                for(int c=0;c<core;++c) if((c+i+b)%3==0) a(r,c)=a(c,r)=u(rng);
            }
            for(int c=0;c<core;++c) if(c%5==0) a(core+b*np,c)=a(c,core+b*np)=u(rng);
        }
        auto sparse=lower(a); Arrow arrow;
        require(arrow.analyzePattern(sparse,core,primal),"partition rejected");
        require(arrow.components()==count+2 && arrow.max_component()==24,"incorrect component partition");
        for(int repeat=0;repeat<4;++repeat) {
            for(int k=0;k<sparse.nonZeros();++k)sparse.valuePtr()[k]*=1.01;
            const Matrix triangle(sparse); const Matrix dense=triangle.selfadjointView<Eigen::Lower>();
            require(arrow.factorize(sparse),"quasi-definite factor failed");
            Eigen::PartialPivLU<Matrix> reference(dense);
            for(int r=0;r<8;++r) {
                Eigen::VectorXd rhs(n); for(int i=0;i<n;++i)rhs[i]=u(rng);
                const Eigen::VectorXd x=arrow.solve(rhs), y=reference.solve(rhs);
                const double residual=(dense*x-rhs).lpNorm<Eigen::Infinity>()/std::max(1.,dense.cwiseAbs().rowwise().sum().maxCoeff()*x.lpNorm<Eigen::Infinity>()+rhs.lpNorm<Eigen::Infinity>());
                const double difference=(x-y).lpNorm<Eigen::Infinity>()/std::max(1.,y.lpNorm<Eigen::Infinity>());
                require(x.allFinite() && residual<=1e-12 && difference<=5e-12,"block solve disagrees with dense reference");
                worst_residual=std::max(worst_residual,residual);worst_difference=std::max(worst_difference,difference);++solves;
            }
        }
        auto changed=sparse;changed.coeffRef(primal+1,0)=.125;changed.makeCompressed();
        require(!arrow.factorize(changed) && arrow.reason()=="pattern_changed","changed pattern was reused");
        require(arrow.analyzePattern(changed,core,primal) && arrow.factorize(changed),"pattern reanalysis failed");
        auto broken=sparse;broken.coeffRef(core,core)=-8.;
        require(arrow.analyzePattern(broken,core,primal) && !arrow.factorize(broken) && arrow.reason()=="local_pivot_failed","indefinite primal block not rejected");
        broken=sparse;broken.coeffRef(0,0)=-8.;
        require(arrow.analyzePattern(broken,core,primal) && !arrow.factorize(broken) && arrow.reason()=="schur_factor_failed","nonpositive Schur block not rejected");
        broken=sparse;broken.coeffRef(core,core)=std::numeric_limits<double>::quiet_NaN();
        require(arrow.analyzePattern(broken,core,primal) && !arrow.factorize(broken),"nonfinite matrix not rejected");
        std::cout<<"{\"core\":"<<core<<",\"order\":"<<n<<",\"local_components\":5,\"max_local\":24,\"checks_passed\":true}\n";
    }
    Matrix too_large=Matrix::Identity(27,27);for(int i=2;i<27;++i)too_large(i,i-1)=too_large(i-1,i)=.1;
    Arrow rejected;require(!rejected.analyzePattern(lower(too_large),1,27) && rejected.reason()=="unsupported_local_component","oversize component not rejected");
    Matrix equality=Matrix::Identity(3,3);equality(2,2)=-1e-10;
    require(!rejected.analyzePattern(lower(equality),1,2) && rejected.reason()=="unsupported_local_component","isolated equality not rejected");
    std::cout<<std::setprecision(17)<<"{\"solves\":"<<solves<<",\"worst_normalized_residual\":"<<worst_residual<<",\"worst_relative_dense_difference\":"<<worst_difference<<",\"pass\":true}\n";
}
