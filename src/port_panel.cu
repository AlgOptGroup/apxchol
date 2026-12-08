#include "apxchol/solver/panel.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include "apxchol/solver/pcg_cuda_kernels.h"
#include <cstdint>
#include <cstddef>
#include <cfloat>
#include "apxchol/solver/detail/cuda_error.h"
namespace apxchol::detail::cuda_panel {
namespace {
namespace iteration_control {
using State=apxchol::detail::cuda_pcg_kernels::solve_state;
static_assert(std::is_unsigned_v<decltype(State::iters)>);
enum Reason:unsigned {live,zero_rhs,estimated_tolerance,schedule_exhausted,budget_exhausted,breakdown};
struct Control {unsigned mask,errors;Reason reason[32];};
// Iteration-phase state only. finish() reuses active for exit flags and must
// not feed this iteration_control. tolerance_stop is an estimate, never original grade.
__host__ __device__ inline Reason classify(const State& s,unsigned budget,unsigned schedule){
 if(!::isfinite(s.thr) || s.thr<0 || s.active>1 || s.tolerance_stop>1 || !::isfinite(s.rr) || s.rr<0 || !::isfinite(s.alpha) || !::isfinite(s.beta) || !::isfinite(s.rz))return breakdown;
 if(!s.active)return s.tolerance_stop?estimated_tolerance:breakdown;
 if(s.tolerance_stop)return breakdown;
 if(s.iters>=budget)return budget_exhausted;
 if(s.iters>=schedule)return schedule_exhausted;
 return live;
}
__global__ void initialize(State* states,Control* ctl,unsigned zero_mask,unsigned budget,unsigned schedule){
 unsigned q=threadIdx.x;State& s=states[q];Reason r;
 if((zero_mask>>q)&1u)r=(!s.active && s.rr==0 && !s.iters)?zero_rhs:breakdown;
 else r=classify(s,budget,schedule);
 ctl->reason[q]=r;if(r!=live)s.active=0;
 unsigned mask=__ballot_sync(0xffffffffu,r==live);
 if(q==0){ctl->mask=mask;ctl->errors=0;}
}
__global__ void publish(State* states,Control* ctl,unsigned budget,unsigned schedule){
 unsigned q=threadIdx.x;State& s=states[q];Reason old=ctl->reason[q];bool bad=false;
 if(old!=live){bad=s.active!=0;s.active=0;}
 else {ctl->reason[q]=classify(s,budget,schedule);if(ctl->reason[q]!=live)s.active=0;}
 unsigned mask=__ballot_sync(0xffffffffu,ctl->reason[q]==live);
 unsigned errors=__ballot_sync(0xffffffffu,bad);
 if(q==0){ctl->mask=mask;ctl->errors|=errors;}
}
}

namespace iteration_control {
inline void validate_limits(int budget,int schedule){if(budget<0 || schedule<0 || schedule>15)throw std::invalid_argument("invalid recurrence iteration limits");}
inline void start(State* states,Control* ctl,unsigned zeros,int budget,int schedule,cudaStream_t stream){validate_limits(budget,schedule);initialize<<<1,32,0,stream>>>(states,ctl,zeros,unsigned(budget),unsigned(schedule));}
inline void next(State* states,Control* ctl,int budget,int schedule,cudaStream_t stream){validate_limits(budget,schedule);publish<<<1,32,0,stream>>>(states,ctl,unsigned(budget),unsigned(schedule));}
}


// Native owner rows are interleaved: q = lane % 32. Each history plane
// uses the same layout, padded only at the end to a multiple of 256 rows.
constexpr int W=32, warps=8, threads=W*warps, maxhist=15, blocks=256;
struct Work {
    double *z,*p,*ap,*r,*x,*partial,*beta,*norm,*alpha,*diagonal,*bnorm,*rr;
    float *ph,*ah;
    unsigned *bad,*history_bad;
    iteration_control::State* states;
    const int* mate; double *inv,*cross; int n,stride;
};
// Extend the existing per-column coefficient allocation, preserving Work's ABI.
__device__ double* residual_scales(Work w){return w.beta+maxhist*W;}
__device__ double* direction_steps(Work w){return w.beta+2*maxhist*W;}
__device__ double* endpoints(Work w){return w.beta+3*maxhist*W;}
__device__ double* inverse_scales(Work w){return endpoints(w)+W;}
__device__ bool enabled(Work w,int q){return w.states[q].active==1;}
__device__ size_t hindex(Work w,int j,int i,int q){return (size_t(j)*w.stride+i)*W+q;}
__device__ double sum8(double value,double (&tmp)[warps][W]){
    int warp=threadIdx.x/W,q=threadIdx.x%W;tmp[warp][q]=value;__syncthreads();
    for(int off=4;off;off/=2){if(warp<off)tmp[warp][q]+=tmp[warp+off][q];__syncthreads();}
    return tmp[0][q];
}
// Apply the full factor on steps 3, 5, 6, 8, 10, 12 and 14. The remaining
// steps use the diagonal and admitted pair correction to avoid triangular sweeps.
__host__ __device__ constexpr bool full_at(int j){return (0x2ab4u>>j)&1u;}
template<int h> __global__ void history_dot(Work w,unsigned mask){
    int q=threadIdx.x%W,warp=threadIdx.x/W;
    double accum[h+1]{};
    if(enabled(w,q))for(int i=blockIdx.x*warps+warp;i<w.n;i+=gridDim.x*warps){
        size_t k=size_t(i)*W+q;
        double z=w.z[k];
        #pragma unroll
        for(int j=0;j<h;++j)if(full_at(j)!=full_at(h))
            accum[j]=__dadd_rn(accum[j],__dmul_rn(double(w.ah[hindex(w,j,i,q)]),z));
        if constexpr(full_at(h))accum[h]=__dadd_rn(accum[h],__dmul_rn(w.r[k],z));
    }
    __shared__ double sh[warps][W];
    #pragma unroll
    for(int j=0;j<=h;++j)if(j==h?full_at(h):full_at(j)!=full_at(h)){
        double v=sum8(accum[j],sh);if(!warp)w.partial[(j*blocks+blockIdx.x)*W+q]=v;__syncthreads();
    }
}
__global__ void finalize_b(Work w,unsigned mask,int h){
    int q=threadIdx.x%W,warp=threadIdx.x/W;double prev=0;
    __shared__ double sh[warps][W];
    for(int j=0;j<=h;++j){
        double b=0;
        if(j==h||full_at(j)!=full_at(h)){
            for(int i=warp;i<blocks;i+=warps)b+=w.partial[(j*blocks+i)*W+q];
            b=sum8(b,sh);__syncthreads();
            if(j<h&&!warp&&enabled(w,q))b*=residual_scales(w)[j*W+q];
        }
        if(!warp&&enabled(w,q)){
            if(j){double c=(prev-b)/direction_steps(w)[(j-1)*W+q];if(!isfinite(c))atomicOr(w.bad,1u<<q);w.beta[(j-1)*W+q]=c;}
            if(j==h)endpoints(w)[q]=b;
        }
        prev=b;
    }
}
template<int mode> __global__ void finish(Work w,unsigned mask){
    int q=threadIdx.x%W,warp=threadIdx.x/W,j=blockIdx.x;double v=0;
    for(int b=warp;b<blocks;b+=warps)v+=w.partial[(j*blocks+b)*W+q];
    __shared__ double sh[warps][W];double s=sum8(v,sh);
    if(warp||!enabled(w,q))return;
    if(!isfinite(s)||(mode==1&&s<=0)){atomicOr(w.bad,1u<<q);return;}
    if constexpr(mode==0)w.beta[j*W+q]=s;
    if constexpr(mode==1)w.norm[q]=sqrt(s);
    if constexpr(mode==2)w.alpha[q]=s;
    if constexpr(mode==3)w.rr[q]=s;
}
__global__ void project(Work w,unsigned mask,int h){
    int q=threadIdx.x%W;
    if(enabled(w,q))for(int i=blockIdx.x*warps+threadIdx.x/W;i<w.n;i+=gridDim.x*warps){
        size_t k=size_t(i)*W+q;double v=w.z[k];
        for(int j=0;j<h;++j)if(full_at(j)!=full_at(h)||j+1==h||full_at(j+1)!=full_at(h))
            v=__dsub_rn(v,__dmul_rn(w.beta[j*W+q],double(w.ph[hindex(w,j,i,q)])));
        w.p[k]=v;
    }
}
__global__ void update(Work w,unsigned mask,int h){
    int q=threadIdx.x%W;double rr=0;
    if(enabled(w,q)&&!(*w.bad&(1u<<q)))for(int i=blockIdx.x*warps+threadIdx.x/W;i<w.n;i+=gridDim.x*warps){
        size_t k=size_t(i)*W+q;double p=w.p[k],ap=w.ap[k],alpha=w.alpha[q];
        w.x[k]=__dadd_rn(w.x[k],__dmul_rn(alpha,p));
        double old_r=w.r[k];double r=__dsub_rn(old_r,__dmul_rn(alpha,ap));w.r[k]=r;rr=__dadd_rn(rr,__dmul_rn(r,r));
        float ps=__double2float_rn(__ddiv_rn(p,w.norm[q])),as=__double2float_rn(__dmul_rn(old_r,inverse_scales(w)[q]));
        if(!isfinite(ps)||!isfinite(as))atomicOr(w.history_bad,1u<<q);
        w.ph[hindex(w,h,i,q)]=ps;w.ah[hindex(w,h,i,q)]=as;
    }
    __shared__ double sh[warps][W];double sum=sum8(rr,sh);
    if(threadIdx.x<W)w.partial[blockIdx.x*W+q]=sum;
}
int begin_projection(const Work* ptr,unsigned mask,int h,cudaStream_t s){
    if(!ptr||ptr->n<=0||ptr->stride<ptr->n||h<0||h>=maxhist)return cudaErrorInvalidValue;
    Work w=*ptr;if(h>=2){switch(h){
#define CASE(k) case k: history_dot<k><<<blocks,threads,0,s>>>(w,mask);break
        CASE(2);CASE(3);CASE(4);CASE(5);CASE(6);CASE(7);CASE(8);
        CASE(9);CASE(10);CASE(11);CASE(12);CASE(13);CASE(14);
#undef CASE
        }
    }
    finalize_b<<<1,threads,0,s>>>(w,mask,h);
    project<<<blocks,threads,0,s>>>(w,mask,h);return cudaGetLastError();
}
__global__ void diag_endpoint(Work w,unsigned mask,int h){
    int q=threadIdx.x%W;double dot=0;

    if(enabled(w,q))for(int i=blockIdx.x*warps+threadIdx.x/W;i<w.n;i+=gridDim.x*warps){
        size_t k=size_t(i)*W+q;double r=w.r[k],z=__ddiv_rn(r,w.diagonal[i]);if(w.mate[i]>=0)
            z=__dadd_rn(__dmul_rn(w.inv[i],r),__dmul_rn(w.cross[i],w.r[size_t(w.mate[i])*W+q]));
        w.z[k]=z;
        dot=__dadd_rn(dot,__dmul_rn(r,z));
    }
    __shared__ double sh[warps][W];double total=sum8(dot,sh);
    if(threadIdx.x<W)w.partial[(h*blocks+blockIdx.x)*W+q]=total;
}

__device__ void publish_curvature(Work w,unsigned q,int j,double h){
    double t=endpoints(w)[q],alpha=__ddiv_rn(t,h);
    if(!isfinite(t)||!isfinite(h)||h<=0||!isfinite(alpha)||(t!=0&&fabs(alpha)<0x1p-1022)){
        atomicOr(w.bad,1u<<q);return;
    }
    double norm=sqrt(h),theta=__dmul_rn(alpha,norm);
    double rn=j?sqrt(w.rr[q]):w.bnorm[q];
    if(!isfinite(theta)||theta==0||!(rn>=0x1p-500&&rn<=0x1p500)){atomicOr(w.bad,1u<<q);return;}
    double scale=ldexp(1.,ilogb(rn));residual_scales(w)[j*W+q]=scale;inverse_scales(w)[q]=1./scale;
    direction_steps(w)[j*W+q]=theta;w.norm[q]=norm;w.alpha[q]=alpha;
}

// Compile after the sealed adjacent component in the integration TU.
// active points at solve_state[0].active; state_stride is in unsigned words.
// The caller must keep AP/p and the native state/partial owners alive on stream.
#ifdef __CUDACC__
#define PARTIAL_DEVICE __host__ __device__
#else
#define PARTIAL_DEVICE
#endif
namespace adjacent_native {
constexpr unsigned width=32, workers=256;
template<class Add>
PARTIAL_DEVICE double thread_sum(const double* partial,unsigned count,unsigned column,unsigned tid,Add add){
    double sum=0.;
    for(unsigned block=tid;block<count;block+=workers)
        sum=add(sum,partial[static_cast<unsigned long long>(block)*width+column]);
    return sum;
}
}
#undef PARTIAL_DEVICE

namespace adjacent_native {
struct AddRN {
    __device__ __host__ double operator()(double x,double y)const{
#ifdef __CUDA_ARCH__
        return __dadd_rn(x,y);
#else
        return x+y;
#endif
    }
};
__device__ double warp_reduce(double x){
    for(unsigned offset=16;offset;offset/=2)
        x=__dadd_rn(x,__shfl_down_sync(0xffffffffu,x,offset));
    return x;
}
__global__ void native_coefficients(Work w,const double* part,unsigned count,const unsigned* active,
                                    unsigned state_stride,int j){
    const unsigned q=blockIdx.x;
    if(!active[q*state_stride])return;
    double sum=thread_sum(part,count,q,threadIdx.x,AddRN{});
    sum=warp_reduce(sum);
    __shared__ double warp_sums[8];
    if((threadIdx.x&31)==0)warp_sums[threadIdx.x/32]=sum;
    __syncthreads();
    if(threadIdx.x>=32)return;
    sum=warp_reduce(threadIdx.x<8?warp_sums[threadIdx.x]:0.);
    if(threadIdx.x==0)publish_curvature(w,q,j,sum);
}
// Replaces only the coefficients launch. Subsequent live-mask update and
// residual finalizer are owned by the recurrence caller, on the same stream.
cudaError_t coefficients_from_native(const Work& w,const double* part,unsigned count,
                                     const unsigned* active,unsigned stride,int j,cudaStream_t s){
    if(w.n<1||w.stride<w.n||!part||!active||!stride||count!=static_cast<unsigned>(k::pcg_blocks(std::int64_t(w.n)*width))||j<0||j>=maxhist)
        return cudaErrorInvalidValue;
    native_coefficients<<<width,workers,0,s>>>(w,part,count,active,stride,j);
    return cudaGetLastError();
}
} // namespace adjacent_native



static void check(cudaError_t status) {
    check_cuda(status,"CUDA recurrence");
}

// Scratch aliases partials only after coefficients_from_native has consumed them.
__global__ void line_products(Work w) {
    const int q=threadIdx.x%W;
    double ar=0, aa=0;
    if(enabled(w,q)) for(int i=blockIdx.x*warps+threadIdx.x/W;i<w.n;i+=gridDim.x*warps){
        const size_t k=size_t(i)*W+q; const double a=w.ap[k];
        ar=__dadd_rn(ar,__dmul_rn(a,w.r[k])); aa=__dadd_rn(aa,__dmul_rn(a,a));
    }
    __shared__ double sh[warps][W];
    ar=sum8(ar,sh); __syncthreads(); aa=sum8(aa,sh);
    if(threadIdx.x<W){w.partial[blockIdx.x*W+q]=ar;w.partial[(blocks+blockIdx.x)*W+q]=aa;}
}
__global__ void line_choose(Work w) {
    const int q=threadIdx.x%W, lane=threadIdx.x/W; double ar=0,aa=0;
    for(int i=lane;i<blocks;i+=warps){ar+=w.partial[i*W+q];aa+=w.partial[(blocks+i)*W+q];}
    __shared__ double sh[warps][W]; ar=sum8(ar,sh);__syncthreads();aa=sum8(aa,sh);
    if(lane==0){double a=aa>0?ar/aa:0;w.partial[2*blocks*W+q]=a;}
}
__global__ void line_check(Work w) {
    const int q=threadIdx.x%W; double trial=0,ordinary=0;
    if(enabled(w,q)) for(int i=blockIdx.x*warps+threadIdx.x/W;i<w.n;i+=gridDim.x*warps){
        const size_t k=size_t(i)*W+q;const double ap=w.ap[k],r=w.r[k];
        const double rt=__dsub_rn(r,__dmul_rn(ap,w.partial[2*blocks*W+q]));
        const double ro=__dsub_rn(r,__dmul_rn(ap,w.alpha[q]));
        trial=__dadd_rn(trial,__dmul_rn(rt,rt));
        ordinary=__dadd_rn(ordinary,__dmul_rn(ro,ro));
    }
    __shared__ double sh[warps][W];trial=sum8(trial,sh);__syncthreads();ordinary=sum8(ordinary,sh);
    if(threadIdx.x<W){w.partial[blockIdx.x*W+q]=trial;w.partial[(blocks+blockIdx.x)*W+q]=ordinary;}
}
// A trial accepted at step 13 must also describe the history of any lane
// that continues after its residual is recomputed.
__global__ void line_commit(Work w) {
    const int q=threadIdx.x%W,lane=threadIdx.x/W;double trial=0,ordinary=0;
    for(int i=lane;i<blocks;i+=warps){trial+=w.partial[i*W+q];ordinary+=w.partial[(blocks+i)*W+q];}
    __shared__ double sh[warps][W];trial=sum8(trial,sh);__syncthreads();ordinary=sum8(ordinary,sh);
    if(lane==0 && enabled(w,q) && !(*w.bad&(1u<<q)) &&
       sqrt(trial)/w.bnorm[q]<w.states[q].thr && sqrt(ordinary)/w.bnorm[q]>=w.states[q].thr) {
        const double alpha=w.partial[2*blocks*W+q];
        const double theta=__dmul_rn(alpha,w.norm[q]);
        if(isfinite(alpha) && fabs(alpha)>=0x1p-1022 && isfinite(theta) && theta!=0){
            w.alpha[q]=alpha;
            direction_steps(w)[12*W+q]=theta;
        }
    }
}
__global__ void publish_step(Work w,unsigned* masks,int h) {
    unsigned q=threadIdx.x;
    auto& state=w.states[q];
    const unsigned active=__ballot_sync(0xffffffffu,state.active!=0);
    if(q==0)masks[h]=active;
    if(!state.active)return;
    ++state.iters;
    state.rr=w.rr[q];
    state.alpha=w.alpha[q];
    state.rz=endpoints(w)[q];
    double rel=sqrt(state.rr)/w.bnorm[q];
    if(((*w.bad | *w.history_bad)&(1u<<q)) || !isfinite(rel)) {
        state.active=0; state.tolerance_stop=0;
    } else if(rel<state.thr) {
        state.active=0; state.tolerance_stop=1;
    }
}
// Experiment admits only symmetric SDDM with a majority of unit edges and
// at most one stronger neighbor per physical row. The CSR builder owns pairing.
__global__ void read_rows(k::operator_csr op,int n,double* diag,int* mate,double* coupling,unsigned* invalid,unsigned* units) {
    for(int s=blockIdx.x*blockDim.x+threadIdx.x;s<n;s+=gridDim.x*blockDim.x){
        int row=op.row_map?op.row_map[s]:s,other=-1,diagonals=0;
        unsigned ordinary=0;double d=0,a=0,total=0;
        for(int j=op.row_ptr[s];j<op.row_ptr[s+1];++j){
            int col=op.col_idx[j];double value=op.fp32?double(op.values_f32[j]):op.values_f64[j];
            if(!isfinite(value)){atomicOr(invalid,1u);continue;}
            if(row==col){++diagonals;d=value;continue;}
            if(value==-1)++ordinary;
            else if(value < -1 && other==-1){other=col;a=value;}
            else atomicOr(invalid,1u);
            total-=value;
        }
        if(diagonals!=1 || !(d>0) || d<total || !isfinite(total)||!isfinite(1./d))atomicOr(invalid,1u);
        diag[row]=d;mate[row]=other;coupling[row]=a;
        atomicAdd(units,ordinary);
    }
}
__global__ void pair_coeff(int n,const double* diag,const int* mate,const double* coupling,double* inv,double* cross,unsigned* invalid){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
        int k=mate[i];if(k<0)continue;
        if(k>=n||mate[k]!=i||coupling[k]!=coupling[i]){atomicOr(invalid,1u);continue;}
        double a=coupling[i],product=__dmul_rn(diag[i],diag[k]);
        double det=__dsub_rn(product,__dmul_rn(a,a));
        if(!isfinite(det)||!(det>0x1p-46*product)){atomicOr(invalid,1u);continue;}
        inv[i]=__ddiv_rn(diag[k],det);cross[i]=__ddiv_rn(-a,det);
        if(!isfinite(inv[i])||!isfinite(cross[i])||!(inv[i]>0))atomicOr(invalid,1u);
    }
}

} // namespace

namespace {
constexpr size_t kReserve=size_t(4)<<30;
size_t history_floats(int n){return size_t(15)*((n+255)/256*256)*32;}
size_t workspace_bytes(int n){
    const size_t partial=15*256*32, coeff=47*32;
    const size_t doubles=partial+coeff+4*32+size_t(n)*32;
    return 2*history_floats(n)*sizeof(float)+doubles*sizeof(double)+17*sizeof(unsigned)+sizeof(iteration_control::Control);
}
bool allocate(void** ptr,size_t count) {
    return optional_cuda_allocation(cudaMalloc(ptr,count),"CUDA recurrence allocation");
}
struct Allocation {void* p=nullptr;~Allocation(){if(p)cudaFree(p);}};
// Builds the shared pair plan on first use. False when the operator is
// rejected or the plan does not fit.
bool ensure_plan(Cache& cache,cudaStream_t stream,int n,const k::operator_csr& op) {
    const size_t bytes=workspace_bytes(n);
    const size_t retained=size_t(n)*(3*sizeof(double)+sizeof(int));
    const size_t temp=size_t(n)*sizeof(double)+2*sizeof(unsigned);
    const size_t reserve=kReserve;
    {
        std::lock_guard<std::mutex> guard(cache.mutex);
        if(cache.rejected)return false;
        if(!cache.plan){
            size_t free,total;check(cudaMemGetInfo(&free,&total));
            if(free<reserve+retained+std::max(temp,bytes))return false;
            auto next=std::make_unique<Plan>();Allocation tmp;
            if(!allocate(&next->storage,retained)||!allocate(&tmp.p,temp))return false;
            next->diag=static_cast<double*>(next->storage);
            next->inv=next->diag+n;next->cross=next->inv+n;
            next->mate=reinterpret_cast<int*>(next->cross+n);
            auto coupling=static_cast<double*>(tmp.p);
            auto invalid=reinterpret_cast<unsigned*>(coupling+n);
            check(cudaMemsetAsync(invalid,0,2*sizeof(unsigned),stream));
            read_rows<<<blocks,threads,0,stream>>>(op,n,next->diag,next->mate,coupling,invalid,invalid+1);
            pair_coeff<<<blocks,threads,0,stream>>>(n,next->diag,next->mate,coupling,next->inv,next->cross,invalid);
            check(cudaGetLastError());
            unsigned status[2]{};
            check(cudaMemcpyAsync(status,invalid,sizeof(status),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            if(status[0]||2ull*status[1]<=static_cast<unsigned>(op.nnz-n)){cache.rejected=true;return false;}
            cache.plan=std::move(next);
        }
    }
    return true;
}
} // namespace

Workspace::~Workspace(){if(p)cudaFree(p);}

std::unique_ptr<Workspace> acquire(Cache& cache,cudaStream_t stream,int n,const k::operator_csr& op,int lanes) {
    if(n<=0 || n>(1<<20) || lanes!=32 || !ensure_plan(cache,stream,n,op))return nullptr;
    const size_t bytes=workspace_bytes(n);
    size_t free,total;check(cudaMemGetInfo(&free,&total));
    if(free<kReserve+bytes)return nullptr;
    auto held=std::make_unique<Workspace>();
    if(!allocate(&held->p,bytes))return nullptr;
    return held;
}

bool run(Cache& cache,cudaStream_t stream,int n,k::workspace v,const k::operator_csr& op,int lanes,
         const std::array<double,32>& norms,unsigned zeros,int budget,void* owner,
         Factor factor,Multiply multiply,std::array<bool,32>& exhausted,Workspace* held) {
    if(budget<1)return false;
    std::unique_ptr<Workspace> own;
    if(!held){own=acquire(cache,stream,n,op,lanes);held=own.get();}
    if(!held)return false;
    Work w{};w.n=n;w.stride=(n+255)/256*256;w.x=v.x;w.r=v.r;w.p=v.p;w.ap=v.ap;w.z=v.z;w.states=v.state;
    const size_t history=history_floats(n), partial=15*256*32, coeff=47*32;
    {
        std::lock_guard<std::mutex> guard(cache.mutex);
        w.diagonal=cache.plan->diag;w.mate=cache.plan->mate;
        w.inv=cache.plan->inv;w.cross=cache.plan->cross;
    }
    auto* d=static_cast<double*>(held->p);
    w.partial=d;d+=partial;w.beta=d;d+=coeff;w.bnorm=d;d+=32;w.rr=d;d+=32;
    w.norm=d;d+=32;w.alpha=d;d+=32;w.z=d;d+=size_t(n)*32;
    w.ph=reinterpret_cast<float*>(d);w.ah=w.ph+history;
    w.bad=reinterpret_cast<unsigned*>(w.ah+history);w.history_bad=w.bad+1;
    auto* masks=w.bad+2;auto* ctl=reinterpret_cast<iteration_control::Control*>(masks+15);
    check(cudaMemsetAsync(w.rr,0,3*32*sizeof(double),stream));
    check(cudaMemsetAsync(w.bad,0,2*sizeof(unsigned),stream));
    check(cudaMemcpyAsync(w.bnorm,norms.data(),32*sizeof(double),cudaMemcpyHostToDevice,stream));
    iteration_control::start(v.state,ctl,zeros,budget,15,stream);iteration_control::Control host{};
    int applications=0;
    for(int h=0;h<std::min(15,budget);++h) {
        ++applications;
        if(full_at(h))factor(owner,w.z);else diag_endpoint<<<blocks,threads,0,stream>>>(w,0,h);
        check(static_cast<cudaError_t>(begin_projection(&w,0,h,stream)));
        multiply(owner);
        check(adjacent_native::coefficients_from_native(w,v.partial,k::pcg_blocks(std::int64_t(n)*W),
            &v.state->active,sizeof(iteration_control::State)/sizeof(unsigned),h,stream));
        if(h==12){
            line_products<<<blocks,threads,0,stream>>>(w);
            line_choose<<<1,threads,0,stream>>>(w);
            line_check<<<blocks,threads,0,stream>>>(w);
            line_commit<<<1,threads,0,stream>>>(w);
        }
        update<<<blocks,threads,0,stream>>>(w,0,h);finish<3><<<1,threads,0,stream>>>(w,0);
        publish_step<<<1,32,0,stream>>>(w,masks,h);iteration_control::next(v.state,ctl,budget,15,stream);
        check(cudaGetLastError());
        if((h+1)%4==0||h+1==13||h+1==14||h+1==std::min(15,budget)){
            check(cudaMemcpyAsync(&host,ctl,sizeof(host),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
            if(host.errors)throw std::runtime_error("lane reactivation");
            if(!host.mask)break;
        }
    }
    unsigned masks_host[15]{};
    check(cudaMemcpyAsync(masks_host,masks,applications*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    unsigned prior=~zeros;
    for(int j=0;j<applications;++j){
        if(masks_host[j]&~prior)throw std::runtime_error("step mask reactivation");
        prior=masks_host[j];
    }
    for(int q=0;q<32;++q)exhausted[q]=host.reason[q]==iteration_control::schedule_exhausted;
    return true;
}
}
