// Compile the private kernels in this standalone test without exporting a test hook.
#include "../src/port_panel.cu"
#include <cstdio>
#include <memory>
using namespace apxchol::detail::cuda_panel;
static void check_gpu(cudaError_t e){if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));throw std::runtime_error(cudaGetErrorString(e));}}
struct DeviceFree {
    void operator()(void* pointer) const noexcept { cudaFree(pointer); }
};
template<class T> auto managed(size_t count) {
    T* pointer = nullptr;
    check_gpu(cudaMallocManaged(&pointer, count * sizeof(T)));
    std::unique_ptr<T, DeviceFree> owner(pointer);
    std::fill_n(pointer, count, T{});
    return owner;
}
int main(){
 int devices=0; auto status=cudaGetDeviceCount(&devices);
 if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || (status==cudaSuccess && !devices))return 77;
 check_gpu(status);
 Work w{};
 w.n=2049;
 auto r=managed<double>(w.n*W); w.r=r.get();
 auto ap=managed<double>(w.n*W); w.ap=ap.get();
 auto states=managed<std::remove_pointer_t<decltype(w.states)>>(W); w.states=states.get();
 auto partial=managed<double>((2*blocks+1)*W); w.partial=partial.get();
 auto bnorm=managed<double>(W); w.bnorm=bnorm.get();
 auto alpha=managed<double>(W); w.alpha=alpha.get();
 auto norm=managed<double>(W); w.norm=norm.get();
 auto beta=managed<double>(47*W); w.beta=beta.get();
 auto bad=managed<unsigned>(1); w.bad=bad.get();
 w.r[0]=0x1.7ad9cabfdf35bp-28;w.r[2048*W]=0x1.1d2307fed8ef6p-29;
 w.r[W]=1;w.ap[W]=1;w.states[0].active=1;w.bnorm[0]=1;w.norm[0]=2;
 for(int test=0;test<2;++test){
  w.states[0].thr=test?1e-7:0x1.94c9d44bbea8cp-28;w.alpha[0]=0.5;
  w.beta[(2*maxhist+12)*W]=1;w.partial[2*blocks*W]=1;
  line_check<<<blocks,threads>>>(w);check_gpu(cudaDeviceSynchronize());
  double trial=w.partial[0];
  line_commit<<<1,threads>>>(w);check_gpu(cudaDeviceSynchronize());
  std::printf("test=%d trial=%a alpha=%a history=%a\n",test,trial,w.alpha[0],w.beta[(2*maxhist+12)*W]);
  if(trial!=0x1.4006d2971061cp-55 ||
     w.alpha[0]!=(test?1.:0.5) || w.beta[(2*maxhist+12)*W]!=(test?2.:1.))return 1;
 }
}
