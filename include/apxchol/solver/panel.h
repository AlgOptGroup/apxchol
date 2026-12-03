#pragma once
#include <mutex>
#include <memory>
#include "apxchol/solver/pcg_cuda_kernels.h"
namespace apxchol::detail::cuda_panel {
namespace k=apxchol::detail::cuda_pcg_kernels;
using Factor=void(*)(void*,double*);
using Multiply=void(*)(void*);
struct Plan {
    Plan()=default;
    Plan(const Plan&)=delete;
    Plan& operator=(const Plan&)=delete;
    void* storage=nullptr;
    double *diag=nullptr,*inv=nullptr,*cross=nullptr;
    int* mate=nullptr;
    ~Plan(){if(storage)cudaFree(storage);}
};
struct Cache {
    std::mutex mutex;
    bool rejected=false;
    std::unique_ptr<Plan> plan;
};
bool run(Cache&,cudaStream_t,int,k::workspace,const k::operator_csr&,int,
         const std::array<double,32>&,unsigned,int,void*,Factor,Multiply,std::array<bool,32>&);
}
