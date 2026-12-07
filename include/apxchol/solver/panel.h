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
// One solve's recurrence workspace (about 2.7 GiB at 707,883 rows).
struct Workspace {
    Workspace()=default;
    Workspace(const Workspace&)=delete;
    Workspace& operator=(const Workspace&)=delete;
    void* p=nullptr;
    ~Workspace();
};
// Builds the shared plan if needed and allocates a workspace when the operator
// is eligible and the device keeps 4 GiB free after it; null otherwise.
std::unique_ptr<Workspace> acquire(Cache&,cudaStream_t,int,const k::operator_csr&,int);
// Runs the first iterations with the held workspace, or acquires one for this
// call when held is null. False when no workspace is available.
bool run(Cache&,cudaStream_t,int,k::workspace,const k::operator_csr&,int,
         const std::array<double,32>&,unsigned,int,void*,Factor,Multiply,std::array<bool,32>&,
         Workspace* held);
}
