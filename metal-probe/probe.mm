#include "metal_compile.h"
#include <fstream>
#include <sstream>
#include <chrono>
#include <cstdio>
#include <cstdlib>
using namespace apxchol::detail;
int main(int argc,char** argv){ @autoreleasepool {
    const std::string nonce=argv[1],only=argc>2?argv[2]:"";
    auto now=[]{return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();};
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice(); if(!dev){puts("no device");return 2;}
    std::ifstream in("kernels.metal");std::stringstream ss;ss<<in.rdbuf();std::string s=ss.str();
    const std::string mark="m.data.state->active > 128 ||"; auto at=s.find(mark); if(at==std::string::npos){puts("no mark");return 3;}
    s.insert(at+mark.size()," threads == "+nonce+"u ||");
    for(size_t q;(q=s.find("NONCEu"))!=std::string::npos;)s.replace(q,6,nonce+"u"); double t=now(); auto lib=metal::compile_library(dev,s.c_str()).library; printf("library %.2f\n",now()-t);
    bool bad=false; auto one=[&](const std::string& label,const std::string& name,MTLFunctionConstantValues* c){
        if(!only.empty()&&label!=only)return;
        double t=now(); NSError* e=nil;
        id<MTLFunction> f=c?[lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()] constantValues:c error:&e]:[lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        double mid=now(); id<MTLComputePipelineState> p=f?[dev newComputePipelineStateWithFunction:f error:&e]:nil;
        for(int k=1;!p&&k<=3;++k){ printf("NIL %s attempt %d after %.2f s, function %s, error %s code %ld\n",label.c_str(),k,now()-mid,f?"ok":"nil",e?e.localizedDescription.UTF8String:"none",e?(long)e.code:0L); bad=true; e=nil; double again=now(); if(f)p=[dev newComputePipelineStateWithFunction:f error:&e]; printf("retry %d: %s in %.2f s\n",k,p?"ok":"nil",now()-again); fflush(stdout);}
        printf("%-22s function %.2f pipeline %.2f %s %s\n",label.c_str(),mid-t,now()-mid,p?"ok":"FAILED",e?e.localizedDescription.UTF8String:""); fflush(stdout);
    };
    for(unsigned stage=0;stage<19;++stage){ bool sc=false; auto v=[MTLFunctionConstantValues new];
        [v setConstantValue:&stage type:MTLDataTypeUInt atIndex:0];[v setConstantValue:&sc type:MTLDataTypeBool atIndex:1]; one("setup"+std::to_string(stage),"setup_stage",v);}
    for(const char* n:{"scan_blocks","scan_add","import_count","import_emit","factor_tail","factor_exact_tail"})one(n,n,nil);
    for(unsigned stage=0;stage<17u;++stage){auto v=[MTLFunctionConstantValues new];[v setConstantValue:&stage type:MTLDataTypeUInt atIndex:0];one("sparsify"+std::to_string(stage),"sparsify_stage",v);}
if(bad)return 9;
}}
