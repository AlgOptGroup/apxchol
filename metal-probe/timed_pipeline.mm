// Does creating a Metal compute pipeline fail when the build takes long?
// No GPU work is submitted. Each kernel is new text, so no cache applies.
// clang++ -std=c++20 -fobjc-arc slow_pipeline.mm -framework Metal -framework Foundation -framework CoreGraphics -o slow_pipeline
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <sys/resource.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Times the virtual driver's own request to the host inside each pipeline build.
static IMP plain; static double began, info_start = -1, info_took = -1;
static long timed(id self, SEL name, void* p) {
    const double t = now(); info_start = t - began;
    const long r = ((long (*)(id, SEL, void*))plain)(self, name, p);
    info_took = now() - t; return r;
}
static void hook() {
    Class c = NSClassFromString(@"AppleParavirtComputePipelineState");
    Method m = c ? class_getInstanceMethod(c, NSSelectorFromString(@"getComputePipelineStateInfo:")) : nullptr;
    printf("hook %s %s\n", m ? "set" : "absent", m ? method_getTypeEncoding(m) : "");
    if (m) plain = method_setImplementation(m, (IMP)timed);
}

// `size` separate functions, each with branches and buffer accesses.
static std::string kernel_text(int size, unsigned salt) {
    std::string s = "#include <metal_stdlib>\nusing namespace metal;\n", calls;
    for (int i = 0; i < size; ++i) {
        const std::string f = "f" + std::to_string(i);
        s += "[[gnu::noinline]] uint " + f + "(device uint* a, device float* b, uint x) {\nfloat y = 0;\n";
        for (int j = 0; j < 20; ++j) {
            const std::string c = std::to_string(salt + 7919u * unsigned(20 * i + j));
            s += "for (uint k = x & 7; k < 9; ++k) { if (a[x ^ " + c + "u] > k) { y += b[(x + " + c + "u) >> 3] * float(k); x = a[x + k]; } "
                 "else { b[x % " + c + "u] = y; x = x * " + c + "u + a[k]; } }\n";
        }
        s += "return x + uint(y);\n}\n";
        calls += "x = " + f + "(a, b, x);\n";
    }
    return s + "kernel void work(device uint* a [[buffer(0)]], device float* b [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
               "uint x = id;\n" + calls + "a[id] = x;\n}\n";
}

int main(int argc, char** argv) { @autoreleasepool {
    const double longest = argc > 1 ? atof(argv[1]) : 25;  // stop after a build this slow
    int size = argc > 2 ? atoi(argv[2]) : 4;
    const double growth = argc > 3 ? atof(argv[3]) : 1.25;
    const int limit = argc > 4 ? atoi(argv[4]) : 60;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) { puts("no device"); return 2; }
    printf("device %s, %s\n", device.name.UTF8String, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    hook();
    std::random_device seed;
    int failed = 0;
    for (int n = 0; n < limit; ++n) {
        NSError* error = nil;
        const std::string text = kernel_text(size, 100000u + seed() % 100000000u);
        double start = now();
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:text.c_str()] options:nil error:&error];
        if (!library) { printf("library failed: %s\n", error.localizedDescription.UTF8String); return 3; }
        const double front = now() - start;
        id<MTLFunction> function = [library newFunctionWithName:@"work"];
        error = nil;
        start = began = now(); info_start = info_took = -1;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        const double took = now() - start;
        printf("size %5d  library %6.2f s  pipeline %6.2f s  %s", size, front, took, pipeline ? "ok" : "NIL");
        printf("  [request starts %.2f takes %.2f]", info_start, info_took);
        if (!pipeline) {
            ++failed;
            printf("  error %s", error ? error.localizedDescription.UTF8String : "none");
            start = now(); error = nil;
            pipeline = [device newComputePipelineStateWithFunction:function error:&error];
            printf("  second try %s in %.2f s", pipeline ? "ok" : "NIL", now() - start);
        }
        puts(""); fflush(stdout);
        if (took > longest) break;
        size = int(size * growth) + (growth > 1);
    }
    printf("failed %d\n", failed);
    return failed ? 9 : 0;
} }
