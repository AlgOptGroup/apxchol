#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace apxchol::detail::metal {

inline std::string describe(NSError* error) {
    const char* text = error ? error.localizedDescription.UTF8String : nullptr;
    return text ? text : "unknown Metal error";
}

struct compiled_library {
    id<MTLLibrary> library;
    bool contract_pragma;
};

inline compiled_library compile_library(id<MTLDevice> device, const char* kernels) {
    MTLCompileOptions* options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        options.languageVersion = MTLLanguageVersion3_2;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError* error = nil;
    for (bool contract : {true, false}) {
        std::string source = contract ? "#pragma METAL fp contract(off)\n" : "";
        source += kernels;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                                    options:options error:&error];
        if (library != nil) return {library, contract};
    }
    throw std::runtime_error("Metal kernel compilation failed: " + describe(error));
}

// Builds a compute pipeline for one kernel. Errors name the kernel and,
// for specialized kernels, the variant, because Metal can fail without
// an NSError.
inline id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                                 const std::string& name,
                                                 MTLFunctionConstantValues* constants = nil,
                                                 const std::string& variant = {}) {
    const std::string label = variant.empty() ? name : name + " (" + variant + ")";
    NSString* function_name = [NSString stringWithUTF8String:name.c_str()];
    NSError* error = nil;
    id<MTLFunction> function = constants
        ? [library newFunctionWithName:function_name constantValues:constants error:&error]
        : [library newFunctionWithName:function_name];
    if (function == nil)
        throw std::runtime_error("Metal function " + label + ": " + describe(error));
    error = nil;
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil)
        throw std::runtime_error("Metal pipeline " + label + ": " + describe(error));
    return pipeline;
}

} // namespace apxchol::detail::metal
