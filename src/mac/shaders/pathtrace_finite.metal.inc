#ifndef BS_PATHTRACE_FINITE_MSL
#define BS_PATHTRACE_FINITE_MSL
#include <metal_stdlib>
using namespace metal;

// Bit-level IEEE-754 finiteness checks. Under Metal's default MTLMathModeFast
// (options:nil), built-in isfinite/isnan/isinf may be folded away by the compiler.
static inline bool trace_finite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}
static inline bool3 trace_finite3(float3 v) {
    return (as_type<uint3>(v) & 0x7f800000u) != 0x7f800000u;
}
static inline bool4 trace_finite4(float4 v) {
    return (as_type<uint4>(v) & 0x7f800000u) != 0x7f800000u;
}
static inline bool finite1(float v) { return trace_finite(v); }
static inline float3 finite3(float3 v) {
    return all(trace_finite3(v)) ? v : float3(0.0f);
}
#endif
