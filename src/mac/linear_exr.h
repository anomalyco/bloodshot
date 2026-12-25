// Internal scanline EXR interchange. Pixels are associated RGBA16Float, top row first.
// HALF words are copied bit-for-bit, including negative, over-range and zero-alpha RGB;
// FLOAT channels narrow to HALF through a bit-exact round-to-nearest-even conversion, so NaN
// and Inf stay non-finite. No transfer, gamut, clamping or alpha conversion. Only the color
// tags travel. A HALF sample is a uint16_t word (BsHalf) on every host: clang-cl on the MSVC
// target lowers _Float16 conversions to __truncsfhf2/__extendhfsf2, which the MSVC runtime
// does not provide, so only non-MSVC ARM64 (native fcvt) uses _Float16 inside the converters.
//
// Layer selection: an empty layer reads the top-level R, G and B (all three required) plus A
// when present; otherwise "<layer>.R", "<layer>.G", "<layer>.B" (+ optional "<layer>.A"), else
// one channel "<layer>", "<layer>.V", "<layer>.Y", "<layer>.Z" or "<layer>.A" broadcast to RGB
// (and to A for ".A"). A layer without alpha fills 1.0h. Files may carry up to 64 channels of
// mixed HALF and FLOAT; info.pixel_type reports the widest selected type.
#ifndef BLOODSHOT_LINEAR_EXR_H
#define BLOODSHOT_LINEAR_EXR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// One IEEE-754 binary16 sample. Storage only: arithmetic goes through the converters below.
typedef uint16_t BsHalf;
enum { BS_HALF_ONE = 0x3c00u };

// binary64 -> binary16, round to nearest even, preserving sign, zero, Inf and NaN. Values past
// the HALF range become Inf, as a hardware narrowing does. The C ABI's composition works in
// double; bs_half_from_float uses native ARM64 fcvt when available and otherwise delegates here
// (a float passes through double exactly).
static inline uint16_t bs_half_from_double(double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    const uint64_t sign = (bits >> 48) & 0x8000u;
    const uint64_t exponent = (bits >> 52) & 0x7ffu;
    uint64_t mantissa = bits & 0xfffffffffffffull;
    if (exponent == 0x7ffu) {
        if (!mantissa) return (uint16_t)(sign | 0x7c00u);
        const uint64_t payload = (mantissa >> 42) & 0x3ffu;
        return (uint16_t)(sign | 0x7c00u | (payload ? payload : 0x200u));
    }
    const int64_t narrow = (int64_t)exponent - 1023 + 15;
    if (narrow >= 31) return (uint16_t)(sign | 0x7c00u);
    if (narrow <= 0) {
        if (narrow < -10) return (uint16_t)sign;
        mantissa |= 0x10000000000000ull;
        const uint32_t shift = (uint32_t)(1 - narrow);
        uint32_t result = (uint32_t)(mantissa >> (42u + shift));
        const uint64_t remainder = mantissa & ((1ull << (42u + shift)) - 1ull);
        const uint64_t halfway = 1ull << (41u + shift);
        if (remainder > halfway || (remainder == halfway && (result & 1u))) result++;
        return (uint16_t)(sign | result);
    }
    uint32_t result = ((uint32_t)narrow << 10) | (uint32_t)(mantissa >> 42);
    const uint64_t remainder = mantissa & 0x3ffffffffffull;
    if (remainder > 0x20000000000ull || (remainder == 0x20000000000ull && (result & 1u))) result++;
    return (uint16_t)(sign | result);
}

static inline uint16_t bs_half_from_float(float value) {
#if defined(__aarch64__) && defined(__FLT16_MANT_DIG__) && !defined(_MSC_VER)
    const _Float16 h = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
#else
    return bs_half_from_double((double)value);
#endif
}

// binary16 -> binary32. Subnormals normalize; Inf and NaN stay non-finite (ARM64 fcvt quiets
// signaling NaNs such as 0x7c01 -> 0x7fc02000, while the portable path preserves payload bits).
static inline float bs_float_from_half(uint16_t half) {
#if defined(__aarch64__) && defined(__FLT16_MANT_DIG__) && !defined(_MSC_VER)
    _Float16 h;
    memcpy(&h, &half, sizeof h);
    return (float)h;
#else
    const uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
    const uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x3ffu;
    uint32_t bits;
    if (!exponent) {
        if (!mantissa) {
            bits = sign;
        } else {
            int shift = 0;
            while (!(mantissa & 0x400u)) {
                mantissa <<= 1;
                shift++;
            }
            bits = sign | ((uint32_t)(127 - 14 - shift) << 23) | ((mantissa & 0x3ffu) << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15u + 127u) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
#endif
}

typedef enum {
    BS_LINEAR_EXR_NONE = 0,
    BS_LINEAR_EXR_RLE = 1,  // one row (or one tile); read-only
    BS_LINEAR_EXR_ZIPS = 2, // one row
    BS_LINEAR_EXR_ZIP = 3,  // up to sixteen rows
} BsLinearExrCompression;

typedef enum {
    BS_LINEAR_EXR_HALF = 1,
    BS_LINEAR_EXR_FLOAT = 2, // 32-bit; read narrows to HALF, write widens from HALF
} BsLinearExrPixelType;

typedef struct {
    uint32_t width, height;
    BsLinearExrCompression compression;
    BsLinearExrPixelType pixel_type; // 1=HALF, 2=FLOAT (0 treated as HALF on write)
    uint32_t channel_count;          // total channels in file
    bool has_alpha;                  // selected layer has alpha channel
    char layer[129];                 // selected layer name ("" for default top-level)
    char color_interop_id[129];      // colorInteropID, e.g. "lin_rec709_scene"; empty if absent
    bool has_chromaticities;
    float chromaticities[8];         // red, green, blue and white xy pairs, in that order
} BsLinearExrInfo;

// Return false with a diagnostic in err (optional, NUL-terminated if err_cap > 0).
// Probe validates the header, the channel list and the index record spans without
// inflating pixels. The top-level R, G and B channels must exist.
bool bs_linear_exr_probe(const char *path, BsLinearExrInfo *out, char *err, size_t err_cap);

// Probe a named pass or layer; NULL or "" means the top-level R, G, B (+ A).
bool bs_linear_exr_probe_layer(const char *path, const char *layer, BsLinearExrInfo *out,
                               char *err, size_t err_cap);

// Pass the probed info; its layer field selects the pass. A mismatch or a decode failure
// leaves the destination untouched. Buffers and row strides must be HALF-aligned. Each row
// holds width * 8 packed bytes; capacity is in bytes and includes any padding between rows.
bool bs_linear_exr_read_into(const char *path, const BsLinearExrInfo *expected, void *rgba,
                             size_t row_bytes, size_t capacity, char *err, size_t err_cap);

// As above with the layer taken from the argument (NULL falls back to expected->layer).
bool bs_linear_exr_read_layer_into(const char *path, const char *layer,
                                   const BsLinearExrInfo *expected, void *rgba, size_t row_bytes,
                                   size_t capacity, char *err, size_t err_cap);

// Creates a complete new top-level A, B, G, R file atomically. An existing destination is
// never replaced. info->pixel_type picks HALF (0 or 1) or FLOAT (2) samples on disk.
bool bs_linear_exr_write(const char *path, const BsLinearExrInfo *info, const void *rgba,
                         size_t row_bytes, size_t capacity, char *err, size_t err_cap);

#endif
