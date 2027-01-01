#ifndef BLOODSHOT_TEXT_SIZE_H
#define BLOODSHOT_TEXT_SIZE_H

#include <math.h>
#include <stdint.h>

// Match pkg/ui's TextRun encoding (gpu/abi.blood) and txb_size_milli
// (mac/metal_mac.m). FreeType takes these same 1/64 pt units at 72 dpi.
static inline uint16_t size_milli_bucket_c(float size_pt) {
    if (!(size_pt > 0.0f) || !isfinite(size_pt)) return 0u;
    if (size_pt >= 1023.984375f) return 65535u;
    long long sm = llround((double)size_pt * 64.0);
    if (sm < 1) sm = 1;
    return (uint16_t)sm;
}

static inline float bs_text_bucket(float pt) {
    return size_milli_bucket_c(pt) / 64.0f;
}

#endif
