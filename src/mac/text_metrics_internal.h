// The CoreText metrics bridge's shared internals (internal to src/mac):
//
//   text_font_cache_mac.m    face slots, CTFont cache & user/project font registration
//   text_metrics_mac.m       line advance / ink, cluster offsets, measurement caches
//   text_face_table_mac.m    a registered face's 99-glyph advance and pair-kern table in em
//   text_anim_mac.m          shaped line carets and cluster-local outline triangles
//
// All four files lock the one face-slot table and font cache under g_tm_mu.

#ifndef BLOODSHOT_TEXT_METRICS_INTERNAL_H
#define BLOODSHOT_TEXT_METRICS_INTERNAL_H

#import <CoreText/CoreText.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>

#pragma GCC visibility push(hidden)

#define BS_FACE_USER    16u
#define BS_FACE_SLOTS   256u
#define BS_TABLE_GLYPHS 99u
#define BS_TABLE_PT     1000.0

// A registered face's advances and kerned pairs in em (measured in text_face_table_mac.m).
typedef struct {
    uint32_t pairs;
    float    adv[BS_TABLE_GLYPHS];
    uint32_t keys[BS_TABLE_GLYPHS * BS_TABLE_GLYPHS];
    float    kern[BS_TABLE_GLYPHS * BS_TABLE_GLYPHS];
    float    caret[BS_TABLE_GLYPHS * BS_TABLE_GLYPHS];
} BsFaceTable;

// Defined once in text_font_cache_mac.m; all files lock and read them.
extern pthread_mutex_t     g_tm_mu;
extern CTFontDescriptorRef g_user_faces[BS_FACE_SLOTS];
extern BsFaceTable        *g_tables[BS_FACE_SLOTS];

// Exact replica of `txb_size_milli` in `pkg/ui/mac/metal_mac.m:706-712`
// and `ui.size_pt_to_milli` in `pkg/ui/gpu_abi.blood`: floor(size_pt * 16 + 0.5),
// clamped to 1..65535. Invalid sizes return 0.
static inline uint16_t size_milli_bucket_c(float size_pt) {
    if (!(size_pt > 0.0f) || !isfinite(size_pt)) return 0u;
    if (size_pt >= 4095.9375f) return 65535u;
    long long sm = llround((double)size_pt * 16.0);
    if (sm < 1) sm = 1;
    return (uint16_t)sm;
}

// Caller holds `g_tm_mu`. Returns a cached CTFontRef (CFRetain before unlocking).
CTFontRef bs_tm_get_font_locked(uint16_t size_milli, uint8_t face);

// Caller holds `g_tm_mu`. Drops cached line measurements and offsets when a face slot changes.
void bs_tm_clear_measure_caches_locked(void);

// A CTLine for `str` set in `font` (defined in text_metrics_mac.m).
CTLineRef bs_line_of_string(CTFontRef font, CFStringRef str);

#pragma GCC visibility pop

#endif
