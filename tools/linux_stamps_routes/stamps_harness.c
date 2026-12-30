#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "src/linux/custom.h"
#include "src/linux/rows.h"
#include "lower_tests.h"

static int g_custom_calls = 0;
static float g_last_handle = -1.0f;

bool bs_consume_fault(void) { return false; }
void bs_rows(unsigned count, RowFn fn, void *ctx) {
    for (unsigned i = 0; i < count; ++i) fn(ctx, i);
}

const char *bs_custom(void *data, bool linear, const float *plate,
                      unsigned w, unsigned h, float scale, const float *p) {
    (void)data; (void)linear; (void)plate; (void)w; (void)h; (void)scale;
    g_custom_calls++;
    if (p[16] != 8.0f) return "invalid custom stamp pair";
    g_last_handle = p[7];
    return NULL;
}

static bool all_zero(const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (b[i]) return false;
    return true;
}

static void fill_ink(float *r, float alpha) {
    memset(r, 0, 48 * sizeof(float));
    r[0] = 6.0f; r[3] = 8.0f; r[4] = 8.0f;
    r[6] = 1.0f; r[7] = 1.0f; r[8] = alpha; r[15] = 1.0f;
    r[16] = 7.0f;
    r[32] = 7.0f;
}

static void fill_bar(float *r) {
    memset(r, 0, 16 * sizeof(float));
    r[0] = 1.0f; r[3] = 8.0f; r[4] = 8.0f; r[7] = 1.0f; r[8] = 1.0f;
}

static void fill_custom(float *r, float handle) {
    memset(r, 0, 32 * sizeof(float));
    r[0] = 7.0f; r[3] = 8.0f; r[4] = 8.0f; r[6] = 1.0f; r[7] = handle;
    r[16] = 8.0f;
}

int main(void) {
    uint8_t img[8 * 8 * 4];
    float r[8 * 16];

    // Below-threshold InkWater alone (alpha 0 and 0.0039): skip both KIND 7 payloads.
    for (int i = 0; i < 2; ++i) {
        memset(img, 0, sizeof img);
        fill_ink(r, i ? 0.0039f : 0.0f);
        g_custom_calls = 0;
        assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 48, 3, NULL) == 1);
        assert(g_custom_calls == 0 && all_zero(img, sizeof img));
    }

    // Below-threshold InkWater followed by a real KIND 7 + KIND 8 custom stamp.
    memset(img, 0, sizeof img);
    fill_ink(r, 0.0f);
    fill_custom(r + 48, 42.0f);
    g_custom_calls = 0; g_last_handle = -1.0f;
    assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 80, 5, NULL) == 1);
    assert(g_custom_calls == 1 && g_last_handle == 42.0f);

    // Below-threshold InkWater followed by a visible bar stamp.
    memset(img, 0, sizeof img);
    fill_ink(r, 0.0f);
    fill_bar(r + 48);
    g_custom_calls = 0;
    assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 64, 4, NULL) == 1);
    assert(g_custom_calls == 0 && !all_zero(img, sizeof img));

    // Below-threshold InkWater whose second payload starts with 8.0 must still be skipped.
    memset(img, 0, sizeof img);
    fill_ink(r, 0.0f);
    r[16 + 7] = 99.0f;
    r[32] = 8.0f;
    g_custom_calls = 0;
    assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 48, 3, NULL) == 1);
    assert(g_custom_calls == 0);

    // Full-alpha InkWater renders and still advances past both payloads to the next stamp.
    memset(img, 0, sizeof img);
    fill_ink(r, 1.0f);
    fill_custom(r + 48, 7.0f);
    g_custom_calls = 0; g_last_handle = -1.0f;
    assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 80, 5, NULL) == 1);
    assert(g_custom_calls == 1 && g_last_handle == 7.0f && !all_zero(img, sizeof img));

    // Truncated InkWater (count 1 or 2) rejected for both low and full alpha without painting.
    for (int i = 0; i < 2; ++i) {
        fill_ink(r, i ? 1.0f : 0.0f);
        memset(img, 0, sizeof img);
        g_custom_calls = 0;
        assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 16, 1, NULL) == 0);
        assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 32, 2, NULL) == 0);
        assert(g_custom_calls == 0 && all_zero(img, sizeof img));
    }

    // Visible bar followed by truncated InkWater (1 or 2 trailing rects) rejected before painting.
    for (unsigned tail = 1; tail <= 2; ++tail) {
        memset(img, 0, sizeof img);
        fill_bar(r);
        fill_ink(r + 16, 1.0f);
        unsigned cnt = 1u + tail;
        g_custom_calls = 0;
        assert(bs_stamps(img, sizeof img, 8, 8, 1.0f, r, 16ull * cnt, cnt, NULL) == 0);
        assert(g_custom_calls == 0 && all_zero(img, sizeof img));
    }
    // OPTICAL_BEAM (KIND 4) with cherry-red #F80525: default shifts flare warm (G > B),
    // while flags = 1 (preserve_hue) keeps every pixel at G <= B.
    {
        enum { BW = 128, BH = 64 };
        uint8_t bimg[BW * BH * 4];
        float br[16] = {
            4.0f, 8.0f, 4.0f, 112.0f, 56.0f,
            0.0f, 1.5f, 0.5f, 1.0f, 1.6f, 0.0f,
            0.938686f, 0.001518f, 0.018500f, 20.0f, 0.0f,
        };
        unsigned warm_gt = 0, kept_gt = 0, kept_sat = 0;
        memset(bimg, 0, sizeof bimg);
        assert(bs_stamps(bimg, sizeof bimg, BW, BH, 1.0f, br, 16, 1, NULL) == 1);
        for (size_t i = 0; i < BW * BH; ++i) {
            uint8_t b = bimg[i * 4], g = bimg[i * 4 + 1], rd = bimg[i * 4 + 2];
            if (rd > 120 && rd > g + 40 && rd > b + 40 && g > b) warm_gt++;
        }
        br[15] = 1.0f;
        memset(bimg, 0, sizeof bimg);
        assert(bs_stamps(bimg, sizeof bimg, BW, BH, 1.0f, br, 16, 1, NULL) == 1);
        for (size_t i = 0; i < BW * BH; ++i) {
            uint8_t b = bimg[i * 4], g = bimg[i * 4 + 1], rd = bimg[i * 4 + 2];
            if (rd > 120 && rd > g + 40 && rd > b + 40) {
                kept_sat++;
                if (g > b) kept_gt++;
            }
        }
        assert(warm_gt > 0 && kept_sat > 0 && kept_gt == 0);
    }
    run_stamp_lower_tests();
    return 0;
}
