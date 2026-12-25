#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct FakeBuf {
    uint64_t size;
} *WGPUBuffer;
typedef void *WGPUDevice;
typedef void *WGPUTexture;
typedef void *WGPUCommandEncoder;
typedef void *WGPUCommandBuffer;
typedef void *WGPUQueue;
typedef uint32_t WGPUBufferUsage;
#define WGPUBufferUsage_Storage 1u
#define WGPUBufferUsage_CopySrc 2u

static int g_zero_allocs = 0;
static int g_live_bufs = 0;

static uint64_t wgpuBufferGetSize(WGPUBuffer b) { return b ? b->size : 0; }
static void wgpuBufferRelease(WGPUBuffer b) {
    if (!b) return;
    g_live_bufs--;
    free(b);
}
static WGPUBuffer buffer(WGPUDevice d, uint64_t sz, WGPUBufferUsage u) {
    (void)d; (void)u;
    if (sz == 0) g_zero_allocs++;
    WGPUBuffer b = calloc(1, sizeof *b);
    assert(b);
    b->size = sz;
    g_live_bufs++;
    return b;
}
static void wgpuTextureRelease(WGPUTexture t) { (void)t; }
static WGPUCommandEncoder wgpuDeviceCreateCommandEncoder(WGPUDevice d, void *p) { (void)d; (void)p; return NULL; }
static WGPUCommandBuffer wgpuCommandEncoderFinish(WGPUCommandEncoder e, void *p) { (void)e; (void)p; return NULL; }
static void wgpuCommandEncoderRelease(WGPUCommandEncoder e) { (void)e; }
static void wgpuCommandBufferRelease(WGPUCommandBuffer c) { (void)c; }
static WGPUQueue wgpuDeviceGetQueue(WGPUDevice d) { (void)d; return NULL; }
static void wgpuQueueSubmit(WGPUQueue q, size_t n, WGPUCommandBuffer *c) { (void)q; (void)n; (void)c; }
static void wgpuQueueRelease(WGPUQueue q) { (void)q; }
static void draw(void *a, void *b, void *c, void *d, uint32_t e, uint32_t f) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
}

#include "src/linux/routes.h"

static struct {
    WGPUDevice device;
    Routes routes;
} gpu;
static struct {
    uint32_t w, h, group;
    WGPUTexture surface;
    bool drawn, ready, pending;
    struct { uint32_t flags, roi[4]; float layer[16]; } params;
    float outer[16], scale;
} frame;
static uint64_t fail(const char *msg) { (void)msg; return 0; }

#include "src/linux/isolation.h"

static void make_id(float p[16]) {
    memset(p, 0, 16 * sizeof(float));
    p[2] = 1.0f;
    p[3] = 1.0f;
}

static void check_box(const uint32_t b[4], uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    assert(b[0] == x && b[1] == y && b[2] == w && b[3] == h);
}

int main(void) {
    float p[16];
    uint32_t box[4];

    // Normal, fractional, scaled, and rotated bounds.
    make_id(p);
    box[0] = box[1] = 0; box[2] = box[3] = 100;
    inverse(p, 1.0f, 100, 100, (float[4]){10, 10, 20, 20}, box);
    check_box(box, 4, 4, 22, 22);

    make_id(p);
    box[0] = box[1] = 0; box[2] = box[3] = 100;
    inverse(p, 1.0f, 100, 100, (float[4]){10.3f, 10.7f, 20.1f, 20.9f}, box);
    check_box(box, 4, 4, 23, 23);

    make_id(p);
    box[0] = box[1] = 0; box[2] = box[3] = 200;
    inverse(p, 2.0f, 200, 200, (float[4]){10, 10, 20, 20}, box);
    check_box(box, 14, 14, 32, 32);

    // Asymmetric 90-deg affine rotation with pivot (40, 30) and translation (10, -5):
    // u in [2, 22], v in [0, 10] -> x = 50 - v in [40, 50], y = 25 + u in [27, 47].
    make_id(p);
    p[0] = 10.0f; p[1] = -5.0f; p[5] = 40.0f; p[6] = 30.0f;
    p[14] = 1.0f; p[10] = 0.0f; p[11] = -1.0f; p[12] = 1.0f; p[13] = 0.0f;
    box[0] = box[1] = 0; box[2] = box[3] = 100;
    inverse(p, 1.0f, 100, 100, (float[4]){44, 32, 60, 38}, box);
    check_box(box, 36, 23, 18, 28);

    // Non-finite bounds (including under 90-deg rotation) and bad scale leave box unchanged.
    const float bads[3] = {NAN, INFINITY, -INFINITY};
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < 4; ++i) {
            float b[4] = {10, 10, 20, 20};
            b[i] = bads[s];
            make_id(p);
            p[14] = 1.0f; p[10] = 0.0f; p[11] = -1.0f; p[12] = 1.0f; p[13] = 0.0f;
            box[0] = box[1] = 0; box[2] = box[3] = 100;
            inverse(p, 1.0f, 100, 100, b, box);
            check_box(box, 0, 0, 100, 100);
        }
    }
    const float bad_scales[5] = {NAN, INFINITY, -INFINITY, 0.0f, -1.0f};
    for (int i = 0; i < 5; ++i) {
        make_id(p);
        box[0] = box[1] = 0; box[2] = box[3] = 100;
        inverse(p, bad_scales[i], 100, 100, (float[4]){10, 10, 20, 20}, box);
        check_box(box, 0, 0, 100, 100);
    }

    // Extreme finite floats, UINT32_MAX target, off-screen edges, and inverted bounds.
    make_id(p);
    inverse(p, FLT_MAX, 100, 100, (float[4]){-FLT_MAX, -FLT_MAX, FLT_MAX, FLT_MAX}, box);
    check_box(box, 0, 0, 100, 100);

    make_id(p);
    inverse(p, 1.0f, UINT32_MAX, UINT32_MAX, (float[4]){-1e30f, -1e30f, 1e30f, 1e30f}, box);
    check_box(box, 0, 0, UINT32_MAX, UINT32_MAX);

    const float empties[][4] = {
        {1e30f, 10, 2e30f, 20}, {-2e30f, 10, -1e30f, 20},
        {10, 1e30f, 20, 2e30f}, {10, -2e30f, 20, -1e30f},
        {200, 10, 300, 20}, {10, 200, 20, 300},
        {106, 10, 200, 20}, {-200, 10, -6, 20},
        {100, 10, 10, 20}, {10, 100, 20, 10}, {10, 10, 10, 20},
    };
    for (size_t i = 0; i < sizeof empties / sizeof empties[0]; ++i) {
        make_id(p);
        box[0] = box[1] = 0; box[2] = box[3] = 100;
        inverse(p, 1.0f, 100, 100, empties[i], box);
        check_box(box, 0, 0, 0, 0);
    }

    make_id(p);
    box[0] = box[1] = 0; box[2] = box[3] = 100;
    inverse(p, 1.0f, 100, 100, (float[4]){105, 10, 200, 20}, box);
    check_box(box, 99, 4, 1, 22);

    make_id(p);
    box[0] = box[1] = 1; box[2] = box[3] = 1;
    inverse(p, 1.0f, 0, 100, (float[4]){10, 10, 20, 20}, box);
    check_box(box, 0, 0, 0, 0);

    // NULL bounds or NULL box still computes the inverse basis.
    make_id(p);
    p[2] = 2.0f; p[3] = 4.0f;
    inverse(p, 1.0f, 100, 100, NULL, NULL);
    assert(fabsf(p[10] - 0.5f) < 1e-6f && fabsf(p[13] - 0.25f) < 1e-6f);
    make_id(p);
    p[2] = 2.0f; p[3] = 4.0f;
    inverse(p, 1.0f, 100, 100, (float[4]){10, 10, 20, 20}, NULL);
    assert(fabsf(p[10] - 0.5f) < 1e-6f && fabsf(p[13] - 0.25f) < 1e-6f);

    // Populated matte slot reused for a fully off-screen producer, read by normal and inverted consumers.
    gpu.routes.empty = buffer(NULL, 16, WGPUBufferUsage_Storage);
    frame.w = 100; frame.h = 100;
    float amt = 0.75f;

    make_id(p);
    frame.params.roi[0] = frame.params.roi[1] = 0;
    frame.params.roi[2] = frame.w; frame.params.roi[3] = frame.h;
    inverse(p, 1.0f, frame.w, frame.h, (float[4]){10, 10, 20, 20}, frame.params.roi);
    assert(coverage(-1, &amt));
    assert(gpu.routes.bytes == 16384 && g_live_bufs == 2 && gpu.routes.saved[0].pixels != NULL);

    // Next tap reuses slot 0 for tag 2 whose bounds are fully off-screen.
    gpu.routes.count = 0;
    make_id(p);
    frame.params.roi[0] = frame.params.roi[1] = 0;
    frame.params.roi[2] = frame.w; frame.params.roi[3] = frame.h;
    inverse(p, 1.0f, frame.w, frame.h, (float[4]){200, 10, 300, 20}, frame.params.roi);
    check_box(frame.params.roi, 0, 0, 0, 0);
    assert(coverage(-2, &amt));
    assert(g_zero_allocs == 0 && g_live_bufs == 1 && gpu.routes.bytes == 0);
    assert(gpu.routes.saved[0].pixels == NULL && gpu.routes.current == gpu.routes.empty);
    assert(!coverage(-2, &amt));

    // Normal (alpha=8, luma=9) and inverted (alpha=10, luma=11) consumers bind r->empty with zero ROI.
    for (int mode = 0; mode < 4; ++mode) {
        int route = (2 << 2) | mode;
        amt = 0.75f;
        frame.params.layer[15] = (float)route;
        frame.params.roi[0] = 7; frame.params.roi[2] = 7;
        assert(coverage(route, &amt));
        assert(gpu.routes.current == gpu.routes.empty);
        check_box(frame.params.roi, 0, 0, 0, 0);
        assert(amt == 0.75f);
        assert(frame.params.layer[15] == (float)route);
    }

    release_routes(&gpu.routes);
    assert(g_live_bufs == 0);
    return 0;
}
