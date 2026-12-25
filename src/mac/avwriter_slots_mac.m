// Generation-checked writer slot table, last-error buffer, Aqua GUI session probe, and bounded
// CoreMedia XPC serial-queue runner shared by the avwriter_*_mac.m files.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"
#import "media_shared.h"

#import <CoreGraphics/CoreGraphics.h>

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

#define BS_MAX_WRITERS 16u
#define BS_DEFAULT_TIMEOUT_MS 10000LL

// Guards which slots are taken, their generations and the last error. It is never held across a
// call out of this file, and `bs_av_set_error` takes it, so report an error only after unlocking.
typedef struct {
    bool ready;
    bool closing;
    uint32_t refs;
} BsAvSlotState;

static pthread_mutex_t g_av_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_av_cv = PTHREAD_COND_INITIALIZER;
static BsAvWriter g_av_slots[BS_MAX_WRITERS];
static BsAvSlotState g_av_state[BS_MAX_WRITERS];
static char g_last_error[BS_ERROR_CAP];
static bool g_force_headless_test = false;

void bs_av_set_error(const char *msg) {
    pthread_mutex_lock(&g_av_mu);
    bs_err_set(g_last_error, sizeof(g_last_error), msg);
    pthread_mutex_unlock(&g_av_mu);
}

void bs_av_set_error_ns(NSString *prefix, NSError *err) {
    bs_av_set_error(bs_ns_error_text(prefix, err).UTF8String);
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_last_error(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&g_av_mu);
    const uint64_t n = bs_err_copy(g_last_error, sizeof(g_last_error), out_ptr, out_len);
    pthread_mutex_unlock(&g_av_mu);
    return n;
}

BLOODSHOT_EXPORT void bloodshot_av_set_headless_for_test(uint64_t force) {
    pthread_mutex_lock(&g_av_mu);
    g_force_headless_test = (force != 0uLL);
    pthread_mutex_unlock(&g_av_mu);
}

BLOODSHOT_EXPORT uint64_t bloodshot_av_gui_available(void) {
    pthread_mutex_lock(&g_av_mu);
    const bool forced = g_force_headless_test;
    pthread_mutex_unlock(&g_av_mu);
    if (forced) return 0uLL;
    const char *hl = getenv("BLOODSHOT_HEADLESS");
    if (hl && hl[0] != '\0' && strcmp(hl, "0") != 0) {
        return 0uLL;
    }
    CFDictionaryRef raw = CGSessionCopyCurrentDictionary();
    if (!raw) {
        return 0uLL;
    }
    NSDictionary *session = (__bridge_transfer NSDictionary *)raw;
    NSNumber *on_console = session[(__bridge NSString *)kCGSessionOnConsoleKey];
    NSNumber *login_done = session[(__bridge NSString *)kCGSessionLoginDoneKey];
    if (on_console && !on_console.boolValue) {
        return 0uLL;
    }
    if (login_done && !login_done.boolValue) {
        return 0uLL;
    }
    return 1uLL;
}

int64_t bs_av_timeout_ns(void) {
    const char *raw = getenv("BLOODSHOT_AV_TIMEOUT_MS");
    if (raw && raw[0] != '\0') {
        char *end = NULL;
        long long ms = strtoll(raw, &end, 10);
        if (end != raw && ms > 0LL) {
            if (ms < 20LL) ms = 20LL;
            if (ms > 300000LL) ms = 300000LL;
            return (int64_t)ms * 1000000LL;
        }
    }
    return BS_DEFAULT_TIMEOUT_MS * 1000000LL;
}

bool bs_av_run_sync(
    dispatch_queue_t q,
    int64_t timeout_ns,
    NSString *what,
    bool *out_timed_out,
    bool (^work)(void)
) {
    if (!q) {
        return work();
    }
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block BOOL ok = NO;
    bool (^copied)(void) = [work copy];
    dispatch_async(q, ^{
        @autoreleasepool {
            ok = copied() ? YES : NO;
        }
        dispatch_semaphore_signal(sem);
    });
    const long waited = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, timeout_ns));
    if (waited != 0) {
        if (out_timed_out) *out_timed_out = true;
        NSString *msg = [NSString stringWithFormat:@"%@ timed out after %lld ms (CoreMedia XPC stall)",
            what, (long long)(timeout_ns / 1000000LL)];
        bs_av_set_error(msg.UTF8String);
        return false;
    }
    return ok ? true : false;
}

BsAvWriter *bs_av_slot_alloc(uint64_t *out_handle) {
    pthread_mutex_lock(&g_av_mu);
    for (uint32_t i = 0u; i < BS_MAX_WRITERS; i++) {
        BsAvWriter *s = &g_av_slots[i];
        if (s->in_use) continue;
        const uint64_t gen = bs_handle_next_gen(s->gen);
        *s = (BsAvWriter){
            .in_use = true,
            .gen = gen,
            .audio_done = true,
            .audio_skip_time = kCMTimeZero,
        };
        g_av_state[i] = (BsAvSlotState){0};
        pthread_mutex_unlock(&g_av_mu);
        *out_handle = bs_handle_make(i, gen);
        return s;
    }
    pthread_mutex_unlock(&g_av_mu);
    return NULL;
}

void bs_av_slot_mark_ready(BsAvWriter *s) {
    pthread_mutex_lock(&g_av_mu);
    g_av_state[s - g_av_slots].ready = true;
    pthread_mutex_unlock(&g_av_mu);
}

static BsAvWriter *av_slot_lookup(uint64_t handle, int mode) {
    uint32_t idx = 0u;
    uint64_t gen = 0uLL;
    if (!bs_handle_split(handle, BS_MAX_WRITERS, &idx, &gen)) return NULL;
    pthread_mutex_lock(&g_av_mu);
    BsAvWriter *s = &g_av_slots[idx];
    BsAvSlotState *st = &g_av_state[idx];
    const bool live = s->in_use && st->ready && !st->closing && s->gen == gen;
    if (live && mode == 1) st->refs++;
    if (live && mode == 2) {
        st->closing = true;
        while (st->refs > 0u) {
            pthread_cond_wait(&g_av_cv, &g_av_mu);
        }
    }
    pthread_mutex_unlock(&g_av_mu);
    return live ? s : NULL;
}

BsAvWriter *bs_av_slot(uint64_t handle) { return av_slot_lookup(handle, 0); }
BsAvWriter *bs_av_slot_acquire(uint64_t handle) { return av_slot_lookup(handle, 1); }
BsAvWriter *bs_av_slot_retire(uint64_t handle) { return av_slot_lookup(handle, 2); }

void bs_av_slot_release(BsAvWriter *s) {
    if (!s) return;
    BsAvSlotState *st = &g_av_state[s - g_av_slots];
    pthread_mutex_lock(&g_av_mu);
    if (st->refs > 0u && --st->refs == 0u && st->closing) {
        pthread_cond_broadcast(&g_av_cv);
    }
    pthread_mutex_unlock(&g_av_mu);
}

static void quarantine_av_slot(size_t idx) {
    pthread_mutex_lock(&g_av_mu);
    g_av_state[idx].closing = true;
    g_av_state[idx].ready = false;
    pthread_mutex_unlock(&g_av_mu);
}

void bs_av_slot_free(BsAvWriter *s) {
    const size_t idx = (size_t)(s - g_av_slots);
    quarantine_av_slot(idx);
    bs_av_capture_release(s);
    if (s->wav_fmt) {
        CFRelease(s->wav_fmt);
        s->wav_fmt = NULL;
    }
    pthread_mutex_lock(&g_av_mu);
    const uint64_t gen = s->gen;
    *s = (BsAvWriter){ .gen = gen, .audio_done = true };
    g_av_state[idx] = (BsAvSlotState){0};
    pthread_mutex_unlock(&g_av_mu);
}

#pragma GCC visibility pop
