// Standalone C23 regression harness for src/vendor/ui/ui_host_table.h.
// Built and executed by tools/ui_host_table_tests.blood (and directly under ASan/UBSan).
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "src/vendor/ui/ui_host_table.h"

static int g_failures = 0;

#define CHECK(expr)                                                                  \
    do {                                                                             \
        if (!(expr)) {                                                               \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
            g_failures++;                                                            \
        }                                                                            \
    } while (0)

typedef struct FakeWin {
    int id;
    UiHostTable *table;
    atomic_int wake_count;
    atomic_int close_count;
    bool wake_saw_unlocked;
    bool close_saw_unlocked;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool woken;
} FakeWin;

static void fake_win_init(FakeWin *w, int id, UiHostTable *t) {
    w->id = id;
    w->table = t;
    atomic_init(&w->wake_count, 0);
    atomic_init(&w->close_count, 0);
    w->wake_saw_unlocked = false;
    w->close_saw_unlocked = false;
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cv, NULL);
    w->woken = false;
}

static void fake_win_destroy(FakeWin *w) {
    pthread_cond_destroy(&w->cv);
    pthread_mutex_destroy(&w->mu);
}

static bool match_id(void *ptr, void *ctx) {
    const FakeWin *w = (const FakeWin *)ptr;
    const int *want = (const int *)ctx;
    return w->id == *want;
}

static bool visit_noop(void *ptr, void *ctx) {
    (void)ptr;
    (void)ctx;
    return false;
}

typedef struct VisitCtx {
    int count;
    int stop_at_id;
    int sum;
} VisitCtx;

static bool visit_collect(void *ptr, void *ctx) {
    const FakeWin *w = (const FakeWin *)ptr;
    VisitCtx *v = (VisitCtx *)ctx;
    v->count++;
    v->sum += w->id;
    return v->stop_at_id >= 0 && w->id == v->stop_at_id;
}

static void on_wake_check_unlocked(void *ptr) {
    FakeWin *w = (FakeWin *)ptr;
    atomic_fetch_add(&w->wake_count, 1);
    if (w->table) {
        // Re-entering for_each verifies t->mu is not held during wake_fn.
        (void)ui_host_table_for_each(w->table, visit_noop, NULL);
        w->wake_saw_unlocked = true;
    }
    pthread_mutex_lock(&w->mu);
    w->woken = true;
    pthread_cond_broadcast(&w->cv);
    pthread_mutex_unlock(&w->mu);
}

static void on_close_check_unlocked(void *ptr) {
    FakeWin *w = (FakeWin *)ptr;
    atomic_fetch_add(&w->close_count, 1);
    if (w->table) {
        // Re-entering for_each verifies t->mu is not held during close_fn.
        (void)ui_host_table_for_each(w->table, visit_noop, NULL);
        w->close_saw_unlocked = true;
    }
}

static void test_null_guards(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    FakeWin w;
    fake_win_init(&w, 1, &t);

    CHECK(ui_host_table_alloc(NULL, &w) == 0uLL);
    CHECK(ui_host_table_alloc(&t, NULL) == 0uLL);
    CHECK(ui_host_table_alloc(NULL, NULL) == 0uLL);

    uint64_t h = ui_host_table_alloc(&t, &w);
    CHECK(h != 0uLL);
    CHECK(ui_host_table_decode(h, NULL));

    CHECK(ui_host_table_borrow(NULL, h) == NULL);
    ui_host_table_end_borrow(NULL, h);
    CHECK(ui_host_table_release(NULL, h, NULL) == NULL);
    CHECK(!ui_host_table_close(NULL, h, NULL, NULL));

    CHECK(!ui_host_table_for_each(NULL, visit_noop, NULL));
    CHECK(!ui_host_table_for_each(&t, NULL, NULL));

    uint64_t out = 0xDEADuLL;
    int want = 1;
    CHECK(ui_host_table_borrow_matching(NULL, match_id, &want, &out) == NULL);
    CHECK(out == 0uLL);
    out = 0xBEEFuLL;
    CHECK(ui_host_table_borrow_matching(&t, NULL, &want, &out) == NULL);
    CHECK(out == 0uLL);

    CHECK(ui_host_table_borrow_matching(&t, match_id, &want, NULL) == &w);
    ui_host_table_end_borrow(&t, h);

    ui_host_borrow_end(NULL);
    UiHostBorrow empty = { 0 };
    ui_host_borrow_end(&empty);
    UiHostBorrow no_table = { .table = NULL, .handle = h, .ptr = &w };
    ui_host_borrow_end(&no_table);

    CHECK(ui_host_table_close(&t, h, NULL, NULL));
    CHECK(ui_host_table_borrow(&t, h) == NULL);
    fake_win_destroy(&w);
}

static void test_zero_and_invalid_handles(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    FakeWin w;
    fake_win_init(&w, 2, &t);
    uint64_t live = ui_host_table_alloc(&t, &w);
    CHECK(live != 0uLL);
    CHECK(ui_host_table_borrow(&t, live) == &w);

    const uint64_t bad[] = {
        0uLL,
        1uLL,
        (uint64_t)UI_MAX_WINDOWS,
        (1uLL << 32),
        (1uLL << 32) | (uint64_t)(UI_MAX_WINDOWS + 1u),
        (1uLL << 32) | 0xFFFFFFFFuLL,
        UINT64_MAX,
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        uint32_t slot = 999u;
        CHECK(!ui_host_table_decode(bad[i], &slot));
        CHECK(slot == 999u);
        CHECK(ui_host_table_borrow(&t, bad[i]) == NULL);
        CHECK(ui_host_table_release(&t, bad[i], NULL) == NULL);
        CHECK(!ui_host_table_close(&t, bad[i], NULL, NULL));
        ui_host_table_end_borrow(&t, bad[i]);
    }

    uint32_t slot = 999u;
    CHECK(ui_host_table_decode((1uLL << 32) | 1uLL, &slot));
    CHECK(slot == 0u);
    CHECK(ui_host_table_decode((7uLL << 32) | (uint64_t)UI_MAX_WINDOWS, &slot));
    CHECK(slot == UI_MAX_WINDOWS - 1u);

    // Valid-shaped handle pointing at an unoccupied slot.
    uint64_t empty_slot_h = (1uLL << 32) | 2uLL;
    CHECK(ui_host_table_borrow(&t, empty_slot_h) == NULL);
    CHECK(ui_host_table_release(&t, empty_slot_h, NULL) == NULL);
    CHECK(!ui_host_table_close(&t, empty_slot_h, NULL, NULL));
    ui_host_table_end_borrow(&t, empty_slot_h);

    CHECK(t.in_flight[0] == 1u);
    ui_host_table_end_borrow(&t, live);
    CHECK(ui_host_table_release(&t, live, NULL) == &w);
    fake_win_destroy(&w);
}

static void test_alloc_reuse_and_stale_generation(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    FakeWin a, b;
    fake_win_init(&a, 10, &t);
    fake_win_init(&b, 20, &t);

    uint64_t h1 = ui_host_table_alloc(&t, &a);
    uint32_t s1 = 999u;
    CHECK(ui_host_table_decode(h1, &s1));
    CHECK(s1 == 0u);
    CHECK((uint32_t)(h1 >> 32) != 0u);
    CHECK(ui_host_table_borrow(&t, h1) == &a);
    ui_host_table_end_borrow(&t, h1);

    CHECK(ui_host_table_release(&t, h1, NULL) == &a);
    // Double-release and post-release close/borrow guards.
    CHECK(ui_host_table_release(&t, h1, NULL) == NULL);
    CHECK(!ui_host_table_close(&t, h1, on_wake_check_unlocked, on_close_check_unlocked));
    CHECK(atomic_load(&a.wake_count) == 0);
    CHECK(atomic_load(&a.close_count) == 0);
    CHECK(ui_host_table_borrow(&t, h1) == NULL);

    uint64_t h2 = ui_host_table_alloc(&t, &b);
    uint32_t s2 = 999u;
    CHECK(ui_host_table_decode(h2, &s2));
    CHECK(s2 == s1);
    CHECK(h2 != h1);
    CHECK((uint32_t)(h2 >> 32) != (uint32_t)(h1 >> 32));

    // Stale and forged generations must not touch the reused slot.
    CHECK(ui_host_table_borrow(&t, h2) == &b);
    uint64_t forged = ((uint64_t)((uint32_t)(h2 >> 32) + 42u) << 32) | (uint64_t)(s2 + 1u);
    const uint64_t stale[] = { h1, forged };
    for (size_t i = 0; i < 2; i++) {
        CHECK(ui_host_table_borrow(&t, stale[i]) == NULL);
        CHECK(ui_host_table_release(&t, stale[i], NULL) == NULL);
        CHECK(!ui_host_table_close(&t, stale[i], NULL, NULL));
        ui_host_table_end_borrow(&t, stale[i]);
    }
    CHECK(t.in_flight[s2] == 1u);
    ui_host_table_end_borrow(&t, h2);
    CHECK(ui_host_table_release(&t, h2, NULL) == &b);

    fake_win_destroy(&a);
    fake_win_destroy(&b);
}

static void test_generation_wrap_skips_zero(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    int a = 1, b = 2, c = 3;

    t.next_gen = UINT32_MAX;
    uint64_t h1 = ui_host_table_alloc(&t, &a);
    CHECK((uint32_t)(h1 >> 32) == UINT32_MAX);
    CHECK(ui_host_table_release(&t, h1, NULL) == &a);

    uint64_t h2 = ui_host_table_alloc(&t, &b);
    CHECK((uint32_t)(h2 >> 32) == 1u);
    CHECK(ui_host_table_decode(h2, NULL));
    CHECK(ui_host_table_borrow(&t, h1) == NULL);
    CHECK(ui_host_table_release(&t, h2, NULL) == &b);

    t.next_gen = 0u;
    uint64_t h3 = ui_host_table_alloc(&t, &c);
    CHECK((uint32_t)(h3 >> 32) == 1u);
    CHECK(ui_host_table_release(&t, h3, NULL) == &c);
}

static void test_capacity_exhaustion(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    int objs[UI_MAX_WINDOWS + 1u];
    uint64_t handles[UI_MAX_WINDOWS];
    for (uint32_t i = 0; i < UI_MAX_WINDOWS; i++) {
        objs[i] = (int)i;
        handles[i] = ui_host_table_alloc(&t, &objs[i]);
        CHECK(handles[i] != 0uLL);
        for (uint32_t j = 0; j < i; j++) {
            CHECK(handles[i] != handles[j]);
        }
    }
    objs[UI_MAX_WINDOWS] = 999;
    CHECK(ui_host_table_alloc(&t, &objs[UI_MAX_WINDOWS]) == 0uLL);

    const uint32_t mid = UI_MAX_WINDOWS / 2u;
    uint64_t old_mid = handles[mid];
    CHECK(ui_host_table_release(&t, old_mid, NULL) == &objs[mid]);
    uint64_t new_mid = ui_host_table_alloc(&t, &objs[UI_MAX_WINDOWS]);
    CHECK(new_mid != 0uLL && new_mid != old_mid);
    uint32_t mid_slot = 999u;
    CHECK(ui_host_table_decode(new_mid, &mid_slot));
    CHECK(mid_slot == mid);
    CHECK(ui_host_table_alloc(&t, &objs[mid]) == 0uLL);
    handles[mid] = new_mid;

    for (uint32_t i = 0; i < UI_MAX_WINDOWS; i++) {
        void *want = (i == mid) ? &objs[UI_MAX_WINDOWS] : &objs[i];
        CHECK(ui_host_table_release(&t, handles[i], NULL) == want);
    }
    for (uint32_t i = 0; i < UI_MAX_WINDOWS; i++) {
        handles[i] = ui_host_table_alloc(&t, &objs[i]);
        CHECK(handles[i] != 0uLL);
    }
    for (uint32_t i = 0; i < UI_MAX_WINDOWS; i++) {
        CHECK(ui_host_table_release(&t, handles[i], NULL) == &objs[i]);
    }
}

typedef struct StrangerArg {
    UiHostTable *table;
    uint64_t handle;
} StrangerArg;

static void *stranger_end_borrow_thread(void *arg) {
    StrangerArg *a = (StrangerArg *)arg;
    ui_host_table_end_borrow(a->table, a->handle);
    return NULL;
}

static void test_borrow_counting_and_scoped_macro(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    int obj = 42;
    uint64_t h = ui_host_table_alloc(&t, &obj);
    CHECK(h != 0uLL);

    CHECK(ui_host_table_borrow(&t, h) == &obj);
    CHECK(ui_host_table_borrow(&t, h) == &obj);
    CHECK(ui_host_table_borrow(&t, h) == &obj);
    CHECK(t.in_flight[0] == 3u);
    CHECK(t.borrower_count[0] == 1u);

    // Another thread that does not hold a borrow cannot release ours.
    StrangerArg sa = { .table = &t, .handle = h };
    pthread_t th;
    CHECK(pthread_create(&th, NULL, stranger_end_borrow_thread, &sa) == 0);
    CHECK(pthread_join(th, NULL) == 0);
    CHECK(t.in_flight[0] == 3u);

    ui_host_table_end_borrow(&t, h);
    ui_host_table_end_borrow(&t, h);
    ui_host_table_end_borrow(&t, h);
    CHECK(t.in_flight[0] == 0u);
    CHECK(t.borrower_count[0] == 0u);

    // Extra end_borrow must not underflow.
    ui_host_table_end_borrow(&t, h);
    CHECK(t.in_flight[0] == 0u);

    // Scoped macro: automatic cleanup, early end without double-decrement, and invalid handle.
    {
        UI_HOST_BORROW(int, outer, &t, h);
        CHECK(outer == &obj);
        CHECK(t.in_flight[0] == 1u);
        {
            UI_HOST_BORROW(int, inner, &t, h);
            CHECK(inner == &obj);
            CHECK(t.in_flight[0] == 2u);
            UI_HOST_END_BORROW(inner);
            CHECK(inner == NULL);
            CHECK(t.in_flight[0] == 1u);
        }
        CHECK(t.in_flight[0] == 1u);
        {
            UI_HOST_BORROW(int, bad, &t, 0uLL);
            CHECK(bad == NULL);
        }
        CHECK(t.in_flight[0] == 1u);
    }
    CHECK(t.in_flight[0] == 0u);
    CHECK(ui_host_table_release(&t, h, NULL) == &obj);
}

static void test_reentrant_close_deferred_while_borrowed(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    FakeWin w;
    fake_win_init(&w, 77, &t);
    uint64_t h = ui_host_table_alloc(&t, &w);
    CHECK(h != 0uLL);

    // Fill remaining slots to verify a deferred-closing slot is not reused early.
    int fillers[UI_MAX_WINDOWS - 1u];
    uint64_t filler_h[UI_MAX_WINDOWS - 1u];
    for (uint32_t i = 0; i < UI_MAX_WINDOWS - 1u; i++) {
        fillers[i] = (int)i;
        filler_h[i] = ui_host_table_alloc(&t, &fillers[i]);
        CHECK(filler_h[i] != 0uLL);
    }

    CHECK(ui_host_table_borrow(&t, h) == &w);
    CHECK(ui_host_table_borrow(&t, h) == &w);

    CHECK(ui_host_table_close(&t, h, on_wake_check_unlocked, on_close_check_unlocked));
    CHECK(atomic_load(&w.wake_count) == 1);
    CHECK(w.wake_saw_unlocked);
    CHECK(atomic_load(&w.close_count) == 0);

    // While closing/deferred: no new borrows, no duplicate close/release, no slot reuse.
    CHECK(ui_host_table_borrow(&t, h) == NULL);
    CHECK(!ui_host_table_close(&t, h, on_wake_check_unlocked, on_close_check_unlocked));
    CHECK(ui_host_table_release(&t, h, on_wake_check_unlocked) == NULL);
    CHECK(atomic_load(&w.wake_count) == 1);
    CHECK(atomic_load(&w.close_count) == 0);
    int extra = 123;
    CHECK(ui_host_table_alloc(&t, &extra) == 0uLL);

    // Ending inner borrow does not yet trigger teardown.
    ui_host_table_end_borrow(&t, h);
    CHECK(atomic_load(&w.close_count) == 0);

    // Ending outermost borrow clears the slot and invokes close_fn unlocked exactly once.
    ui_host_table_end_borrow(&t, h);
    CHECK(atomic_load(&w.close_count) == 1);
    CHECK(w.close_saw_unlocked);

    uint64_t reused = ui_host_table_alloc(&t, &extra);
    CHECK(reused != 0uLL && reused != h);
    CHECK(ui_host_table_release(&t, reused, NULL) == &extra);
    for (uint32_t i = 0; i < UI_MAX_WINDOWS - 1u; i++) {
        CHECK(ui_host_table_release(&t, filler_h[i], NULL) == &fillers[i]);
    }
    fake_win_destroy(&w);

    // Re-entrant release() while borrowed returns NULL without freeing or deadlocking,
    // and ending the borrow clears the slot.
    FakeWin w2;
    fake_win_init(&w2, 78, &t);
    uint64_t h2 = ui_host_table_alloc(&t, &w2);
    CHECK(ui_host_table_borrow(&t, h2) == &w2);
    CHECK(ui_host_table_release(&t, h2, on_wake_check_unlocked) == NULL);
    CHECK(atomic_load(&w2.wake_count) == 1);
    CHECK(ui_host_table_borrow(&t, h2) == NULL);
    ui_host_table_end_borrow(&t, h2);
    CHECK(t.slots[0] == NULL && !t.closing[0] && !t.deferred[0]);
    fake_win_destroy(&w2);

    // Non-borrowed close() skips wake_fn and invokes close_fn immediately once.
    FakeWin w3;
    fake_win_init(&w3, 79, &t);
    uint64_t h3 = ui_host_table_alloc(&t, &w3);
    CHECK(ui_host_table_close(&t, h3, on_wake_check_unlocked, on_close_check_unlocked));
    CHECK(atomic_load(&w3.wake_count) == 0);
    CHECK(atomic_load(&w3.close_count) == 1);
    CHECK(w3.close_saw_unlocked);
    CHECK(!ui_host_table_close(&t, h3, on_wake_check_unlocked, on_close_check_unlocked));
    CHECK(atomic_load(&w3.close_count) == 1);
    fake_win_destroy(&w3);
}

static void test_for_each_and_borrow_matching(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    FakeWin ws[3];
    uint64_t hs[3];
    for (int i = 0; i < 3; i++) {
        fake_win_init(&ws[i], (i + 1) * 10, &t);
        hs[i] = ui_host_table_alloc(&t, &ws[i]);
        CHECK(hs[i] != 0uLL);
    }

    VisitCtx all = { .count = 0, .stop_at_id = -1, .sum = 0 };
    CHECK(!ui_host_table_for_each(&t, visit_collect, &all));
    CHECK(all.count == 3 && all.sum == 60);

    VisitCtx stop = { .count = 0, .stop_at_id = 20, .sum = 0 };
    CHECK(ui_host_table_for_each(&t, visit_collect, &stop));
    CHECK(stop.count == 2 && stop.sum == 30);

    int want = 20;
    uint64_t matched = 0uLL;
    CHECK(ui_host_table_borrow_matching(&t, match_id, &want, &matched) == &ws[1]);
    CHECK(matched == hs[1]);

    // Mark ws[1] closing while borrowed: for_each and borrow_matching must skip it.
    CHECK(ui_host_table_close(&t, hs[1], NULL, NULL));
    VisitCtx skip = { .count = 0, .stop_at_id = -1, .sum = 0 };
    CHECK(!ui_host_table_for_each(&t, visit_collect, &skip));
    CHECK(skip.count == 2 && skip.sum == 40);
    uint64_t miss = 0xCAFEuLL;
    CHECK(ui_host_table_borrow_matching(&t, match_id, &want, &miss) == NULL);
    CHECK(miss == 0uLL);

    ui_host_table_end_borrow(&t, hs[1]);
    CHECK(ui_host_table_release(&t, hs[0], NULL) == &ws[0]);
    CHECK(ui_host_table_release(&t, hs[2], NULL) == &ws[2]);
    for (int i = 0; i < 3; i++) fake_win_destroy(&ws[i]);
}

typedef struct RemoteBorrowArg {
    UiHostTable *table;
    uint64_t handle;
    FakeWin *win;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool borrowed;
    atomic_bool releasing;
    atomic_bool saw_closing_guards;
    atomic_bool saw_unclosed_before_end;
} RemoteBorrowArg;

static void *remote_borrow_worker(void *arg) {
    RemoteBorrowArg *a = (RemoteBorrowArg *)arg;
    void *p = ui_host_table_borrow(a->table, a->handle);
    pthread_mutex_lock(&a->mu);
    a->borrowed = (p == a->win);
    pthread_cond_signal(&a->cv);
    pthread_mutex_unlock(&a->mu);
    if (p != a->win) return NULL;

    pthread_mutex_lock(&a->win->mu);
    while (!a->win->woken) {
        pthread_cond_wait(&a->win->cv, &a->win->mu);
    }
    pthread_mutex_unlock(&a->win->mu);

    bool guarded = (ui_host_table_borrow(a->table, a->handle) == NULL) &&
                   (ui_host_table_release(a->table, a->handle, NULL) == NULL) &&
                   (!ui_host_table_close(a->table, a->handle, NULL, NULL));
    atomic_store(&a->saw_closing_guards, guarded);
    atomic_store(&a->saw_unclosed_before_end, atomic_load(&a->win->close_count) == 0);
    atomic_store(&a->releasing, true);
    ui_host_table_end_borrow(a->table, a->handle);
    return NULL;
}

static void test_cross_thread_drain(void) {
    // 1. release() wakes an active remote borrower and waits for it to finish.
    UiHostTable t = UI_HOST_TABLE_INIT;
    FakeWin w;
    fake_win_init(&w, 100, &t);
    uint64_t h = ui_host_table_alloc(&t, &w);

    RemoteBorrowArg a = { .table = &t, .handle = h, .win = &w, .borrowed = false };
    pthread_mutex_init(&a.mu, NULL);
    pthread_cond_init(&a.cv, NULL);
    atomic_init(&a.releasing, false);
    atomic_init(&a.saw_closing_guards, false);
    atomic_init(&a.saw_unclosed_before_end, false);

    pthread_t th;
    CHECK(pthread_create(&th, NULL, remote_borrow_worker, &a) == 0);
    pthread_mutex_lock(&a.mu);
    while (!a.borrowed) pthread_cond_wait(&a.cv, &a.mu);
    pthread_mutex_unlock(&a.mu);

    CHECK(ui_host_table_release(&t, h, on_wake_check_unlocked) == &w);
    CHECK(atomic_load(&a.releasing));
    CHECK(atomic_load(&a.saw_closing_guards));
    CHECK(atomic_load(&w.wake_count) == 1);
    CHECK(w.wake_saw_unlocked);
    CHECK(pthread_join(th, NULL) == 0);
    pthread_cond_destroy(&a.cv);
    pthread_mutex_destroy(&a.mu);
    fake_win_destroy(&w);

    // 2. Deferred close() on the closer thread drains a concurrent remote borrower on end_borrow().
    FakeWin w2;
    fake_win_init(&w2, 101, &t);
    uint64_t h2 = ui_host_table_alloc(&t, &w2);
    CHECK(ui_host_table_borrow(&t, h2) == &w2);

    RemoteBorrowArg a2 = { .table = &t, .handle = h2, .win = &w2, .borrowed = false };
    pthread_mutex_init(&a2.mu, NULL);
    pthread_cond_init(&a2.cv, NULL);
    atomic_init(&a2.releasing, false);
    atomic_init(&a2.saw_closing_guards, false);
    atomic_init(&a2.saw_unclosed_before_end, false);

    CHECK(pthread_create(&th, NULL, remote_borrow_worker, &a2) == 0);
    pthread_mutex_lock(&a2.mu);
    while (!a2.borrowed) pthread_cond_wait(&a2.cv, &a2.mu);
    pthread_mutex_unlock(&a2.mu);

    CHECK(ui_host_table_close(&t, h2, on_wake_check_unlocked, on_close_check_unlocked));
    CHECK(atomic_load(&w2.close_count) == 0);
    ui_host_table_end_borrow(&t, h2);
    CHECK(atomic_load(&a2.releasing));
    CHECK(atomic_load(&a2.saw_unclosed_before_end));
    CHECK(atomic_load(&w2.close_count) == 1);
    CHECK(w2.close_saw_unlocked);
    CHECK(pthread_join(th, NULL) == 0);
    pthread_cond_destroy(&a2.cv);
    pthread_mutex_destroy(&a2.mu);
    fake_win_destroy(&w2);
}

#define OVERFLOW_THREADS (UI_HOST_INLINE_BORROWERS + 3u)

typedef struct OverflowShared {
    UiHostTable *table;
    uint64_t handle;
    void *expected;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint32_t ready;
    bool go_release;
    atomic_int bad;
} OverflowShared;

static void *overflow_worker(void *arg) {
    OverflowShared *s = (OverflowShared *)arg;
    void *p1 = ui_host_table_borrow(s->table, s->handle);
    void *p2 = ui_host_table_borrow(s->table, s->handle);
    if (p1 != s->expected || p2 != s->expected) atomic_fetch_add(&s->bad, 1);

    pthread_mutex_lock(&s->mu);
    s->ready++;
    pthread_cond_broadcast(&s->cv);
    while (!s->go_release) pthread_cond_wait(&s->cv, &s->mu);
    pthread_mutex_unlock(&s->mu);

    ui_host_table_end_borrow(s->table, s->handle);
    ui_host_table_end_borrow(s->table, s->handle);
    // Extra end_borrow after exiting must not disturb sibling threads.
    ui_host_table_end_borrow(s->table, s->handle);
    return NULL;
}

static void test_extra_borrowers_overflow(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    int obj = 55;
    uint64_t h = ui_host_table_alloc(&t, &obj);
    CHECK(h != 0uLL);

    OverflowShared s = { .table = &t, .handle = h, .expected = &obj, .ready = 0u, .go_release = false };
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.cv, NULL);
    atomic_init(&s.bad, 0);

    pthread_t th[OVERFLOW_THREADS];
    for (uint32_t i = 0; i < OVERFLOW_THREADS; i++) {
        CHECK(pthread_create(&th[i], NULL, overflow_worker, &s) == 0);
    }
    pthread_mutex_lock(&s.mu);
    while (s.ready < OVERFLOW_THREADS) pthread_cond_wait(&s.cv, &s.mu);
    pthread_mutex_unlock(&s.mu);

    ui_host_table_lock(&t);
    CHECK(t.in_flight[0] == OVERFLOW_THREADS * 2u);
    CHECK(t.borrower_count[0] == UI_HOST_INLINE_BORROWERS);
    CHECK(t.extra_borrowers[0] != NULL);
    ui_host_table_unlock(&t);

    pthread_mutex_lock(&s.mu);
    s.go_release = true;
    pthread_cond_broadcast(&s.cv);
    pthread_mutex_unlock(&s.mu);

    for (uint32_t i = 0; i < OVERFLOW_THREADS; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
    }
    CHECK(atomic_load(&s.bad) == 0);
    CHECK(t.in_flight[0] == 0u);
    CHECK(t.borrower_count[0] == 0u);
    CHECK(t.extra_borrowers[0] == NULL);
    CHECK(ui_host_table_release(&t, h, NULL) == &obj);

    pthread_cond_destroy(&s.cv);
    pthread_mutex_destroy(&s.mu);
}

static void test_counter_saturation_guards(void) {
    UiHostTable t = UI_HOST_TABLE_INIT;
    int obj = 88;
    uint64_t h = ui_host_table_alloc(&t, &obj);
    CHECK(h != 0uLL);

    t.in_flight[0] = UINT32_MAX;
    CHECK(ui_host_table_borrow(&t, h) == NULL);
    CHECK(t.in_flight[0] == UINT32_MAX);
    CHECK(t.borrower_count[0] == 0u);
    t.in_flight[0] = 0u;

    CHECK(ui_host_table_borrow(&t, h) == &obj);
    t.borrowers[0][0].depth = UINT32_MAX;
    CHECK(ui_host_table_borrow(&t, h) == NULL);
    CHECK(t.borrowers[0][0].depth == UINT32_MAX);
    CHECK(t.in_flight[0] == 1u);
    t.borrowers[0][0].depth = 1u;
    ui_host_table_end_borrow(&t, h);
    CHECK(ui_host_table_release(&t, h, NULL) == &obj);
}

int main(void) {
    struct {
        const char *name;
        void (*fn)(void);
    } cases[] = {
        { "null_guards", test_null_guards },
        { "zero_and_invalid_handles", test_zero_and_invalid_handles },
        { "alloc_reuse_and_stale_generation", test_alloc_reuse_and_stale_generation },
        { "generation_wrap_skips_zero", test_generation_wrap_skips_zero },
        { "capacity_exhaustion", test_capacity_exhaustion },
        { "borrow_counting_and_scoped_macro", test_borrow_counting_and_scoped_macro },
        { "reentrant_close_deferred_while_borrowed", test_reentrant_close_deferred_while_borrowed },
        { "for_each_and_borrow_matching", test_for_each_and_borrow_matching },
        { "cross_thread_drain", test_cross_thread_drain },
        { "extra_borrowers_overflow", test_extra_borrowers_overflow },
        { "counter_saturation_guards", test_counter_saturation_guards },
    };
    size_t total = sizeof(cases) / sizeof(cases[0]);
    size_t passed = 0;
    for (size_t i = 0; i < total; i++) {
        int before = g_failures;
        cases[i].fn();
        if (g_failures == before) {
            passed++;
        } else {
            fprintf(stderr, "CASE FAILED: %s\n", cases[i].name);
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "ui_host_table: %zu/%zu cases passed (%d failures)\n", passed, total, g_failures);
        return 1;
    }
    printf("ui_host_table: %zu/%zu cases passed\n", passed, total);
    return 0;
}
