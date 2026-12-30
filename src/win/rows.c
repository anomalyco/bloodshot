// Persistent Win32 worker team with chunked work stealing over independent rows,
// plus the InitOnceExecuteOnce and FLS TLS shims declared in src/win/compat.h.
// The calling thread joins the job; concurrent or re-entrant callers fall back
// to transient threads so a caller never deadlocks or loses parallelism.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "../linux/rows.h"
#include "compat.h"
#include <windows.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

static_assert(sizeof(pthread_once_t) == sizeof(INIT_ONCE), "pthread_once_t size must match INIT_ONCE");
static_assert(alignof(pthread_once_t) == alignof(INIT_ONCE), "pthread_once_t alignment must match INIT_ONCE");
static_assert(sizeof(pthread_key_t) == sizeof(DWORD), "pthread_key_t size must match DWORD");

typedef struct {
  void (*fn)(void);
} OnceCall;

static BOOL CALLBACK once_trampoline(PINIT_ONCE once, PVOID param, PVOID *context) {
  (void)once;
  (void)context;
  ((const OnceCall *)param)->fn();
  return TRUE;
}

int bs_win_once(pthread_once_t *once, void (*fn)(void)) {
  if (!once || !fn) return EINVAL;
  OnceCall call = {.fn = fn};
  return InitOnceExecuteOnce((PINIT_ONCE)once, once_trampoline, &call, NULL) ? 0 : EAGAIN;
}

int bs_win_tls_create(pthread_key_t *key, void (*dtor)(void *)) {
  if (!key) return EINVAL;
  DWORD slot = FlsAlloc(dtor);
  if (slot == FLS_OUT_OF_INDEXES) return EAGAIN;
  *key = (pthread_key_t)slot;
  return 0;
}

int bs_win_tls_delete(pthread_key_t key) {
  return FlsFree((DWORD)key) ? 0 : EINVAL;
}

void *bs_win_tls_get(pthread_key_t key) {
  return FlsGetValue((DWORD)key);
}

int bs_win_tls_set(pthread_key_t key, const void *value) {
  return FlsSetValue((DWORD)key, (PVOID)(uintptr_t)value) ? 0 : EINVAL;
}

typedef struct {
  _Atomic uint64_t next;
  unsigned count, chunk;
  RowFn fn;
  void *context;
} Rows;

static unsigned cpu_budget(void) {
  static _Atomic unsigned cached;
  unsigned n = atomic_load_explicit(&cached, memory_order_relaxed);
  if (n) return n;
  unsigned detected = 0;
  DWORD_PTR proc_mask = 0, sys_mask = 0;
  if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask)
    detected = (unsigned)__builtin_popcountll((unsigned long long)proc_mask);
  if (!detected) detected = (unsigned)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
  n = detected > 1u ? (detected > 32u ? 32u : detected) : 1u;
  atomic_store_explicit(&cached, n, memory_order_relaxed);
  return n;
}

static void drain(Rows *q) {
  const uint64_t count = q->count, chunk = q->chunk;
  for (;;) {
    uint64_t start = atomic_fetch_add_explicit(&q->next, chunk, memory_order_relaxed);
    if (start >= count) break;
    uint64_t end = start + chunk < count ? start + chunk : count;
    for (uint64_t y = start; y < end; y++)
      q->fn(q->context, (unsigned)y);
  }
}

static DWORD WINAPI transient_worker(LPVOID ptr) {
  drain(ptr);
  return 0;
}

typedef struct {
  SRWLOCK mu;
  CONDITION_VARIABLE start_cv, done_cv;
  HANDLE threads[31];
  unsigned nworkers, active;
  uint64_t gen;
  bool init, stop;
  Rows *job;
  atomic_bool busy;
} Pool;

static Pool pool = {
  .mu = SRWLOCK_INIT,
  .start_cv = CONDITION_VARIABLE_INIT,
  .done_cv = CONDITION_VARIABLE_INIT,
};

static DWORD WINAPI pool_worker(LPVOID ptr) {
  (void)ptr;
  uint64_t seen = 0;
  for (;;) {
    AcquireSRWLockExclusive(&pool.mu);
    while (!pool.stop && pool.gen == seen)
      SleepConditionVariableSRW(&pool.start_cv, &pool.mu, INFINITE, 0);
    if (pool.stop) {
      ReleaseSRWLockExclusive(&pool.mu);
      return 0;
    }
    seen = pool.gen;
    Rows *q = pool.job;
    ReleaseSRWLockExclusive(&pool.mu);
    drain(q);
    AcquireSRWLockExclusive(&pool.mu);
    if (--pool.active == 0) WakeConditionVariable(&pool.done_cv);
    ReleaseSRWLockExclusive(&pool.mu);
  }
}

static void pool_shutdown(void) {
  if (atomic_exchange_explicit(&pool.busy, true, memory_order_acquire)) return;
  AcquireSRWLockExclusive(&pool.mu);
  pool.stop = true;
  unsigned n = pool.nworkers;
  HANDLE handles[31];
  for (unsigned i = 0; i < n; i++) {
    handles[i] = pool.threads[i];
    pool.threads[i] = NULL;
  }
  pool.nworkers = 0;
  if (n) WakeAllConditionVariable(&pool.start_cv);
  ReleaseSRWLockExclusive(&pool.mu);
  atomic_store_explicit(&pool.busy, false, memory_order_release);
  if (!n) return;
  WaitForMultipleObjects(n, handles, TRUE, INFINITE);
  for (unsigned i = 0; i < n; i++)
    CloseHandle(handles[i]);
}

static void pool_ensure(unsigned want) {
  if (pool.init) return;
  pool.init = true;
  atexit(pool_shutdown);
  for (unsigned i = 0; i < want && i < 31u; i++) {
    HANDLE h = CreateThread(NULL, 0, pool_worker, NULL, 0, NULL);
    if (!h) break;
    pool.threads[pool.nworkers++] = h;
  }
}

unsigned bs_rows_cpus(void) { return cpu_budget(); }

void bs_rows(unsigned count, RowFn fn, void *context) {
  if (!count) return;
  unsigned budget = cpu_budget();
  if (count == 1u || budget <= 1u) {
    for (unsigned y = 0; y < count; y++)
      fn(context, y);
    return;
  }
  unsigned chunk = count / (budget * 8u);
  if (chunk < 1u) chunk = 1u;
  if (chunk > 8u) chunk = 8u;
  Rows q = {.count = count, .chunk = chunk, .fn = fn, .context = context};
  if (!atomic_exchange_explicit(&pool.busy, true, memory_order_acquire)) {
    AcquireSRWLockExclusive(&pool.mu);
    if (!pool.stop) {
      pool_ensure(budget - 1u);
      unsigned nw = pool.nworkers;
      if (nw) {
        pool.job = &q;
        pool.active = nw;
        pool.gen++;
        WakeAllConditionVariable(&pool.start_cv);
        ReleaseSRWLockExclusive(&pool.mu);
        drain(&q);
        AcquireSRWLockExclusive(&pool.mu);
        while (pool.active)
          SleepConditionVariableSRW(&pool.done_cv, &pool.mu, INFINITE, 0);
        ReleaseSRWLockExclusive(&pool.mu);
        atomic_store_explicit(&pool.busy, false, memory_order_release);
        return;
      }
    }
    ReleaseSRWLockExclusive(&pool.mu);
    atomic_store_explicit(&pool.busy, false, memory_order_release);
  }
  HANDLE team[31];
  unsigned used = 0;
  while (used < 31u && used + 1u < count && budget > used + 1u) {
    HANDLE h = CreateThread(NULL, 0, transient_worker, &q, 0, NULL);
    if (!h) break;
    team[used++] = h;
  }
  drain(&q);
  if (used) {
    WaitForMultipleObjects(used, team, TRUE, INFINITE);
    for (unsigned j = 0; j < used; j++)
      CloseHandle(team[j]);
  }
}
