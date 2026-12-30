// Persistent worker team with chunked work stealing over independent rows.
// The calling thread joins the job; concurrent/re-entrant callers fall back
// to transient threads so a caller never deadlocks or loses parallelism.
#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#endif
#include "rows.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct {
  atomic_ulong next;
  unsigned count, chunk;
  RowFn fn;
  void *context;
} Rows;

static unsigned cpu_budget(void) {
  static _Atomic unsigned cached;
  unsigned n = atomic_load_explicit(&cached, memory_order_relaxed);
  if (n) return n;
  long detected = 0;
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof set, &set) == 0) detected = CPU_COUNT(&set);
#endif
  if (detected <= 0) detected = sysconf(_SC_NPROCESSORS_ONLN);
  n = detected > 1 ? (detected > 32 ? 32u : (unsigned)detected) : 1u;
  atomic_store_explicit(&cached, n, memory_order_relaxed);
  return n;
}

static void drain(Rows *q) {
  const unsigned count = q->count, chunk = q->chunk;
  for (;;) {
    unsigned long start = atomic_fetch_add_explicit(&q->next, chunk, memory_order_relaxed);
    if (start >= count) break;
    unsigned long end = start + chunk < count ? start + chunk : count;
    for (unsigned long y = start; y < end; y++)
      q->fn(q->context, (unsigned)y);
  }
}

static void *transient_worker(void *ptr) {
  drain(ptr);
  return NULL;
}

typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t start_cv, done_cv;
  pthread_t threads[31];
  unsigned nworkers, active;
  uint64_t gen;
  bool init, stop;
  Rows *job;
  atomic_bool busy;
} Pool;

static Pool pool = {
  .mu = PTHREAD_MUTEX_INITIALIZER,
  .start_cv = PTHREAD_COND_INITIALIZER,
  .done_cv = PTHREAD_COND_INITIALIZER,
};

static void *pool_worker(void *ptr) {
  (void)ptr;
  uint64_t seen = 0;
  for (;;) {
    pthread_mutex_lock(&pool.mu);
    while (!pool.stop && pool.gen == seen) pthread_cond_wait(&pool.start_cv, &pool.mu);
    if (pool.stop) {
      pthread_mutex_unlock(&pool.mu);
      return NULL;
    }
    seen = pool.gen;
    Rows *q = pool.job;
    pthread_mutex_unlock(&pool.mu);
    drain(q);
    pthread_mutex_lock(&pool.mu);
    if (--pool.active == 0) pthread_cond_signal(&pool.done_cv);
    pthread_mutex_unlock(&pool.mu);
  }
}

static void pool_shutdown(void) {
  if (atomic_load_explicit(&pool.busy, memory_order_acquire)) return;
  pthread_mutex_lock(&pool.mu);
  if (!pool.nworkers) {
    pthread_mutex_unlock(&pool.mu);
    return;
  }
  pool.stop = true;
  unsigned n = pool.nworkers;
  pool.nworkers = 0;
  pthread_cond_broadcast(&pool.start_cv);
  pthread_mutex_unlock(&pool.mu);
  for (unsigned i = 0; i < n; i++)
    pthread_join(pool.threads[i], NULL);
}

static void pool_fork_prepare(void) { pthread_mutex_lock(&pool.mu); }
static void pool_fork_parent(void) { pthread_mutex_unlock(&pool.mu); }
static void pool_fork_child(void) {
  pthread_mutex_init(&pool.mu, NULL);
  pthread_cond_init(&pool.start_cv, NULL);
  pthread_cond_init(&pool.done_cv, NULL);
  pool.nworkers = 0;
  pool.active = 0;
  pool.gen = 0;
  pool.init = false;
  pool.stop = false;
  pool.job = NULL;
  atomic_store_explicit(&pool.busy, false, memory_order_relaxed);
}

static void pool_ensure(unsigned want) {
  if (pool.init) return;
  pool.init = true;
  static bool hooks;
  if (!hooks) {
    hooks = true;
    pthread_atfork(pool_fork_prepare, pool_fork_parent, pool_fork_child);
    atexit(pool_shutdown);
  }
  for (unsigned i = 0; i < want && i < 31; i++) {
    if (pthread_create(pool.threads + i, NULL, pool_worker, NULL)) break;
    pool.nworkers++;
  }
}

unsigned bs_rows_cpus(void) { return cpu_budget(); }

void bs_rows(unsigned count, RowFn fn, void *context) {
  if (!count) return;
  unsigned budget = cpu_budget();
  if (count == 1 || budget <= 1) {
    for (unsigned y = 0; y < count; y++)
      fn(context, y);
    return;
  }
  unsigned chunk = count / (budget * 8u);
  if (chunk < 1u) chunk = 1u;
  if (chunk > 8u) chunk = 8u;
  Rows q = {.count = count, .chunk = chunk, .fn = fn, .context = context};
  if (!atomic_exchange_explicit(&pool.busy, true, memory_order_acquire)) {
    pthread_mutex_lock(&pool.mu);
    if (!pool.stop) {
      pool_ensure(budget - 1u);
      unsigned nw = pool.nworkers;
      if (nw) {
        pool.job = &q;
        pool.active = nw;
        pool.gen++;
        pthread_cond_broadcast(&pool.start_cv);
        pthread_mutex_unlock(&pool.mu);
        drain(&q);
        pthread_mutex_lock(&pool.mu);
        while (pool.active) pthread_cond_wait(&pool.done_cv, &pool.mu);
        pthread_mutex_unlock(&pool.mu);
        atomic_store_explicit(&pool.busy, false, memory_order_release);
        return;
      }
    }
    pthread_mutex_unlock(&pool.mu);
    atomic_store_explicit(&pool.busy, false, memory_order_release);
  }
  pthread_t team[31];
  unsigned used = 0;
  while (used < 31 && used + 1 < count && budget > used + 1) {
    if (pthread_create(team + used, NULL, transient_worker, &q)) break;
    used++;
  }
  drain(&q);
  for (unsigned j = 0; j < used; j++)
    pthread_join(team[j], NULL);
}
