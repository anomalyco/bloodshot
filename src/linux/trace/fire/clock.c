// Keep a worker team only for the duration of the solve. Each phase ends
// at a barrier, even for the idle slices. Workers never drive a film clock.
#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sched.h>
#elif !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif
#include "clock.h"
#include <stdatomic.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#include <pthread.h>
#endif

typedef struct {
  Fire *f;
#ifdef _WIN32
  SRWLOCK start;
  SYNCHRONIZATION_BARRIER barrier;
#else
  pthread_mutex_t start;
  pthread_barrier_t barrier;
#endif
  unsigned count,first,last;
  size_t bytes;
} Team;
typedef struct {
  Team *team;
  unsigned id;
} Worker;
static unsigned cpu_budget(void) {
  static _Atomic unsigned cached;
  unsigned n=atomic_load_explicit(&cached,memory_order_relaxed);
  if (n) return n;
  long detected=0;
#ifdef _WIN32
  DWORD_PTR proc_mask=0,sys_mask=0;
  if (GetProcessAffinityMask(GetCurrentProcess(),&proc_mask,&sys_mask) && proc_mask)
    detected=(long)__builtin_popcountll((unsigned long long)proc_mask);
  if (detected<=0) detected=(long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0,sizeof set,&set)==0) detected=CPU_COUNT(&set);
#endif
  if (detected<=0) detected=sysconf(_SC_NPROCESSORS_ONLN);
#endif
  n=detected>1 ? (detected>16 ? 16u : (unsigned)detected) : 1u;
  atomic_store_explicit(&cached,n,memory_order_relaxed);
  return n;
}
static void sync_phase(Team *team) {
#ifdef _WIN32
  if (team->count>1) EnterSynchronizationBarrier(&team->barrier,0);
#else
  if (team->count>1) pthread_barrier_wait(&team->barrier);
#endif
}
static void run_slice(Team *t,unsigned id) {
  Fire *f=t->f;
  unsigned z=f->box.n.z;
  Slab s={.f=f,.begin=z*id/t->count,.end=z*(id+1)/t->count};
  for (s.tick=t->first;s.tick<=t->last;s.tick++) {
    s.before=f->state+((s.tick-1)&1); s.after=f->state+(s.tick&1);
    fire_predict(&s); sync_phase(t);
    fire_react(&s); sync_phase(t);
    fire_rhs(&s); sync_phase(t);
    for (unsigned k=0;k<12;k++) {
      fire_pressure(&s,k);
      sync_phase(t);
    }
    fire_project(&s); sync_phase(t);
    if (!id && f->limit && !(s.tick%Period)) {
      unsigned j=(s.tick/Period)%f->limit;
      if (!f->saved[j].block) f->saved[j].block=malloc(t->bytes);
      if (f->saved[j].block) {
        memcpy(f->saved[j].block,s.after->block,t->bytes);
        f->tick[j]=s.tick;
      }
    }
    // The new state remains read-only through the *next* prediction.
    // Its barrier protects the copy, even without a second one here.
  }
}
#ifdef _WIN32
static DWORD WINAPI worker(LPVOID ptr) {
  Worker w=*(Worker *)ptr;
  Team *t=w.team;
  AcquireSRWLockExclusive(&t->start);
  ReleaseSRWLockExclusive(&t->start);
  if (w.id<t->count) run_slice(t,w.id);
  return 0;
}
#else
static void *worker(void *ptr) {
  Worker w=*(Worker *)ptr;
  Team *t=w.team;
  pthread_mutex_lock(&t->start);
  pthread_mutex_unlock(&t->start);
  if (w.id<t->count) run_slice(t,w.id);
  return NULL;
}
#endif
const char *fire_advance(Fire *f,unsigned end) {
  if (f->step==end) return NULL;
  size_t bytes=(4+f->fuel+f->ash)*sizeof(V4)*volume(f->box.n);
  // A checkpoint stores one integer tick. If the target is fractional
  // we need the last TWO ticks; restart strictly before ceil(target).
  unsigned first=f->step<end ? f->step : 0;
  const V4 *checkpoint=NULL;
  for (unsigned j=0;j<f->limit;j++) if (first<f->tick[j] && f->tick[j]<end) {
    first=f->tick[j]; checkpoint=f->saved[j].block;
  }
  if (checkpoint || first!=f->step) {
    memset(f->state[0].block,0,bytes);
    memset(f->state[1].block,0,bytes);
    if (checkpoint) memcpy(f->state[first&1].block,checkpoint,bytes);
    f->step=first;
  }
  if (!end) return NULL;
  unsigned cap=f->box.n.z<16 ? f->box.n.z : 16;
  unsigned workers=cpu_budget();
  if (workers>cap) workers=cap;
  if (workers<1) workers=1;
  Team team={.f=f,.count=1,.first=first+1,.last=end,.bytes=bytes};
  if (workers==1) {
    run_slice(&team,0);
    f->step=end;
    return NULL;
  }
#ifdef _WIN32
  InitializeSRWLock(&team.start);
  AcquireSRWLockExclusive(&team.start);
  Worker jobs[16]={{&team,0}};
  HANDLE threads[16]={0};
  for (unsigned j=1;j<workers;j++) {
    jobs[j]=(Worker){&team,j};
    threads[j]=CreateThread(NULL,0,worker,jobs+j,0,NULL);
    if (!threads[j]) break;
    team.count++;
  }
  unsigned running=team.count;
  if (running>1 && !InitializeSynchronizationBarrier(&team.barrier,(LONG)running,-1)) team.count=1;
  ReleaseSRWLockExclusive(&team.start);
  worker(jobs);
  if (running>1) {
    WaitForMultipleObjects(running-1,threads+1,TRUE,INFINITE);
    for (unsigned i=1;i<running;i++)
      CloseHandle(threads[i]);
  }
  if (team.count>1) DeleteSynchronizationBarrier(&team.barrier);
#else
  if (pthread_mutex_init(&team.start,NULL)) return "Scene3D cannot start fluid solve";
  pthread_mutex_lock(&team.start);
  Worker jobs[16]={{&team,0}};
  pthread_t threads[16];
  for (unsigned j=1;j<workers;j++) {
    jobs[j]=(Worker){&team,j};
    if (pthread_create(threads+j,NULL,worker,jobs+j)) break;
    team.count++;
  }
  unsigned running=team.count;
  if (running>1 && pthread_barrier_init(&team.barrier,NULL,running)) team.count=1;
  pthread_mutex_unlock(&team.start);
  worker(jobs);
  for (unsigned i=1;i<running;i++)
    pthread_join(threads[i],NULL);
  if (team.count>1) pthread_barrier_destroy(&team.barrier);
  pthread_mutex_destroy(&team.start);
#endif
  f->step=end;
  return NULL;
}
