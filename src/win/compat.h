// Windows shims for the bloodshot C that Linux and macOS get from POSIX.
//
// Only the seams the shared src/linux C files cross are named here:
//   - `pthread_once` over the C11 atomics the C23 compiler already provides, so `water.h`'s
//     `static pthread_once_t once = PTHREAD_ONCE_INIT;` keeps working unchanged.
//   - `uint`, which the POSIX hosts get from <sys/types.h> (pulled in by pthread.h) and the
//     Windows SDK has no typedef for; the stamp math is written in shader types.
//
// Nothing here allocates, and nothing calls the Windows API: the shared C files stay free of
// <windows.h> so their math is bit-for-bit the Linux reference.
#ifndef BLOODSHOT_WIN_COMPAT_H
#define BLOODSHOT_WIN_COMPAT_H

#ifdef _WIN32

#include <stdatomic.h>

// `pthread_once` for a static `pthread_once_t`: the first caller runs `fn`, the rest wait for it.
// A C23 atomic is all the state needed; the Windows thread pool is never entered from a draw.
typedef struct {
    _Atomic int state; // 0 idle, 1 running, 2 done
} pthread_once_t;

#define PTHREAD_ONCE_INIT {0}

static inline int pthread_once(pthread_once_t *once, void (*fn)(void)) {
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&once->state, &expected, 1,
                                                memory_order_acq_rel, memory_order_acquire)) {
        fn();
        atomic_store_explicit(&once->state, 2, memory_order_release);
        return 0;
    }
    // A second thread waits for the one that won the CAS instead of racing its writes.
    while (atomic_load_explicit(&once->state, memory_order_acquire) != 2) {
    }
    return 0;
}

#ifndef BS_WIN_HAVE_UINT
#define BS_WIN_HAVE_UINT 1
typedef unsigned int uint;
#endif

#endif // _WIN32

#endif // BLOODSHOT_WIN_COMPAT_H
