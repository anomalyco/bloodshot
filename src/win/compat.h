// Windows shims for the bloodshot C that Linux and macOS get from POSIX.
//
// Only the seams the shared src/linux C files cross are named here:
//   - `pthread_once` backed by InitOnceExecuteOnce in src/win/rows.c, so waiters sleep in the
//     kernel instead of spinning while another thread builds a lookup table.
//   - `pthread_key_*` backed by FlsAlloc/FlsGetValue/FlsSetValue/FlsFree in src/win/rows.c, with
//     per-thread destructor callbacks on thread exit (FLS clears the slot after invoking the
//     callback, and FlsFree also invokes it for any remaining live non-NULL slot).
//   - `uint`, which the POSIX hosts get from <sys/types.h> (pulled in by pthread.h) and the
//     Windows SDK has no typedef for; the stamp math is written in shader types.
//
// This header stays free of <windows.h> so the shared C files avoid Win32 macro collisions and
// keep their math bit-for-bit identical to the Linux reference.
#ifndef BLOODSHOT_WIN_COMPAT_H
#define BLOODSHOT_WIN_COMPAT_H

#ifdef _WIN32

#include <stdint.h>

// Matches INIT_ONCE layout (verified by static_assert in src/win/rows.c).
typedef struct {
    void *ptr;
} pthread_once_t;

#define PTHREAD_ONCE_INIT {0}

// Matches FLS slot index DWORD (verified by static_assert in src/win/rows.c).
typedef uint32_t pthread_key_t;

#pragma GCC visibility push(hidden)
int bs_win_once(pthread_once_t *once, void (*fn)(void));
int bs_win_tls_create(pthread_key_t *key, void (*dtor)(void *));
int bs_win_tls_delete(pthread_key_t key);
void *bs_win_tls_get(pthread_key_t key);
int bs_win_tls_set(pthread_key_t key, const void *value);
#pragma GCC visibility pop

static inline int pthread_once(pthread_once_t *once, void (*fn)(void)) {
    return bs_win_once(once, fn);
}

static inline int pthread_key_create(pthread_key_t *key, void (*dtor)(void *)) {
    return bs_win_tls_create(key, dtor);
}

static inline int pthread_key_delete(pthread_key_t key) {
    return bs_win_tls_delete(key);
}

static inline void *pthread_getspecific(pthread_key_t key) {
    return bs_win_tls_get(key);
}

static inline int pthread_setspecific(pthread_key_t key, const void *value) {
    return bs_win_tls_set(key, value);
}

#ifndef BS_WIN_HAVE_UINT
#define BS_WIN_HAVE_UINT 1
typedef unsigned int uint;
#endif

#endif // _WIN32

#endif // BLOODSHOT_WIN_COMPAT_H
