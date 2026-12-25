// What every src/mac module shares with Blood: the marker of an exported entry point and the
// last-error text.
//
// Every src/mac `.m` hides its symbols by default: after its includes it says
// `#pragma GCC visibility push(hidden)` (the in-source `-fvisibility=hidden`, a flag Blood's
// manifest does not pass through `c_flags`). `BLOODSHOT_EXPORT` on a `bloodshot_*` function is then
// what puts it in the C ABI Blood binds (`ffi.symbols` in src/package.blood), and a `bs_*` helper
// shared between two files is visible to the files linked with it and to nothing else. The pragma
// stays below the includes so that it never hides a system declaration.
//
// A module reports a failure by keeping a NUL-terminated message in a fixed buffer under its own
// lock; its `bloodshot_*_last_error` copies that message out into a Blood `mut [u8]`.

#ifndef BLOODSHOT_ERR_SHARED_H
#define BLOODSHOT_ERR_SHARED_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BLOODSHOT_EXPORT __attribute__((visibility("default")))

// Shared byte capacity for native last-error buffers, matching `HOST_ERR_CAP` in src/host/host.blood.
enum { BS_ERROR_CAP = 1024 };

// Stores `msg` in `err_buf`, truncated to fit; NULL clears it.
static inline void bs_err_set(char *err_buf, size_t err_cap, const char *msg) {
    snprintf(err_buf, err_cap, "%s", msg ? msg : "");
}

// Copies the text in `err_buf` into `out` (no terminator) and returns the bytes written.
static inline uint64_t bs_err_copy(const char *err_buf, size_t err_cap, uint8_t *out_ptr, uint64_t out_len) {
    if (!out_ptr || out_len == 0uLL) return 0uLL;
    size_t n = strnlen(err_buf, err_cap);
    if (n > (size_t)out_len) n = (size_t)out_len;
    memcpy(out_ptr, err_buf, n);
    return (uint64_t)n;
}

#endif