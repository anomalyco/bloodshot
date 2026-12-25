// The media decoders' shared last error and NSError text: see media_shared.h.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "media_shared.h"

#include <pthread.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

static pthread_mutex_t g_media_err_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_media_last_err[BS_ERROR_CAP];

NSString *bs_ns_error_text(NSString *prefix, NSError *err) {
    if (!err || err.localizedDescription.length == 0) return prefix;
    if (err.localizedFailureReason.length > 0) {
        return [NSString stringWithFormat:@"%@: %@ (%@, code=%ld)",
            prefix, err.localizedDescription, err.localizedFailureReason, (long)err.code];
    }
    return [NSString stringWithFormat:@"%@: %@ (code=%ld)", prefix, err.localizedDescription, (long)err.code];
}

void bs_media_set_error(const char *msg) {
    pthread_mutex_lock(&g_media_err_mu);
    bs_err_set(g_media_last_err, sizeof(g_media_last_err), msg);
    pthread_mutex_unlock(&g_media_err_mu);
}

// Copies the last image or SF Symbol decode error into `out`; returns the bytes written.
BLOODSHOT_EXPORT uint64_t bloodshot_media_last_error(uint8_t *out_ptr, uint64_t out_len) {
    pthread_mutex_lock(&g_media_err_mu);
    const uint64_t n = bs_err_copy(g_media_last_err, sizeof(g_media_last_err), out_ptr, out_len);
    pthread_mutex_unlock(&g_media_err_mu);
    return n;
}