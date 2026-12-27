// Internal seam between pathtrace_spheres_mac.m (CPU parsing and parse cache)
// and pathtrace_spheres_build_mac.m (MSL loading, BLAS/table caches, and bind).
#pragma once

#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

static inline bool sp_err(char *err, size_t cap, const char *msg) {
    bs_err_set(err, cap, msg);
    return false;
}

void bs_spheres_invalidate_build(void);
void bs_spheres_clear_parse_if_other_dev(id<MTLDevice> dev);

#pragma GCC visibility pop
