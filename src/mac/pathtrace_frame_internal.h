// Internal seam between pathtrace_mac.m (packed mesh bank) and pathtrace_frame_mac.m (exposure packing).
#pragma once

#import "pathtrace_internal.h"

#pragma GCC visibility push(hidden)

// Packed per-mesh BLAS slot map matching the active bs_trace_bank() ranges.
NSData *bs_trace_bank_slots(void);

#pragma GCC visibility pop
