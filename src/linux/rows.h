#pragma once

// No carry between rows. Capture state explicitly, never via caller TLS.
#pragma GCC visibility push(hidden)
typedef void (*RowFn)(void *context,unsigned index);
#if defined(_WIN32)
static inline void bs_rows(unsigned count, RowFn fn, void *context) {
  for (unsigned y = 0; y < count; ++y)
    fn(context, y);
}
#else
void bs_rows(unsigned count,RowFn fn,void *context);
#endif
#pragma GCC visibility pop
