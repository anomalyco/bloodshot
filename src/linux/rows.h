#pragma once

// No carry between rows. Capture state explicitly, never via caller TLS.
#pragma GCC visibility push(hidden)
typedef void (*RowFn)(void *context,unsigned index);
void bs_rows(unsigned count,RowFn fn,void *context);
#pragma GCC visibility pop
