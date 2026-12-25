// Host seams for the portable stamp compiler. Keep Win32 headers out
// of the shared compute kernels and the Blood calling convention.
#pragma once
#include "../linux/stamp/host.h"
#include <stdio.h>

FILE *bs_win_scratch(void);
bool bs_win_glslc(const char *name, FILE *in, FILE *out, FILE *err);
