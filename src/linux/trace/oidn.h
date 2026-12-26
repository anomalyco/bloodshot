// Optional OpenImageDenoise 2.x spatial reconstruction for Linux exposures.
#pragma once
#include "history.h"

#pragma GCC visibility push(hidden)
bool pt_oidn_enabled(void);
const char *pt_oidn_denoise(Exposure *e);
const char *pt_oidn_device_name(void);
void pt_oidn_shutdown(void);
#pragma GCC visibility pop