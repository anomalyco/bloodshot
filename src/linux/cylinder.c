#define _GNU_SOURCE
// MSVC's <math.h> only reveals M_PI (used by cylinder_track.m) when asked before it is
// included; the Linux and macOS C libraries define it unconditionally.
#define _USE_MATH_DEFINES
#include "../mac/cylinder_track.m"
