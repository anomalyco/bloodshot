// Silent display master; the project's existing mux owns audio and edit lists.
#pragma once
#include "../mac/linear_exr.h"
#include <stddef.h>

typedef struct LinearMovie LinearMovie;

#pragma GCC visibility push(hidden)
#if defined(_WIN32)
bool bs_win_stage_dir_ok(char *dir, size_t *len_io);
#else
bool bs_same_stage(int dir, const char *path);
#endif
LinearMovie *bs_master_open(const char *path, unsigned width, unsigned height,
                            unsigned num, unsigned den, char *err, size_t cap);
bool bs_master_write(LinearMovie *m, const BsHalf *rgba, char *err, size_t cap);
bool bs_master_finish(LinearMovie *m, char *err, size_t cap);
void bs_master_close(LinearMovie *m);
#pragma GCC visibility pop
