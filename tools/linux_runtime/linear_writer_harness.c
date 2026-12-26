// 0-GPU C23 smoke for src/linux/linear_writer.c (ProRes 4444 ap4h + BT.709 + straight alpha).
#define _GNU_SOURCE
#include "src/linux/linear_writer.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  assert(argc == 2);
  const unsigned w = 1024, h = 16, frames = 3;
  char err[512] = {0};
  LinearMovie *m = bs_master_open(argv[1], w, h, 60, 1, err, sizeof err);
  if (!m) { fprintf(stderr, "bs_master_open: %s\n", err); return 2; }
  BsHalf *rgba = calloc((size_t)w * h * 4u, sizeof(BsHalf));
  assert(rgba);
  for (unsigned f = 0; f < frames; f++) {
    for (unsigned y = 0; y < h; y++) {
      for (unsigned x = 0; x < w; x++) {
        BsHalf *p = rgba + 4u * ((size_t)y * w + x);
        if (y < 4) {
          p[0] = bs_half_from_double(10.0);
          p[1] = bs_half_from_double(-1.0);
          p[2] = bs_half_from_double(0.5);
          p[3] = bs_half_from_double(0.0);
        } else {
          double a = (double)x / 1023.0;
          p[0] = bs_half_from_double((y < 8 ? 1.0 : 0.2) * a);
          p[1] = bs_half_from_double((y >= 8 && y < 12 ? 1.0 : 0.3) * a);
          p[2] = bs_half_from_double((y >= 12 ? 1.0 : 0.1) * a);
          p[3] = bs_half_from_double(a);
        }
      }
    }
    if (!bs_master_write(m, rgba, err, sizeof err)) { fprintf(stderr, "write: %s\n", err); return 3; }
  }
  free(rgba);
  if (!bs_master_finish(m, err, sizeof err)) { fprintf(stderr, "finish: %s\n", err); return 4; }
  bs_master_close(m);
  printf("LINEAR_WRITER_OK %s\n", argv[1]);
  return 0;
}
