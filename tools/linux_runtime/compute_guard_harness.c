// 0-GPU probe for bs_compute() adapter-index and BLOODSHOT_REQUIRE_GPU guards.
#define _GNU_SOURCE
#include "src/linux/compute.h"
#include <stdio.h>

int main(void) {
  Compute *g = bs_compute();
  if (!g || !g->device) {
    fprintf(stderr, "COMPUTE_REFUSED: %s\n", g ? g->error : "null");
    return 1;
  }
  printf("COMPUTE_OK: software=%d adapter=%s\n", g->software ? 1 : 0, g->adapter);
  return 0;
}
