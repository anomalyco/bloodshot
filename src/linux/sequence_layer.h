// Each bound slot pins the exact decode it uploaded. The UI upload remains
// available for transformed pictures. Pixels are shared across identical binds.
#pragma once
#include <stdbool.h>
#include <stdint.h>

typedef struct BsSequenceDecode BsSequenceDecode;
typedef struct {
  uint64_t host;
  BsSequenceDecode *decode;
  uint32_t w, h;
} BsSequenceLayer;

#pragma GCC visibility push(hidden)
BsSequenceLayer *bs_sequence_slot(uint32_t slot);
bool bs_sequence_size(uint32_t w, uint32_t h);
void bs_sequence_release(BsSequenceLayer *layer);
bool bs_sequence_linear(BsSequenceLayer layer, float *out);
#pragma GCC visibility pop

uint64_t bloodshot_canvas_release_sequences(void);
