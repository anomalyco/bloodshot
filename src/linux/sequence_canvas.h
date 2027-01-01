// Included by canvas.c. Each bit names an external slot, starting at slot 1.
// Test the stage image before binding and the final UI image before drawing.
#pragma once
static_assert(UI_MAX_EXTERNAL <= 64);

static bool sequence_full_image(const ImageInst *image, uint32_t w, uint32_t h) {
  const float full[4] = {0, 0, w, h}, uv[4] = {0, 0, 1, 1}, none[4] = {0};
  if (image->flags || memcmp(&image->rect, full, sizeof full) ||
      memcmp(&image->uv, uv, sizeof uv) ||
      (memcmp(&image->clip, none, sizeof none) && memcmp(&image->clip, full, sizeof full)))
    return false;
  for (unsigned i = 0; i < 4; ++i)
    if (image->tint[i] != 1) return false;
  return true;
}

// Report one bit per distinct pinned allocation, at its last slot on this
// canvas. Compare only live pins, before dropping the current reference.
uint64_t bloodshot_canvas_release_sequences(void) {
  uint64_t released = 0;
  if (!frame.sequence_slots) return 0;
  for (unsigned i = 0; i < UI_MAX_EXTERNAL; ++i) {
    if (!frame.sequences[i].decode) continue;
    unsigned j = i + 1;
    while (j < UI_MAX_EXTERNAL && frame.sequences[j].decode != frame.sequences[i].decode) ++j;
    if (j == UI_MAX_EXTERNAL) released |= 1ull << i;
    bs_sequence_release(&frame.sequences[i]);
  }
  frame.sequence_slots = 0;
  frame.sequence_w = frame.sequence_h = 0;
  return released;
}

void bloodshot_canvas_sequence_slots(uint32_t w, uint32_t h, uint64_t candidates,
                                    const ImageInst *images, uint64_t count) {
  bloodshot_canvas_release_sequences();
  if (!frame.deep || !candidates || !images) return;
  frame.sequence_w = w;
  frame.sequence_h = h;
  for (uint64_t i = 0; i < count; ++i) {
    uint32_t slot = images[i].image ^ UI_IMAGE_EXTERNAL;
    if (!slot || slot > UI_MAX_EXTERNAL) continue;
    uint64_t bit = 1ull << (slot - 1);
    if ((candidates & bit) && sequence_full_image(&images[i], w, h))
      frame.sequence_slots |= bit;
  }
}

BsSequenceLayer *bs_sequence_slot(uint32_t slot) {
  if (!slot || slot > UI_MAX_EXTERNAL || !(frame.sequence_slots & (1ull << (slot - 1))))
    return NULL;
  return &frame.sequences[slot - 1];
}
bool bs_sequence_size(uint32_t w, uint32_t h) {
  return w == frame.sequence_w && h == frame.sequence_h;
}
