// Per-plane optical pyramid, not a blur of the flattened frame.
#import "lens_cards_internal.h"
#pragma GCC visibility push(hidden)

NSString *bs_cards_msl(void) {
    static const char k_msl[] = {
#embed "shaders/lens_cards_msl_cards.metal.inc"
    };
    static NSString *s;
    if (!s) s = bs_embed_msl(k_msl, sizeof(k_msl));
    return s;
}
