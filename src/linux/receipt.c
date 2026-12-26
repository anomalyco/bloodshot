// Canonical, tightly packed frame receipts for linear and display output.
#include "linear_seq.h"
#include <string.h>
#if !defined(_WIN32)
#include <libavutil/mem.h>
#include <libavutil/sha.h>
#endif

// --- Pure C23 SHA-256 (FIPS 180-4) ---
static const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

static inline uint32_t ror32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(uint32_t s[8], const uint8_t b[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++)
    w[i] = ((uint32_t)b[4 * i] << 24) | ((uint32_t)b[4 * i + 1] << 16) |
           ((uint32_t)b[4 * i + 2] << 8) | (uint32_t)b[4 * i + 3];
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = ror32(w[i - 15], 7) ^ ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = ror32(w[i - 2], 17) ^ ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = s[0], b0 = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
  for (int i = 0; i < 64; i++) {
    uint32_t S1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
    uint32_t ch = (e & f) ^ (~e & g);
    uint32_t t1 = h + S1 + ch + K256[i] + w[i];
    uint32_t S0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
    uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
    uint32_t t2 = S0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b0;
    b0 = a;
    a = t1 + t2;
  }
  s[0] += a;
  s[1] += b0;
  s[2] += c;
  s[3] += d;
  s[4] += e;
  s[5] += f;
  s[6] += g;
  s[7] += h;
}

#if defined(__x86_64__) && (!defined(_WIN32) || defined(__clang__))
#if defined(_WIN32)
#include <intrin.h>
#include <immintrin.h>

static bool has_sha_ni(void) {
  int r[4] = {0};
  __cpuidex(r, 0, 0);
  if ((unsigned)r[0] < 7u) return false;
  __cpuidex(r, 1, 0);
  if (!((unsigned)r[2] & (1u << 9))) return false; // SSSE3
  __cpuidex(r, 7, 0);
  return ((unsigned)r[1] & (1u << 29)) != 0; // SHA-NI
}
#else
#include <cpuid.h>
#include <immintrin.h>

static bool has_sha_ni(void) {
  unsigned a = 0, b = 0, c = 0, d = 0;
  return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_SSSE3) &&
         __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & bit_SHA);
}
#endif

// Hash the *same* canonical bytes as the portable path. SHA256RNDS2 takes
// ABEF and CDGH in descending lane order. After two rounds the old ABEF
// becomes the new CDGH; exchange roles again for rounds 3 and 4.
__attribute__((target("sha,ssse3")))
static void sha_blocks(uint32_t s[8], const uint8_t *p, size_t bytes) {
  __m128i a = _mm_set_epi32(s[0],s[1],s[4],s[5]);
  __m128i c = _mm_set_epi32(s[2],s[3],s[6],s[7]);
  const __m128i swap = _mm_setr_epi8(3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12);
  for (size_t start = 0; start < bytes; start += 64) {
    __m128i a0 = a, c0 = c, words[4];
    for (int i = 0; i < 4; ++i)
      words[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p+start+16*i)), swap);
    // Keep 16 message words live in a ring. W[n-7] straddles the last
    // two vectors; MSG1 and MSG2 add the small sigma functions.
    #pragma clang loop unroll(full)
    for (int t = 0; t < 16; ++t) {
      int i = t&3;
      if (t >= 4) {
        __m128i end = words[(i+3)&3];
        __m128i next = _mm_sha256msg1_epu32(words[i],words[(i+1)&3]);
        next = _mm_add_epi32(next,_mm_alignr_epi8(end,words[(i+2)&3],4));
        words[i] = _mm_sha256msg2_epu32(next,end);
      }
      __m128i k = _mm_loadu_si128((const __m128i *)(K256+4*t));
      __m128i w = _mm_add_epi32(words[i],k);
      c = _mm_sha256rnds2_epu32(c,a,w);
      a = _mm_sha256rnds2_epu32(a,c,_mm_srli_si128(w,8));
    }
    a = _mm_add_epi32(a,a0);
    c = _mm_add_epi32(c,c0);
  }
  uint32_t u[4],v[4];
  _mm_storeu_si128((__m128i *)u, a);
  _mm_storeu_si128((__m128i *)v, c);
  s[0]=u[3];
  s[1]=u[2];
  s[2]=v[3];
  s[3]=v[2];
  s[4]=u[1];
  s[5]=u[0];
  s[6]=v[1];
  s[7]=v[0];
}
#endif

void bs_linux_sha256_hex(const void *data, size_t len, char hex[65]) {
  uint32_t s[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const uint8_t *p = (const uint8_t *)data;
  size_t full = len & ~(size_t)63;
#if defined(__x86_64__) && (!defined(_WIN32) || defined(__clang__))
  if (has_sha_ni())
    sha_blocks(s, p, full);
  else
#endif
    for (size_t i = 0; i < full; i += 64)
      sha256_block(s, p + i);
  uint8_t tail[128] = {0};
  size_t rem = len - full;
  if (rem) memcpy(tail, p + full, rem);
  tail[rem] = 0x80;
  size_t total = rem < 56 ? 64 : 128;
  uint64_t bits = (uint64_t)len * 8u;
  for (int i = 0; i < 8; i++)
    tail[total - 1 - i] = (uint8_t)(bits >> (8 * i));
  sha256_block(s, tail);
  if (total == 128) sha256_block(s, tail + 64);
  static const char digits[] = "0123456789abcdef";
  for (int i = 0; i < 8; i++) {
    for (int j = 0; j < 8; j++)
      hex[i * 8 + j] = digits[(s[i] >> (28 - 4 * j)) & 15u];
  }
  hex[64] = '\0';
}

// Windows has a native encoder entry point in win/image.c.
#if !defined(_WIN32)
uint64_t bloodshot_encoder_sha256(uint64_t handle, const uint8_t *bgra,
                                     uint64_t length, uint8_t *hex,
                                     uint64_t capacity) {
  if (handle || !bgra || !length || capacity < 64 || !hex)
    return 0;
#if defined(__x86_64__) && !defined(_WIN32)
  if (has_sha_ni()) {
    char digest[65];
    bs_linux_sha256_hex(bgra, length, digest);
    memcpy(hex, digest, 64);
    return 1;
  }
#endif
  // Retain the original libavutil path on other hosts.
  struct AVSHA *ctx = av_sha_alloc();
  if (!ctx)
    return 0;
  uint8_t digest[32];
  av_sha_init(ctx, 256);
  av_sha_update(ctx, bgra, length);
  av_sha_final(ctx, digest);
  av_free(ctx);
  const char *digits = "0123456789abcdef";
  for (unsigned i = 0; i < sizeof digest; ++i) {
    hex[2 * i] = digits[digest[i] >> 4];
    hex[2 * i + 1] = digits[digest[i] & 15];
  }
  return 1;
}
#endif
