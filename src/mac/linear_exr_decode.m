// Scanline EXR pixel layers: the channel table and pass selection, the ZIP predictor, the
// NEON plane transforms, the parallel decode and the matching write-side packer. Decoding
// reads bytes only at the offsets of the selected channels, so a multi-layer file never
// inflates a plane it does not need.
#include "linear_exr.h"
#include "linear_exr_internal.h"

#include <string.h>
#include <zlib.h>

#if !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif

// chlist: name, pixelType, pLinear + reserved, xSampling, ySampling; a NUL ends the list.
// The names must already be unique and sorted the way OpenEXR sorts them.
bool bs_exr_channels(const uint8_t *data, uint32_t size, size_t name_limit, BsExrFile *f, Error e) {
    const uint8_t *p = data, *end = data + size;
    size_t offset = 0;
    while (p < end && *p) {
        if (f->channel_count == EXR_MAX_CHANNELS) return fail(e, "EXR: more than 64 channels");
        const uint8_t *nul = memchr(p, 0, (size_t)(end - p));
        if (!nul) return fail(e, "EXR: unterminated channel name");
        size_t namelen = (size_t)(nul - p);
        if (!namelen) return fail(e, "EXR: empty channel name");
        if (namelen > name_limit) return fail(e, "EXR: channel name exceeds version limit (%zu bytes)", name_limit);
        if (printable((const char *)p, namelen + 1) != namelen)
            return fail(e, "EXR: channel name contains non-printable bytes");
        if ((size_t)(end - nul) < 17) return fail(e, "EXR: truncated channel entry");
        const uint8_t *entry = nul + 1;
        uint32_t type = word(entry);
        if (type != BS_LINEAR_EXR_HALF && type != BS_LINEAR_EXR_FLOAT)
            return fail(e, "EXR: channel \"%s\" is not a HALF or FLOAT scanline channel", (const char *)p);
        if (word(entry + 8) != 1 || word(entry + 12) != 1)
            return fail(e, "EXR: channel \"%s\" must not be subsampled", (const char *)p);
        if (f->channel_count && strcmp(f->channels[f->channel_count - 1].name, (const char *)p) >= 0)
            return fail(e, "EXR: channels must be unique and in alphabetical order");
        size_t sample = type == BS_LINEAR_EXR_HALF ? 2 : 4;
        f->channels[f->channel_count++] = (BsExrChannel){.name = (const char *)p, .type = (uint8_t)type,
                                                        .offset = offset, .size = sample};
        offset += sample * f->info.width;
        p = entry + 16;
    }
    if (p + 1 != end) return fail(e, "EXR: malformed channel list");
    f->line_bytes = offset;
    f->pixel_bytes = f->info.width ? offset / f->info.width : 0;
    return true;
}

static int find_channel(const BsExrFile *f, const char *name) {
    for (size_t i = 0; i < f->channel_count; i++)
        if (!strcmp(f->channels[i].name, name)) return (int)i;
    return -1;
}

static int named_channel(const BsExrFile *f, const char *layer, const char *suffix) {
    char name[EXR_LAYER_MAX + 4];
    if (snprintf(name, sizeof(name), "%s%s", layer, suffix) < 0) return -1;
    return find_channel(f, name);
}

// Resolve the requested pass: top-level RGB(A), "<layer>.RGB(A)", or one broadcast channel.
bool bs_exr_select(BsExrFile *f, const char *layer, Error e) {
    BsLinearExrInfo *info = &f->info;
    if (printable(layer ? layer : "", EXR_LAYER_MAX + 1) == SIZE_MAX)
        return fail(e, "EXR: layer name must be at most 128 printable ASCII bytes");
    int sel[4] = {-1, -1, -1, -1};
    if (layer && *layer) {
        sel[0] = named_channel(f, layer, ".R");
        sel[1] = named_channel(f, layer, ".G");
        sel[2] = named_channel(f, layer, ".B");
        if (sel[0] >= 0 && sel[1] >= 0 && sel[2] >= 0) {
            sel[3] = named_channel(f, layer, ".A");
        } else {
            static const char *const single[] = {"", ".V", ".Y", ".Z", ".A"};
            sel[0] = sel[1] = sel[2] = -1;
            for (size_t i = 0; i < sizeof(single) / sizeof(*single); i++) {
                int ch = named_channel(f, layer, single[i]);
                if (ch < 0) continue;
                sel[0] = sel[1] = sel[2] = ch;
                if (single[i][0] == '.' && single[i][1] == 'A') sel[3] = ch; // ".A" carries alpha
                break;
            }
            if (sel[0] < 0)
                return fail(e, "EXR: layer \"%s\" is missing; expected %s.R, %s.G, %s.B with optional "
                               "%s.A, or a single %s, .V, .Y, .Z or .A channel", layer, layer, layer, layer,
                            layer, layer);
        }
        memcpy(info->layer, layer, strlen(layer) + 1);
    } else {
        sel[0] = find_channel(f, "R");
        sel[1] = find_channel(f, "G");
        sel[2] = find_channel(f, "B");
        if (sel[0] >= 0 && sel[1] >= 0 && sel[2] >= 0) {
            sel[3] = find_channel(f, "A");
        } else if (f->named_part) {
            sel[0] = find_channel(f, "X");
            sel[1] = find_channel(f, "Y");
            sel[2] = find_channel(f, "Z");
            if (sel[0] < 0 || sel[1] < 0 || sel[2] < 0) {
                static const char *const single[] = {"V", "Y", "Z", "A"};
                sel[0] = sel[1] = sel[2] = -1;
                for (size_t i = 0; i < sizeof(single) / sizeof(*single); i++) {
                    int ch = find_channel(f, single[i]);
                    if (ch < 0) continue;
                    sel[0] = sel[1] = sel[2] = ch;
                    if (single[i][0] == 'A') sel[3] = ch;
                    break;
                }
            }
            if (sel[0] < 0)
                return fail(e, "EXR: selected part has no R/G/B, X/Y/Z, V, Y, Z or A channels");
        } else {
            return fail(e, "EXR: no top-level R, G and B channels; name a layer to choose a pass");
        }
    }
    uint8_t widest = BS_LINEAR_EXR_HALF;
    for (size_t c = 0; c < 4; c++) {
        f->select[c] = sel[c];
        if (sel[c] >= 0 && f->channels[sel[c]].type == BS_LINEAR_EXR_FLOAT) widest = BS_LINEAR_EXR_FLOAT;
    }
    info->has_alpha = sel[3] >= 0;
    info->pixel_type = (BsLinearExrPixelType)widest;
    return true;
}

// ZIP stores the even bytes followed by the odd bytes, delta-coded modulo 256 with a
// +128 bias except on the very first byte. Undo that with a prefix sum.
static void undo_predictor(uint8_t *delta, uint8_t *raw, size_t n) {
    size_t i = 0;
    uint8_t carry = 128;
#if defined(__ARM_NEON)
    uint8x16_t zero = vdupq_n_u8(0);
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vaddq_u8(vld1q_u8(delta + i), vdupq_n_u8(128));
        v = vaddq_u8(v, vextq_u8(zero, v, 15));
        v = vaddq_u8(v, vextq_u8(zero, v, 14));
        v = vaddq_u8(v, vextq_u8(zero, v, 12));
        v = vaddq_u8(v, vextq_u8(zero, v, 8));
        v = vaddq_u8(v, vdupq_n_u8(carry));
        carry = vgetq_lane_u8(v, 15);
        vst1q_u8(delta + i, v);
    }
#elif defined(__SSE2__) && !defined(__APPLE__)
    __m128i bias = _mm_set1_epi8((char)128);
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_add_epi8(_mm_loadu_si128((const __m128i *)(delta + i)), bias);
        v = _mm_add_epi8(v, _mm_slli_si128(v, 1));
        v = _mm_add_epi8(v, _mm_slli_si128(v, 2));
        v = _mm_add_epi8(v, _mm_slli_si128(v, 4));
        v = _mm_add_epi8(v, _mm_slli_si128(v, 8));
        v = _mm_add_epi8(v, _mm_set1_epi8((char)carry));
        _mm_storeu_si128((__m128i *)(delta + i), v);
        carry = delta[i + 15];
    }
#endif
    for (; i < n; i++) {
        delta[i] = carry = (uint8_t)(carry + delta[i] + 128);
    }
    for (size_t j = 0; j < n / 2; j++) {
        raw[2 * j] = delta[j];
        raw[2 * j + 1] = delta[n / 2 + j];
    }
}

// Four HALF planes in OpenEXR order A, B, G, R: the untouched legacy layout.
static void unpack_abgr_half(const uint8_t *row, uint16_t *out, size_t width) {
    const uint16_t *p = (const uint16_t *)row;
    size_t x = 0;
#if defined(__ARM_NEON)
    for (; x + 8 <= width; x += 8) {
        uint16x8x4_t v;
        v.val[0] = vld1q_u16(p + 3 * width + x);
        v.val[1] = vld1q_u16(p + 2 * width + x);
        v.val[2] = vld1q_u16(p + width + x);
        v.val[3] = vld1q_u16(p + x);
        vst4q_u16(out + 4 * x, v);
    }
#endif
    for (; x < width; x++) {
        for (size_t c = 0; c < 4; c++) {
            out[4 * x + c] = p[(3 - c) * width + x];
        }
    }
}

// Four FLOAT planes A, B, G, R narrowed eight pixels at a time.
static void unpack_abgr_float(const uint8_t *row, uint16_t *out, size_t width) {
    const float *p = (const float *)row;
    size_t x = 0;
#if BS_EXR_HAS_F16
    for (; x + 8 <= width; x += 8) {
        uint16x8x4_t v;
        v.val[0] = half8_from_floats(p + 3 * width + x);
        v.val[1] = half8_from_floats(p + 2 * width + x);
        v.val[2] = half8_from_floats(p + width + x);
        v.val[3] = half8_from_floats(p + x);
        vst4q_u16(out + 4 * x, v);
    }
#endif
    for (; x < width; x++)
        for (size_t c = 0; c < 4; c++) {
            float f;
            memcpy(&f, p + (3 - c) * width + x, sizeof(f));
            out[4 * x + c] = half_from_float(f);
        }
}

// Any four selected channels of any two sample types, one scanline at a time.
static void unpack_general(const BsExrPlan *plan, const uint8_t *row, uint16_t *out, size_t width) {
    size_t x = 0;
#if BS_EXR_HAS_F16
    uint16x8_t one = vdupq_n_u16(EXR_HALF_ONE);
    for (; x + 8 <= width; x += 8) {
        uint16x8x4_t v;
        for (size_t c = 0; c < 4; c++) {
            const uint8_t *src = row + plan->offset[c];
            if (plan->kind[c] == EXR_SAMPLE_HALF) v.val[c] = vld1q_u16((const uint16_t *)src + x);
            else if (plan->kind[c] == EXR_SAMPLE_FLOAT) v.val[c] = half8_from_floats((const float *)src + x);
            else v.val[c] = one;
        }
        vst4q_u16(out + 4 * x, v);
    }
#endif
    for (; x < width; x++)
        for (size_t c = 0; c < 4; c++) {
            const uint8_t *src = row + plan->offset[c];
            uint16_t v = EXR_HALF_ONE;
            if (plan->kind[c] == EXR_SAMPLE_HALF) {
                memcpy(&v, src + 2 * x, sizeof(v));
            } else if (plan->kind[c] == EXR_SAMPLE_FLOAT) {
                float f;
                memcpy(&f, src + 4 * x, sizeof(f));
                v = half_from_float(f);
            }
            out[4 * x + c] = v;
        }
}

void bs_exr_plan(const BsExrFile *f, BsExrPlan *plan) {
    size_t width = f->info.width;
    memset(plan, 0, sizeof(*plan));
    for (size_t c = 0; c < 4; c++) {
        int ch = f->select[c];
        if (ch < 0) {
            plan->kind[c] = EXR_SAMPLE_CONST;
            continue;
        }
        plan->offset[c] = f->channels[ch].offset;
        plan->kind[c] = f->channels[ch].type == BS_LINEAR_EXR_FLOAT ? EXR_SAMPLE_FLOAT : EXR_SAMPLE_HALF;
    }
    if (f->channel_count != 4) return;
    plan->abgr_half = plan->kind[0] == EXR_SAMPLE_HALF && plan->kind[1] == EXR_SAMPLE_HALF &&
                      plan->kind[2] == EXR_SAMPLE_HALF && plan->kind[3] == EXR_SAMPLE_HALF &&
                      plan->offset[0] == 3 * width * 2 && plan->offset[1] == 2 * width * 2 &&
                      plan->offset[2] == 1 * width * 2 && !plan->offset[3];
    plan->abgr_float = plan->kind[0] == EXR_SAMPLE_FLOAT && plan->kind[1] == EXR_SAMPLE_FLOAT &&
                       plan->kind[2] == EXR_SAMPLE_FLOAT && plan->kind[3] == EXR_SAMPLE_FLOAT &&
                       plan->offset[0] == 3 * width * 4 && plan->offset[1] == 2 * width * 4 &&
                       plan->offset[2] == 1 * width * 4 && !plan->offset[3];
}

// OpenEXR RLE token stream (ImfRle): negative count copies -count literal bytes;
// non-negative count repeats the following byte count + 1 times.
static bool decode_rle(const uint8_t *src, size_t src_n, uint8_t *dst, size_t dst_n) {
    size_t in = 0, out = 0;
    while (in < src_n) {
        int count = (int)(int8_t)src[in++];
        if (count < 0) {
            size_t run = (size_t)(-count);
            if (run > src_n - in || run > dst_n - out) return false;
            memcpy(dst + out, src + in, run);
            in += run;
            out += run;
        } else {
            size_t run = (size_t)count + 1u;
            if (in >= src_n || run > dst_n - out) return false;
            memset(dst + out, src[in++], run);
            out += run;
        }
    }
    return out == dst_n;
}

static bool inflate_chunk(const BsExrFile *f, size_t i, const uint8_t *src, size_t stored,
                          uint8_t *delta, uint8_t *raw, size_t n, Error e) {
    if (f->info.compression == BS_LINEAR_EXR_RLE) {
        if (!decode_rle(src, stored, delta, n))
            return fail(e, "EXR: invalid RLE stream or decoded size at chunk %zu", i);
    } else {
        uLong consumed = (uLong)stored;
        uLongf decoded = (uLongf)n;
        int z = uncompress2(delta, &decoded, src, &consumed);
        if (z != Z_OK || decoded != n || consumed != stored)
            return fail(e, "EXR: invalid ZIP stream or decoded size at chunk %zu", i);
    }
    undo_predictor(delta, raw, n);
    return true;
}

static bool decode_group(const BsExrFile *f, const BsExrPlan *plan, size_t first, size_t last,
                         uint8_t *records, uint8_t *raw, uint8_t *delta, uint16_t *pixels, Error e) {
    size_t line = f->line_bytes, span = lines_per_chunk(f), width = f->info.width;
    uint64_t start = f->offsets[first];
    if (!read_at(f->fd, records, (size_t)(f->offsets[last] - start), start, e)) return false;
    for (size_t i = first; i < last; i++) {
        const uint8_t *p = records + (f->offsets[i] - start);
        if (!valid_record(f, i, p, e)) return false;
        size_t n = chunk_bytes(f, i);
        size_t stored = word(p + 4);
        if (stored == n) {
            // Even RLE/ZIP/ZIPS chunks are stored raw when compression does not win.
            memcpy(raw, p + 8, n);
        } else if (!inflate_chunk(f, i, p + 8, stored, delta, raw, n, e)) {
            return false;
        }
        // One output row per scanline, independent of how many channels feed it.
        uint16_t *dst = pixels + i * span * width * 4;
        for (size_t row = 0; row < n / line; row++, dst += width * 4) {
            const uint8_t *src = raw + row * line;
            if (plan->abgr_half) unpack_abgr_half(src, dst, width);
            else if (plan->abgr_float) unpack_abgr_float(src, dst, width);
            else unpack_general(plan, src, dst, width);
        }
    }
    return true;
}

static void plan_for_width(const BsExrFile *f, size_t width, BsExrPlan *plan) {
    memset(plan, 0, sizeof(*plan));
    size_t offs[EXR_MAX_CHANNELS];
    size_t cur = 0;
    for (size_t i = 0; i < f->channel_count; i++) {
        offs[i] = cur;
        cur += f->channels[i].size * width;
    }
    for (size_t c = 0; c < 4; c++) {
        int ch = f->select[c];
        if (ch < 0) { plan->kind[c] = EXR_SAMPLE_CONST; continue; }
        plan->offset[c] = offs[ch];
        plan->kind[c] = f->channels[ch].type == BS_LINEAR_EXR_FLOAT ? EXR_SAMPLE_FLOAT : EXR_SAMPLE_HALF;
    }
    if (f->channel_count != 4) return;
    plan->abgr_half = plan->kind[0] == EXR_SAMPLE_HALF && plan->kind[1] == EXR_SAMPLE_HALF &&
                      plan->kind[2] == EXR_SAMPLE_HALF && plan->kind[3] == EXR_SAMPLE_HALF &&
                      plan->offset[0] == 3 * width * 2 && plan->offset[1] == 2 * width * 2 &&
                      plan->offset[2] == 1 * width * 2 && !plan->offset[3];
    plan->abgr_float = plan->kind[0] == EXR_SAMPLE_FLOAT && plan->kind[1] == EXR_SAMPLE_FLOAT &&
                       plan->kind[2] == EXR_SAMPLE_FLOAT && plan->kind[3] == EXR_SAMPLE_FLOAT &&
                       plan->offset[0] == 3 * width * 4 && plan->offset[1] == 2 * width * 4 &&
                       plan->offset[2] == 1 * width * 4 && !plan->offset[3];
}

static bool decode_random_chunk(const BsExrFile *f, const BsExrPlan *full_plan, size_t i,
                                uint8_t *comp, uint8_t *raw, uint8_t *delta, uint16_t *pixels, Error e) {
    size_t hdr_n = chunk_header_bytes(f);
    uint8_t hdr[24];
    if (!read_at(f->fd, hdr, hdr_n, f->offsets[i], e) || !valid_record(f, i, hdr, e)) return false;
    size_t stored = word(hdr + hdr_n - 4);
    size_t n = chunk_bytes(f, i);
    if (!read_at(f->fd, stored == n ? raw : comp, stored, f->offsets[i] + hdr_n, e)) return false;
    if (stored != n && !inflate_chunk(f, i, comp, stored, delta, raw, n, e)) return false;
    size_t img_w = f->info.width;
    if (f->tiled) {
        uint32_t tx = 0, ty = 0, tw = 0, th = 0;
        tile_dims(f, i, &tx, &ty, &tw, &th);
        BsExrPlan tplan;
        plan_for_width(f, tw, &tplan);
        size_t tline = (size_t)tw * f->pixel_bytes;
        uint16_t *dst = pixels + ((size_t)ty * f->tile_h * img_w + (size_t)tx * f->tile_w) * 4;
        for (uint32_t r = 0; r < th; r++, dst += img_w * 4) {
            const uint8_t *src = raw + (size_t)r * tline;
            if (tplan.abgr_half) unpack_abgr_half(src, dst, tw);
            else if (tplan.abgr_float) unpack_abgr_float(src, dst, tw);
            else unpack_general(&tplan, src, dst, tw);
        }
    } else {
        size_t line = f->line_bytes, span = lines_per_chunk(f);
        uint16_t *dst = pixels + i * span * img_w * 4;
        for (size_t r = 0; r < n / line; r++, dst += img_w * 4) {
            const uint8_t *src = raw + r * line;
            if (full_plan->abgr_half) unpack_abgr_half(src, dst, img_w);
            else if (full_plan->abgr_float) unpack_abgr_float(src, dst, img_w);
            else unpack_general(full_plan, src, dst, img_w);
        }
    }
    return true;
}

typedef struct {
    const BsExrFile *f;
    const BsExrPlan *plan;
    uint8_t *scratch;
    uint16_t *pixels;
    char *messages;
    size_t raw, lane_bytes, group, workers;
} ExrDecodeCtx;

static void decode_random_lane(void *ptr, unsigned lane) {
    const ExrDecodeCtx *c = ptr;
    uint8_t *buf = c->scratch + (size_t)lane * 3 * c->raw;
    Error local = {c->messages + (size_t)lane * 160, 160};
    for (size_t i = lane; i < c->f->count; i += c->workers)
        if (!decode_random_chunk(c->f, c->plan, i, buf + 2 * c->raw, buf, buf + c->raw,
                                 c->pixels, local))
            break;
}

static void decode_group_lane(void *ptr, unsigned lane) {
    const ExrDecodeCtx *c = ptr;
    uint8_t *plane = c->scratch + (size_t)lane * c->lane_bytes;
    Error local = {c->messages + (size_t)lane * 160, 160};
    for (size_t i = (size_t)lane * c->group; i < c->f->count; i += c->workers * c->group) {
        size_t end = i + c->group < c->f->count ? i + c->group : c->f->count;
        if (!decode_group(c->f, c->plan, i, end, plane + 2 * c->raw, plane, plane + c->raw,
                          c->pixels, local))
            break;
    }
}

bool bs_exr_decode(const BsExrFile *f, uint16_t *pixels, Error e) {
    BsExrPlan plan;
    bs_exr_plan(f, &plan);
    if (f->tiled || f->multipart) {
        size_t max_w = f->tiled ? (f->tile_w < f->info.width ? f->tile_w : f->info.width) : f->info.width;
        size_t max_h = f->tiled ? (f->tile_h < f->info.height ? f->tile_h : f->info.height) : lines_per_chunk(f);
        size_t raw = max_w * max_h * f->pixel_bytes;
        size_t workers = bs_exr_workers(f->count);
        const size_t max_scratch = 128u * 1024u * 1024u;
        if (raw > 16u * 1024u * 1024u) workers = 1;
        else if (raw > 0 && workers > max_scratch / (3u * raw)) {
            size_t fit = max_scratch / (3u * raw);
            workers = fit > 0 ? fit : 1;
        }
        uint8_t *scratch = malloc(workers * 3 * raw);
        if (!scratch) return fail(e, "EXR: cannot allocate tile buffers");
        char errors[EXR_WORKERS * 160] = {0};
        ExrDecodeCtx ctx = {f, &plan, scratch, pixels, errors, raw, 0, 0, workers};
        bs_exr_parallel(workers, decode_random_lane, &ctx);
        free(scratch);
        for (size_t i = 0; i < workers; i++)
            if (errors[i * 160]) return fail(e, "%s", errors + i * 160);
        return true;
    }
    // Group short scanlines to avoid a separate pread per row. Each worker owns its
    // buffers, diagnostic and disjoint destination rows until dispatch joins.
    size_t raw = lines_per_chunk(f) * f->line_bytes;
    size_t group = (256 * 1024) / (raw + 8);
    if (group < 1) group = 1;
    if (group > 64) group = 64;
    size_t jobs = (f->count + group - 1) / group;
    size_t workers = bs_exr_workers(jobs);
    size_t lane_bytes = 2 * raw + group * (raw + 8);
    const size_t max_scratch = 128u * 1024u * 1024u;
    if (lane_bytes > 0 && workers > max_scratch / lane_bytes) {
        size_t fit = max_scratch / lane_bytes;
        workers = fit > 0 ? fit : 1;
    }
    uint8_t *scratch = malloc(workers * lane_bytes);
    if (!scratch) return fail(e, "EXR: cannot allocate scanline buffers");
    char errors[EXR_WORKERS * 160] = {0};
    ExrDecodeCtx ctx = {f, &plan, scratch, pixels, errors, raw, lane_bytes, group, workers};
    bs_exr_parallel(workers, decode_group_lane, &ctx);
    free(scratch);
    for (size_t i = 0; i < workers; i++)
        if (errors[i * 160]) return fail(e, "%s", errors + i * 160);
    return true;
}

static void pack_row(const BsExrPlan *plan, const uint16_t *rgba, uint8_t *row, size_t width) {
    size_t x = 0;
    bool wide = plan->kind[0] == EXR_SAMPLE_FLOAT;
    if (wide) {
#if BS_EXR_HAS_F16
        for (; x + 8 <= width; x += 8) {
            uint16x8x4_t v = vld4q_u16(rgba + 4 * x);
            for (size_t c = 0; c < 4; c++) {
                floats8_from_half((float *)(row + plan->offset[c]) + x, v.val[c]);
            }
        }
#endif
    } else {
#if defined(__ARM_NEON)
        for (; x + 8 <= width; x += 8) {
            uint16x8x4_t v = vld4q_u16(rgba + 4 * x);
            for (size_t c = 0; c < 4; c++) {
                vst1q_u16((uint16_t *)(row + plan->offset[c]) + x, v.val[c]);
            }
        }
#endif
    }
    if (wide) {
        for (; x < width; x++)
            for (size_t c = 0; c < 4; c++) {
                float f = float_from_half(rgba[4 * x + c]);
                memcpy(row + plan->offset[c] + 4 * x, &f, sizeof(f));
            }
    } else {
        for (; x < width; x++)
            for (size_t c = 0; c < 4; c++) {
                uint16_t s = rgba[4 * x + c];
                memcpy(row + plan->offset[c] + 2 * x, &s, sizeof(s));
            }
    }
}

void bs_exr_pack_chunk(const BsExrFile *f, const BsExrPlan *plan, const uint8_t *pixels, size_t stride,
                       size_t index, uint8_t *raw, uint8_t *delta, uint8_t *record) {
    size_t y = index * lines_per_chunk(f), line = f->line_bytes, width = f->info.width;
    size_t n = chunk_bytes(f, index);
    for (size_t j = 0; j < n / line; j++)
        pack_row(plan, (const uint16_t *)(pixels + (y + j) * stride), raw + j * line, width);
    put_word(record, (uint32_t)y);
    uLongf stored = n;
    if (f->info.compression != BS_LINEAR_EXR_NONE) {
        for (size_t i = 0; i < n / 2; i++) {
            delta[i] = raw[2 * i];
            delta[n / 2 + i] = raw[2 * i + 1];
        }
        for (size_t i = n - 1; i > 0; i--) {
            delta[i] = (uint8_t)(delta[i] - delta[i - 1] + 128);
        }
        // Cap deflate at the raw length: the EXR fallback is the original planes, not the
        // shuffled bytes. A zero count signals an actual codec failure.
        int z = compress2(record + 8, &stored, delta, n, Z_BEST_SPEED);
        if (z == Z_BUF_ERROR) stored = n;
        else if (z != Z_OK) stored = 0;
    }
    if (stored == n) memcpy(record + 8, raw, n);
    put_word(record + 4, (uint32_t)stored);
}

#if !defined(_WIN32)
#pragma GCC visibility pop
#endif
