// Direct C RIFF/WAVE LinearPCM and IEEE-float parser and stereo float32 chunk decoder for
// avwriter_audio_mac.m (zero AVAssetReader XPC helper process).
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"

#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)
static inline uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// "`what` '`path`'" as the last error, with `err`'s reason when it has one.
static void wav_set_error(NSString *what, NSString *path, NSError *err) {
    bs_av_set_error_ns([NSString stringWithFormat:@"%@ '%@'", what, path], err);
}

// Parses standard RIFF/WAVE LinearPCM (16/24/32-bit int) and IEEE float (32/64-bit) mono/stereo
// without touching AVAssetReader XPC. Sets `*out_fallback = true` only for non-WAVE or compressed
// codecs; sets `*out_fallback = false` and records error on corrupt/truncated WAVE files.
bool bs_av_wav_try_start(BsAvWriter *s, NSString *path, uint64_t skip_ns, bool *out_fallback) {
    *out_fallback = false;
    NSError *err = nil;
    NSData *data = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:&err];
    if (!data || err) {
        wav_set_error(@"failed to read audio file", path, err);
        return false;
    }
    const uint8_t *b = (const uint8_t *)data.bytes;
    const uint64_t len = (uint64_t)data.length;
    if (len < 12uLL || memcmp(b, "RIFF", 4) != 0 || memcmp(b + 8, "WAVE", 4) != 0) {
        *out_fallback = true;
        return false;
    }

    bool have_fmt = false;
    bool have_data = false;
    uint16_t fmt_tag = 0u;
    uint16_t channels = 0u;
    uint32_t sr = 0u;
    uint16_t block_align = 0u;
    uint16_t bits = 0u;
    uint64_t data_off = 0uLL;
    uint64_t data_bytes = 0uLL;

    uint64_t off = 12uLL;
    while (off + 8uLL <= len) {
        const uint8_t *hdr = b + off;
        const uint32_t csz = read_u32_le(hdr + 4);
        const uint64_t body_off = off + 8uLL;
        const uint64_t avail = len - body_off;
        const uint64_t body_len = (uint64_t)csz > avail ? avail : (uint64_t)csz;
        if (memcmp(hdr, "fmt ", 4) == 0) {
            if (body_len < 16uLL) {
                wav_set_error(@"truncated RIFF/WAVE fmt chunk in", path, nil);
                return false;
            }
            const uint8_t *fb = b + body_off;
            fmt_tag = read_u16_le(fb + 0);
            channels = read_u16_le(fb + 2);
            sr = read_u32_le(fb + 4);
            block_align = read_u16_le(fb + 12);
            bits = read_u16_le(fb + 14);
            if (fmt_tag == 0xFFFEu && body_len >= 40uLL) {
                fmt_tag = read_u16_le(fb + 24);
            }
            have_fmt = true;
        } else if (memcmp(hdr, "data", 4) == 0) {
            if ((uint64_t)csz > avail && csz != 0xFFFFFFFFu) {
                wav_set_error(@"truncated RIFF/WAVE data chunk in", path, nil);
                return false;
            }
            data_off = body_off;
            data_bytes = body_len;
            have_data = true;
            break;
        }
        const uint64_t step = (uint64_t)csz + ((uint64_t)csz & 1uLL);
        if (step > avail) break;
        off = body_off + step;
    }

    if (!have_fmt || !have_data) {
        wav_set_error(@"missing fmt or data chunk in RIFF/WAVE file", path, nil);
        return false;
    }
    const bool pcm_ok = (fmt_tag == 1u && (bits == 16u || bits == 24u || bits == 32u))
        || (fmt_tag == 3u && (bits == 32u || bits == 64u));
    if (!pcm_ok || (channels != 1u && channels != 2u)) {
        *out_fallback = true;
        return false;
    }
    const uint16_t min_align = (uint16_t)(channels * (bits / 8u));
    if (sr < 8000u || sr > 192000u || min_align == 0u || block_align < min_align) {
        wav_set_error(@"invalid RIFF/WAVE PCM parameters in", path, nil);
        return false;
    }

    AudioStreamBasicDescription asbd = {
        .mSampleRate = (Float64)sr,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
        .mBytesPerPacket = 8u,
        .mFramesPerPacket = 1u,
        .mBytesPerFrame = 8u,
        .mChannelsPerFrame = 2u,
        .mBitsPerChannel = 32u,
    };
    CMAudioFormatDescriptionRef fmt = NULL;
    OSStatus st = CMAudioFormatDescriptionCreate(kCFAllocatorDefault, &asbd, 0, NULL, 0, NULL, NULL, &fmt);
    if (st != noErr || !fmt) {
        wav_set_error(@"CMAudioFormatDescriptionCreate failed for", path, nil);
        return false;
    }

    const uint64_t total_frames = data_bytes / (uint64_t)block_align;
    uint64_t skip_frames = 0uLL;
    if (skip_ns > 0uLL) {
        const unsigned __int128 scaled = (unsigned __int128)skip_ns * (unsigned __int128)sr + 500000000u;
        const unsigned __int128 sf = scaled / 1000000000u;
        skip_frames = (sf > (unsigned __int128)total_frames) ? total_frames : (uint64_t)sf;
    }

    s->use_wav_pcm = true;
    s->wav_data = data;
    s->wav_data_off = data_off;
    s->wav_total_frames = total_frames;
    s->wav_cursor_frame = skip_frames;
    s->wav_sr = sr;
    s->wav_channels = channels;
    s->wav_bits = bits;
    s->wav_fmt_tag = fmt_tag;
    s->wav_block_align = block_align;
    s->wav_fmt = fmt;
    s->audio_done = false;
    return true;
}

static inline float decode_wav_sample(const uint8_t *p, uint16_t fmt_tag, uint16_t bits) {
    if (fmt_tag == 1u) {
        if (bits == 16u) {
            int16_t v = 0;
            memcpy(&v, p, sizeof(v));
            return (float)v * (1.0f / 32768.0f);
        }
        if (bits == 24u) {
            int32_t v = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16));
            if (v & 0x00800000) v |= ~0x00FFFFFF;
            return (float)v * (1.0f / 8388608.0f);
        }
        int32_t v = 0;
        memcpy(&v, p, sizeof(v));
        return (float)((double)v * (1.0 / 2147483648.0));
    }
    if (bits == 32u) {
        float f = 0.0f;
        memcpy(&f, p, sizeof(f));
        return f;
    }
    double d = 0.0;
    memcpy(&d, p, sizeof(d));
    return (float)d;
}

void bs_av_wav_decode_chunk(
    float *pcm,
    const uint8_t *src,
    uint64_t n,
    uint16_t ftag,
    uint16_t bits,
    uint16_t ch,
    uint16_t stride,
    uint16_t samp_bytes
) {
    if (ftag == 1u && bits == 16u && stride == (uint16_t)(ch * 2u)) {
        const float scale = 1.0f / 32768.0f;
        if (ch == 2u) {
            const uint64_t total = n * 2uLL;
            for (uint64_t i = 0uLL; i < total; i++) {
                int16_t v;
                memcpy(&v, src + i * 2uLL, sizeof(v));
                pcm[i] = (float)v * scale;
            }
            return;
        }
        for (uint64_t i = 0uLL; i < n; i++) {
            int16_t v;
            memcpy(&v, src + i * 2uLL, sizeof(v));
            const float s = (float)v * scale;
            pcm[i * 2uLL + 0uLL] = s;
            pcm[i * 2uLL + 1uLL] = s;
        }
        return;
    }
    if (ftag == 1u && bits == 24u && stride == (uint16_t)(ch * 3u)) {
        // Placing the 24-bit sample in bits [8..31] preserves all 24 bits exactly in float32.
        const float scale = 1.0f / 2147483648.0f;
        if (ch == 2u) {
            const uint64_t total = n * 2uLL;
            for (uint64_t i = 0uLL; i < total; i++, src += 3) {
                const uint32_t u = ((uint32_t)src[0] << 8) | ((uint32_t)src[1] << 16) | ((uint32_t)src[2] << 24);
                int32_t v;
                memcpy(&v, &u, sizeof(v));
                pcm[i] = (float)v * scale;
            }
            return;
        }
        for (uint64_t i = 0uLL; i < n; i++, src += 3) {
            const uint32_t u = ((uint32_t)src[0] << 8) | ((uint32_t)src[1] << 16) | ((uint32_t)src[2] << 24);
            int32_t v;
            memcpy(&v, &u, sizeof(v));
            const float s = (float)v * scale;
            pcm[i * 2uLL + 0uLL] = s;
            pcm[i * 2uLL + 1uLL] = s;
        }
        return;
    }
    if (ftag == 3u && bits == 32u && stride == (uint16_t)(ch * 4u)) {
        if (ch == 2u) {
            memcpy(pcm, src, (size_t)n * 8u);
            return;
        }
        for (uint64_t i = 0uLL; i < n; i++) {
            float s;
            memcpy(&s, src + i * 4uLL, sizeof(s));
            pcm[i * 2uLL + 0uLL] = s;
            pcm[i * 2uLL + 1uLL] = s;
        }
        return;
    }
    for (uint64_t i = 0uLL; i < n; i++) {
        const float l = decode_wav_sample(src, ftag, bits);
        const float r = (ch == 2u) ? decode_wav_sample(src + samp_bytes, ftag, bits) : l;
        pcm[i * 2uLL + 0uLL] = l;
        pcm[i * 2uLL + 1uLL] = r;
        src += stride;
    }
}

#pragma GCC visibility pop
