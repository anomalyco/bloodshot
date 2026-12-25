// Private worker for src/project/schema/varispeed.blood. One forward f32le stereo stream feeds all
// windows on a source. The plan contains only checked, native-endian i64s.
#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS
#include <fcntl.h>
#include <io.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { BATCH = 8192, RADIUS = 48, PAD = RADIUS * 16 + 1, TABLE = 4096 };
typedef __int128 Wide;
typedef struct { float left, right; } Stereo;
typedef struct { int64_t at, a, b, c, scale; } Segment;
typedef struct {
    int64_t next, end, origin, low, high, p, q, count;
    Segment segments[255];
    int current;
    bool unity;
    FILE *output;
} Stem;

static Stem stems[16];
static Stereo samples[BATCH + 2 * PAD];
static double sinc[RADIUS * TABLE + 1];

static void fail(const char *message) {
    fprintf(stderr, "varispeed: %s\n", message);
    exit(EXIT_FAILURE);
}

static int64_t number(FILE *plan) {
    int64_t value;
    if (fread(&value, sizeof(value), 1, plan) != 1) fail("incomplete clock plan");
    return value;
}

static void open_stem(FILE *plan, Stem *stem, int slot) {
    stem->next = number(plan);
    stem->end = number(plan);
    stem->origin = number(plan);
    stem->low = number(plan);
    stem->high = number(plan);
    stem->p = number(plan);
    stem->q = number(plan);
    stem->count = number(plan);
    if (stem->next < 0 || stem->end <= stem->next || stem->end - stem->next > 120 * 48000 ||
        stem->low < 0 || stem->high <= stem->low || stem->p <= 0 || stem->q <= 0 ||
        stem->count < 1 || stem->count > 255) fail("invalid stem window");
    stem->unity = true;
    for (int i = 0; i < stem->count; ++i) {
        Segment *s = &stem->segments[i];
        if (fread(s, sizeof(*s), 1, plan) != 1 || s->scale <= 0 ||
            (i == 0 ? s->at != 0 : s->at <= s[-1].at)) fail("invalid clock segment");
        if (s->a || s->b != s->scale) stem->unity = false;
    }
    char name[32];
    snprintf(name, sizeof(name), "%d.f32", slot);
    stem->output = fopen(name, "wbx");
    if (!stem->output) fail("cannot create private stem");
}

static Stereo at(int64_t index, int64_t head, int64_t tail) {
    if (index < head || index >= tail) fail("source outside decoded window");
    return samples[index - head];
}

static Stereo filter(const Stem *stem, int64_t center, double phase, double speed,
                     int64_t head, int64_t tail, int64_t first, int64_t last) {
    if (!(speed > 0 && speed <= 16)) fail("invalid instantaneous speed");
    if (stem->unity && phase == 0 && center >= stem->low && center < stem->high)
        return at(center, head, tail);

    // Widen the Blackman-windowed sinc as speed rises to lower the cutoff.
    const double stretch = fmax(1, speed);
    const int radius = (int)ceil(RADIUS * stretch);
    const int64_t left = center - radius, right = center + radius + 1;
    double l = 0, r = 0, sum = 0;
    for (int64_t i = left < stem->low ? stem->low : left; i < right && i < stem->high; ++i) {
        double pos = fabs((double)(i - center) - phase) * (TABLE / stretch);
        if (pos >= RADIUS * TABLE) continue;
        int j = (int)pos;
        double w = sinc[j] + (sinc[j + 1] - sinc[j]) * (pos - j);
        sum += w;
        if (i < first || i >= last) continue;  // Silence outside the audio stream.
        Stereo value = at(i, head, tail);
        l += value.left * w;
        r += value.right * w;
    }
    if (!(sum > 0.005)) fail("empty filter support");
    return (Stereo){(float)(l / sum), (float)(r / sum)};
}

static void emit(Stem *stem, int64_t head, int64_t tail, int64_t stop, int64_t first, int64_t last) {
    // p/q samples per project frame. Evaluate the original polynomial at
    // each absolute sample center; cuts never reset phase or round the anchor.
    const Wide d = 2 * (Wide)stem->p;
    for (; stem->next < stem->end; ++stem->next) {
        Wide t = (2 * (Wide)stem->next + 1) * stem->q - d * stem->origin;
        Segment *s = &stem->segments[stem->current];
        while (stem->current + 1 < stem->count && t >= d * s[1].at) {
            ++stem->current;
            ++s;
        }
        Wide u = t - d * s->at;
        if (u < 0) fail("negative ramp time");
        Wide den = 2 * d * s->scale * stem->q;
        Wide num = s->c * d * d + u * (s->b * d + s->a * u);
        int64_t center = (int64_t)(num / den);
        if (tail < stop && center + PAD >= tail) break;

        Stereo value = {0};
        if (center >= first && center < last) {
            double phase = (double)(num % den - den / 2) / (double)den;
            double speed = (double)(s->b * d + 2 * (Wide)s->a * u) / (double)(d * s->scale);
            value = filter(stem, center, phase, speed, head, tail, first, last);
        }
        if (!isfinite(value.left) || !isfinite(value.right)) fail("non-finite audio");
        if (fwrite(&value, sizeof(value), 1, stem->output) != 1) fail("cannot write stem");
    }
}

int main(void) {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1) fail("cannot read binary stereo input");
#else
    umask(077);
#endif
    FILE *plan = fopen("plan", "rb");
    if (!plan) fail("missing private plan");
    int64_t head = number(plan), stop = number(plan), first = number(plan), last = number(plan);
    int64_t count = number(plan);
    if (count < 1 || count > 16 || first < 0 || head < first || stop <= head || stop > last)
        fail("invalid source window");
    for (int i = 0; i < count; ++i) open_stem(plan, &stems[i], i);
    if (getc(plan) != EOF || ferror(plan) || fclose(plan)) fail("invalid clock plan");

    sinc[0] = 0.935;
    for (int i = 1; i < RADIUS * TABLE; ++i) {
        double z = 3.14159265358979323846 * i / TABLE;
        sinc[i] = sin(0.935 * z) / z * (0.42 + 0.5 * cos(z / RADIUS) + 0.08 * cos(2 * z / RADIUS));
    }
    int64_t tail = head;
    while (tail < stop) {
        size_t n = stop - tail < BATCH ? (size_t)(stop - tail) : BATCH;
        if (fread(samples + (tail - head), sizeof(Stereo), n, stdin) != n) fail("short audio decode");
        tail += n;
        for (int i = 0; i < count; ++i) emit(&stems[i], head, tail, stop, first, last);
        if (tail == stop) break;
        // Preserve left taps for the first sample waiting on right taps.
        memmove(samples, samples + (tail - head - 2 * PAD), sizeof(Stereo) * 2 * PAD);
        head = tail - 2 * PAD;
    }
    if (getchar() != EOF || ferror(stdin)) fail("unexpected decoded audio length");
    for (int i = 0; i < count; ++i)
        if (stems[i].next != stems[i].end || fclose(stems[i].output)) fail("incomplete stem");
    return 0;
}
