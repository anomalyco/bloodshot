// One local, indexed movie. Walk compressed video timestamps alongside the AAC
// decoder, then seek the same demuxer for pictures. The decoder returns planar
// samples and RGB pixels. Selection, sample windows, peaks and layout live in Blood.
#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/opt.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if LIBAVFILTER_VERSION_MAJOR < 11
#error "bloodshot frames needs FFmpeg 8 or newer"
#endif

typedef struct {
    AVFormatContext *input;
    AVStream *video, *audio;
    AVCodecContext *pictures, *sound;
    AVFrame *frame, *rgb;
    AVPacket *packet;
    AVFilterGraph *graph;
    AVFilterContext *source, *sink;
    int graph_src_w, graph_src_h, graph_src_fmt;
    int graph_colorspace, graph_range, graph_chroma_loc;
    int graph_out_w, graph_out_h;
    int64_t step, last;
    uint8_t *seen;
    uint64_t needed, verified;
    bool eof, finished_audio;
} Movie;

static _Thread_local char problem[256];

static int error(const char *message) {
    snprintf(problem, sizeof(problem), "%s", message);
    return 0;
}

uint64_t bloodshot_frames_error(uint8_t *out, size_t capacity) {
    if (!out || !capacity) return 0;
    size_t n = strlen(problem);
    if (n > capacity) n = capacity;
    memcpy(out, problem, n);
    return n;
}

void bloodshot_frames_close(uint64_t id) {
    Movie *m = (Movie *)(uintptr_t)id;
    if (!m) return;
    avcodec_free_context(&m->sound);
    avcodec_free_context(&m->pictures);
    av_frame_free(&m->frame);
    av_frame_free(&m->rgb);
    av_packet_free(&m->packet);
    avfilter_graph_free(&m->graph);
    avformat_close_input(&m->input);
    free(m->seen);
    free(m);
}

static AVCodecContext *decoder(AVStream *s, int threads) {
    const AVCodec *codec = avcodec_find_decoder(s->codecpar->codec_id);
    if (!codec) return NULL;
    AVCodecContext *ctx = avcodec_alloc_context3(codec);
    if (ctx && avcodec_parameters_to_context(ctx, s->codecpar) >= 0) {
        ctx->pkt_timebase = s->time_base;
        ctx->thread_count = threads;
        ctx->err_recognition = AV_EF_EXPLODE;
        if (avcodec_open2(ctx, codec, NULL) >= 0) return ctx;
    }
    avcodec_free_context(&ctx);
    return NULL;
}

static bool square(AVRational sar) {
    return !sar.num || sar.num == sar.den;
}

static bool open_streams(Movie *m, const char *path, bool sound) {
    // Force the file protocol and MOV demuxer. Don't accept URLs, playlists or
    // external media references. The caller has resolved a regular local file.
    const AVInputFormat *mov = av_find_input_format("mov");
    AVDictionary *options = NULL;
    int status = -1;
    if (mov && av_dict_set(&options, "protocol_whitelist", "file", 0) >= 0 &&
        av_dict_set(&options, "enable_drefs", "0", 0) >= 0)
        status = avformat_open_input(&m->input, path, mov, &options);
    av_dict_free(&options);
    if (status < 0) return error("cannot open local MP4/MOV");
    for (unsigned i = 0; i < m->input->nb_streams; ++i) {
        AVStream *s = m->input->streams[i];
        if (!m->video && s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            !(s->disposition & (AV_DISPOSITION_ATTACHED_PIC | AV_DISPOSITION_TIMED_THUMBNAILS)))
            m->video = s;
        if (sound && !m->audio && s->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) m->audio = s;
        if (s != m->video && s != m->audio) s->discard = AVDISCARD_ALL;
    }
    AVStream *v = m->video;
    if (!v || v->codecpar->codec_id != AV_CODEC_ID_H264)
        return error("expected H.264 video in MP4/MOV; try bloodshot review");
    AVCodecParameters *p = v->codecpar;
    if (p->width < 2 || p->width > 8192 || p->height < 2 || p->height > 8192 ||
        (int64_t)p->width * p->height > 40000000 || p->width % 2 || p->height % 2 ||
        !square(v->sample_aspect_ratio) || !square(p->sample_aspect_ratio) ||
        av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data,
                                AV_PKT_DATA_DISPLAYMATRIX))
        return error("expected unrotated, even-sized, square-pixel video; try bloodshot review");
    // With a MOV time base of 1/clock these limits also bound every sample-clock
    // multiplication in Blood, including the end of the last picture.
    if (v->nb_frames <= 0 || v->nb_frames > 2000000 ||
        v->time_base.num != 1 || v->time_base.den <= 0 ||
        v->start_time < 0 || v->start_time > (INT64_C(1) << 40) ||
        v->duration <= 0 || v->duration > (INT64_C(1) << 40) || v->duration % v->nb_frames)
        return error("expected indexed constant-rate video (up to 2000000 frames); try bloodshot review");
    m->step = v->duration / v->nb_frames;
    m->last = -1;
    if (m->audio) {
        AVCodecParameters *a = m->audio->codecpar;
        if (a->codec_id != AV_CODEC_ID_AAC || a->sample_rate <= 0 || a->sample_rate > 192000 ||
            a->ch_layout.nb_channels < 1 || a->ch_layout.nb_channels > 8 ||
            m->audio->time_base.num != 1 || m->audio->time_base.den != a->sample_rate)
            return error("expected AAC on its sample clock; use --no-audio or bloodshot review");
        m->sound = decoder(m->audio, 1);
        if (!m->sound) return error("cannot open AAC decoder");
    }
    m->finished_audio = !m->sound;
    m->packet = av_packet_alloc();
    m->frame = av_frame_alloc();
    m->rgb = av_frame_alloc();
    m->pictures = decoder(v, 4);
    if (!m->packet || !m->frame || !m->rgb || !m->pictures)
        return error("cannot initialize H.264 decoder and RGB conversion");
    return true;
}

uint64_t bloodshot_frames_open(const uint8_t *path, size_t n, uint64_t sound,
                                  uint64_t *meta, size_t fields) {
    if (!path || !n || n >= 4096 || memchr(path, 0, n) || !meta || fields != 8)
        return error("invalid movie path");
    char name[4096];
    memcpy(name, path, n);
    name[n] = 0;
    Movie *m = calloc(1, sizeof(*m));
    if (!m) return error("out of memory opening movie");
    uint64_t id = (uint64_t)(uintptr_t)m;
    if (!open_streams(m, name, sound)) {
        bloodshot_frames_close(id);
        return 0;
    }
    AVStream *v = m->video;
    meta[0] = v->codecpar->width;
    meta[1] = v->codecpar->height;
    meta[2] = v->nb_frames;
    meta[3] = v->start_time;
    meta[4] = m->step;
    meta[5] = v->time_base.den;
    meta[6] = m->audio ? m->audio->codecpar->sample_rate : 0;
    meta[7] = m->audio ? m->audio->codecpar->ch_layout.nb_channels : 0;
    return id;
}

// A nominal rate is insufficient for frame-number seeks. Account for every
// presentation slot through the requested boundary, including reordered packets.
static bool observe(Movie *m, AVPacket *p) {
    AVStream *v = m->video;
    if (p->pts < v->start_time || p->pts >= v->start_time + v->duration ||
        p->duration != m->step || (p->pts - v->start_time) % m->step ||
        p->flags & (AV_PKT_FLAG_DISCARD | AV_PKT_FLAG_CORRUPT))
        return error("video is off the constant-rate grid; try bloodshot review");
    uint64_t ordinal = (p->pts - v->start_time) / m->step;
    if (ordinal < m->needed) {
        if (m->seen[ordinal]) return error("duplicate video timestamp");
        m->seen[ordinal] = (p->flags & AV_PKT_FLAG_KEY) ? 2 : 1;
        m->verified++;
    }
    return true;
}

static bool read_packet(Movie *m) {
    av_packet_unref(m->packet);
    int result = av_read_frame(m->input, m->packet);
    if (result == AVERROR_EOF) m->eof = true;
    else if (result < 0) return error("cannot read movie packet");
    return true;
}

// Returns the number of samples per plane, zero when both clocks are ready,
// or -1 on failure. Let libavcodec apply AAC skip_samples and discard padding.
// Never seek or flush the audio decoder before the last requested window.
int64_t bloodshot_frames_scan(uint64_t id, uint64_t needed, uint64_t end,
                                 uint64_t *pts, size_t fields, float *pcm, size_t capacity) {
    Movie *m = (Movie *)(uintptr_t)id;
    if (!m || !pts || fields != 1 || (!pcm && capacity)) {
        error("invalid or oversized video window");
        return -1;
    }
    if (!m->seen) {
        if (!needed || needed > (uint64_t)m->video->nb_frames ||
            !(m->seen = calloc(needed, 1))) {
            error("invalid or oversized video window");
            return -1;
        }
        m->needed = needed;
    } else if (needed != m->needed) {
        error("invalid or oversized video window");
        return -1;
    }
    for (;;) {
        if (!m->finished_audio) {
            int status = avcodec_receive_frame(m->sound, m->frame);
            if (!status) {
                AVFrame *f = m->frame;
                int channels = m->audio->codecpar->ch_layout.nb_channels;
                if (f->pts < 0 || f->nb_samples < 1 || f->sample_rate != m->audio->codecpar->sample_rate ||
                    f->format != AV_SAMPLE_FMT_FLTP || f->ch_layout.nb_channels != channels ||
                    (size_t)f->nb_samples > capacity / channels || f->flags & AV_FRAME_FLAG_CORRUPT) {
                    error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
                    return -1;
                }
                for (int c = 0; c < channels; ++c)
                    memcpy(pcm + (size_t)c * (size_t)f->nb_samples, f->extended_data[c],
                           (size_t)f->nb_samples * sizeof(float));
                *pts = f->pts;
                if (*pts + f->nb_samples >= end) m->finished_audio = true;
                return f->nb_samples;
            }
            if (status == AVERROR_EOF) m->finished_audio = true;
            else if (status != AVERROR(EAGAIN) || m->eof) {
                error("AAC decode failed");
                return -1;
            }
        }
        if (m->finished_audio && m->verified == needed) {
            if (m->audio) m->audio->discard = AVDISCARD_ALL;
            return 0;
        }
        if (m->eof) {
            error("incomplete video timestamp grid");
            return -1;
        }
        if (!read_packet(m)) return -1;
        AVPacket *p = m->packet;
        if (!m->eof && p->stream_index == m->video->index && !observe(m, p)) return -1;
        if (!m->finished_audio && (m->eof || p->stream_index == m->audio->index) &&
            avcodec_send_packet(m->sound, m->eof ? NULL : p) < 0) {
            error("invalid AAC packet");
            return -1;
        }
    }
}

static bool picture(Movie *m, int64_t index) {
    if (m->last == index) return true;
    // A seek to the requested PTS can skip a B-picture near a GOP boundary.
    // Seek to the preceding sync picture, and keep decoding within a GOP.
    int64_t key = index;
    while (key > 0 && m->seen[key] != 2 && key != m->last) --key;
    int64_t start = m->video->start_time;
    if (m->last < 0 || index < m->last || (key > m->last && index > m->last + 1)) {
        if (m->seen[key] != 2) return error("cannot seek to a sync picture");
        m->last = -1;
        if (av_seek_frame(m->input, m->video->index, start + key * m->step, AVSEEK_FLAG_BACKWARD) < 0)
            return error("cannot seek to a sync picture");
        avcodec_flush_buffers(m->pictures);
        m->eof = false;
    }
    m->last = -1;
    int64_t wanted = start + index * m->step;
    for (;;) {
        AVFrame *f = m->frame;
        int status = avcodec_receive_frame(m->pictures, f);
        if (!status) {
            if (f->pts == AV_NOPTS_VALUE || f->pts > wanted || (f->flags & AV_FRAME_FLAG_CORRUPT))
                return error("decoded frame disagrees with presentation clock");
            if (f->pts < wanted) continue;
            m->last = index;
            return true;
        }
        if (status != AVERROR(EAGAIN) || m->eof) return error("missing or invalid video frame");
        do {
            if (!read_packet(m)) return false;
        } while (!m->eof && m->packet->stream_index != m->video->index);
        if (avcodec_send_packet(m->pictures, m->eof ? NULL : m->packet) < 0)
            return error("invalid H.264 packet");
    }
}

static AVFilterContext *append_filter(Movie *m, AVFilterContext *prev, const char *name,
                                      const char *options) {
    const AVFilter *filter = avfilter_get_by_name(name);
    AVFilterContext *next;
    if (!prev || !filter ||
        avfilter_graph_create_filter(&next, filter, name, options, NULL, m->graph) < 0 ||
        avfilter_link(prev, 0, next, 0) < 0) return NULL;
    return next;
}

static void reset_scale(Movie *m) {
    avfilter_graph_free(&m->graph);
    m->source = m->sink = NULL;
    m->graph_src_w = m->graph_src_h = 0;
    m->graph_src_fmt = AV_PIX_FMT_NONE;
    m->graph_colorspace = m->graph_range = m->graph_chroma_loc = 0;
    m->graph_out_w = m->graph_out_h = 0;
}

static bool scale_matches(const Movie *m, const AVFrame *f, int width, int height) {
    return m->graph &&
           m->graph_src_w == f->width && m->graph_src_h == f->height &&
           m->graph_src_fmt == f->format &&
           m->graph_colorspace == (int)f->colorspace &&
           m->graph_range == (int)f->color_range &&
           m->graph_chroma_loc == (int)f->chroma_location &&
           m->graph_out_w == width && m->graph_out_h == height;
}

// Use the installed scale filter just like review. Its treatment of source
// chroma siting varies across FFmpeg releases. Reuse one graph while the
// source frame properties and requested output dimensions stay unchanged.
static bool start_scale(Movie *m, int width, int height) {
    reset_scale(m);
    const AVFilter *buffer = avfilter_get_by_name("buffer");
    m->graph = avfilter_graph_alloc();
    if (!buffer || !m->graph) return false;
    m->graph->nb_threads = 1;
    m->source = avfilter_graph_alloc_filter(m->graph, buffer, "in");
    if (!m->source) return false;
    AVFrame *f = m->frame;
    // Older buffer filters take the location only on the frame itself.
    int loc = av_opt_set_int(m->source, "chroma_location", f->chroma_location, AV_OPT_SEARCH_CHILDREN);
    if (loc < 0 && loc != AVERROR_OPTION_NOT_FOUND) return false;
    char options[192];
    snprintf(options, sizeof(options),
             "video_size=%dx%d:pix_fmt=yuv420p:time_base=1/%d:sar=1/1:colorspace=%d:range=%d",
             f->width, f->height, m->video->time_base.den, f->colorspace, f->color_range);
    if (avfilter_init_str(m->source, options) < 0) return false;
    snprintf(options, sizeof(options), "%d:%d:reset_sar=1", width, height);
    AVFilterContext *scale = append_filter(m, m->source, "scale", options);
    AVFilterContext *format = append_filter(m, scale, "format", "rgb24");
    m->sink = append_filter(m, format, "buffersink", NULL);
    if (!m->sink || avfilter_graph_config(m->graph, NULL) < 0) return false;
    m->graph_src_w = f->width;
    m->graph_src_h = f->height;
    m->graph_src_fmt = f->format;
    m->graph_colorspace = (int)f->colorspace;
    m->graph_range = (int)f->color_range;
    m->graph_chroma_loc = (int)f->chroma_location;
    m->graph_out_w = width;
    m->graph_out_h = height;
    return true;
}

uint64_t bloodshot_frames_rgb(uint64_t id, uint64_t index, uint64_t width, uint64_t height,
                                 uint8_t *out, size_t size) {
    Movie *m = (Movie *)(uintptr_t)id;
    if (!m || !out || !width || width > 8192 || !height || height > 8192 ||
        size != width * height * 3 || index >= m->verified || m->verified != m->needed)
        return error("invalid video request");
    if (!picture(m, (int64_t)index)) return 0;
    AVFrame *f = m->frame, *rgb = m->rgb;
    // Some decoders still use the legacy pixel format for full-range AVC.
    if (f->format == AV_PIX_FMT_YUVJ420P) {
        f->format = AV_PIX_FMT_YUV420P;
        f->color_range = AVCOL_RANGE_JPEG;
    }
    if (f->width != m->video->codecpar->width || f->height != m->video->codecpar->height ||
        f->format != AV_PIX_FMT_YUV420P || !square(f->sample_aspect_ratio) ||
        f->flags & AV_FRAME_FLAG_INTERLACED || f->color_trc == AVCOL_TRC_SMPTE2084 ||
        f->color_trc == AVCOL_TRC_ARIB_STD_B67 || f->color_primaries == AVCOL_PRI_BT2020 ||
        av_frame_get_side_data(f, AV_FRAME_DATA_DISPLAYMATRIX))
        return error("expected progressive SDR 8-bit 4:2:0 video; try bloodshot review");
    if (!scale_matches(m, f, (int)width, (int)height) &&
        !start_scale(m, (int)width, (int)height)) {
        reset_scale(m);
        return error("cannot initialize FFmpeg scale and RGB filters");
    }
    av_frame_unref(rgb);
    if (av_buffersrc_write_frame(m->source, f) < 0 || av_buffersink_get_frame(m->sink, rgb) < 0 ||
        rgb->format != AV_PIX_FMT_RGB24 || rgb->width != (int)width ||
        rgb->height != (int)height || rgb->pts != f->pts) return error("cannot convert video to RGB");
    for (int y = 0; y < rgb->height; ++y)
        memcpy(out + width * y * 3, rgb->data[0] + rgb->linesize[0] * y, width * 3);
    return 1;
}
