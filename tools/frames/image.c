// The same Plex Mono captions as scripts/review.py, without launching magick
// for each tile. All text is generated from frame indices, times and peaks.
#include <libavcodec/avcodec.h>
#if __has_include(<MagickWand/MagickWand.h>)
#include <MagickWand/MagickWand.h>
#else
#include <wand/MagickWand.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

uint64_t bloodshot_frames_label(const uint8_t *path, size_t n, const uint8_t *text, size_t len,
                                    uint64_t width, uint64_t points, uint8_t *pixels, size_t capacity) {
    if (!path || !n || n >= 4096 || memchr(path, 0, n) || !text || !len || len >= 128 ||
        memchr(text, 0, len) || !pixels || !width || width > 512 || !points || points > 18 ||
        capacity != width * 40 * 3) return 0;
    char font[4096], line[128];
    memcpy(font, path, n);
    font[n] = 0;
    memcpy(line, text, len);
    line[len] = 0;

    if (!IsMagickWandInstantiated()) {
        MagickWandGenesis();
        atexit(MagickWandTerminus);
    }
    MagickWand *image = NewMagickWand();
    PixelWand *color = NewPixelWand();
    DrawingWand *draw = NewDrawingWand();
    int ok = 0;
    if (image && color && draw && PixelSetColor(color, "#191a1c") &&
        MagickNewImage(image, width, 40, color) && PixelSetColor(color, "white") &&
        DrawSetFont(draw, font)) {
        DrawSetFillColor(draw, color);
        DrawSetFontSize(draw, (double)points);
        DrawSetGravity(draw, CenterGravity);
        ok = MagickAnnotateImage(image, draw, 0, 0, 0, line) &&
             MagickExportImagePixels(image, 0, 0, width, 40, "RGB", CharPixel, pixels);
    }
    if (draw) DestroyDrawingWand(draw);
    if (color) DestroyPixelWand(color);
    if (image) DestroyMagickWand(image);
    return ok;
}

// One encoder, one RGB24 image. Keep publication in Blood so a failed
// conversion or encode never replaces the previous PNG.
uint64_t bloodshot_frames_png(uint64_t width, uint64_t height, const uint8_t *pixels,
                                  size_t size, uint8_t *output, size_t capacity) {
    if (!width || !height || width > 16384 || height > 16384 || width * height > 40000000 ||
        !pixels || size != width * height * 3 || !output || !capacity) return 0;
    const AVCodec *png = avcodec_find_encoder(AV_CODEC_ID_PNG);
    if (!png) return 0;
    AVCodecContext *ctx = avcodec_alloc_context3(png);
    AVPacket *packet = av_packet_alloc();
    AVFrame *frame = av_frame_alloc();
    size_t n = 0;
    if (!ctx || !frame || !packet) goto done;
    ctx->pix_fmt = AV_PIX_FMT_RGB24;
    ctx->width = (int)width;
    ctx->height = (int)height;
    ctx->time_base = (AVRational){1, 1};
    ctx->thread_count = 1;
    ctx->compression_level = 3;
    if (avcodec_open2(ctx, png, NULL) < 0) goto done;
    frame->format = ctx->pix_fmt;
    frame->width = ctx->width;
    frame->height = ctx->height;
    frame->data[0] = (uint8_t *)pixels;
    frame->linesize[0] = ctx->width * 3;
    frame->pts = 0;
    if (avcodec_send_frame(ctx, frame) < 0 || avcodec_receive_packet(ctx, packet) < 0 ||
        packet->size <= 0 || (size_t)packet->size > capacity) goto done;
    n = (size_t)packet->size;
    memcpy(output, packet->data, n);
done:
    av_frame_free(&frame);
    av_packet_free(&packet);
    avcodec_free_context(&ctx);
    return n;
}
