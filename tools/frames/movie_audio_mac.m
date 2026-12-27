// Planar float32 AAC streaming for the macOS AVFoundation movie reader.
// Priming and padding are trimmed by AVAssetReader; sample windows and peaks live in Blood.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror
#import "movie_mac_internal.h"

#include <stdlib.h>
#include <string.h>

#pragma GCC visibility push(hidden)

bool bs_frames_start_audio_reader(BsFramesMovie *m) {
    NSError *err = nil;
    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:m->asset error:&err];
    if (!reader || err) return false;
    NSDictionary *settings = @{
        AVFormatIDKey: @(kAudioFormatLinearPCM),
        AVSampleRateKey: @(m->rate),
        AVNumberOfChannelsKey: @(m->channels),
        AVLinearPCMBitDepthKey: @32,
        AVLinearPCMIsFloatKey: @YES,
        AVLinearPCMIsBigEndianKey: @NO,
        AVLinearPCMIsNonInterleaved: @YES,
    };
    AVAssetReaderTrackOutput *out = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:m->audio
                                                                              outputSettings:settings];
    out.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:out]) return false;
    [reader addOutput:out];
    if (![reader startReading]) return false;
    m->audio_reader = reader;
    m->audio_out = out;
    return true;
}

static bool fill_pending_audio(BsFramesMovie *m) {
    for (;;) {
        CMSampleBufferRef sb = [m->audio_out copyNextSampleBuffer];
        if (!sb) {
            if (m->audio_reader.status == AVAssetReaderStatusCompleted) {
                m->finished_audio = true;
                return true;
            }
            bs_frames_set_error("AAC decode failed");
            return false;
        }
        CMItemCount num_samples = CMSampleBufferGetNumSamples(sb);
        if (num_samples <= 0) {
            CFRelease(sb);
            continue;
        }
        int64_t pts = 0;
        if (!bs_frames_time_to_ticks_round(CMSampleBufferGetPresentationTimeStamp(sb), (int32_t)m->rate, &pts) ||
            pts < 0) {
            CFRelease(sb);
            bs_frames_set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
            return false;
        }
        size_t abl_size = 0;
        OSStatus st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sb, &abl_size, NULL, 0, NULL, NULL,
            kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, NULL);
        if (st != noErr || abl_size == 0) {
            CFRelease(sb);
            bs_frames_set_error("AAC decode failed");
            return false;
        }
        AudioBufferList *abl = malloc(abl_size);
        CMBlockBufferRef block = NULL;
        if (!abl) {
            CFRelease(sb);
            bs_frames_set_error("out of memory decoding AAC");
            return false;
        }
        st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sb, NULL, abl, abl_size, NULL, NULL,
            kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment, &block);
        if (st != noErr || abl->mNumberBuffers != m->channels) {
            if (block) CFRelease(block);
            free(abl);
            CFRelease(sb);
            bs_frames_set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
            return false;
        }
        size_t n = (size_t)num_samples;
        if (n > SIZE_MAX / (sizeof(float) * (size_t)m->channels)) {
            if (block) CFRelease(block);
            free(abl);
            CFRelease(sb);
            bs_frames_set_error("out of memory decoding AAC");
            return false;
        }
        size_t total = n * (size_t)m->channels;
        if (total > m->pending_cap) {
            float *grown = realloc(m->pending_pcm, total * sizeof(float));
            if (!grown) {
                if (block) CFRelease(block);
                free(abl);
                CFRelease(sb);
                bs_frames_set_error("out of memory decoding AAC");
                return false;
            }
            m->pending_pcm = grown;
            m->pending_cap = total;
        }
        bool ok = true;
        for (uint32_t c = 0; c < m->channels; ++c) {
            if (!abl->mBuffers[c].mData || abl->mBuffers[c].mDataByteSize < n * sizeof(float)) {
                ok = false;
                break;
            }
            memcpy(m->pending_pcm + (size_t)c * n, abl->mBuffers[c].mData, n * sizeof(float));
        }
        if (block) CFRelease(block);
        free(abl);
        CFRelease(sb);
        if (!ok) {
            bs_frames_set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
            return false;
        }
        m->pending_len = n;
        m->pending_off = 0;
        m->pending_pts = (uint64_t)pts;
        return true;
    }
}

int64_t bs_frames_read_audio(BsFramesMovie *m, uint64_t end, uint64_t *pts,
                             float *pcm, size_t capacity) {
    if (m->finished_audio) return 0;
    size_t max_per_ch = capacity / (size_t)m->channels;
    if (max_per_ch == 0) {
        bs_frames_set_error("unexpected AAC format or timestamp; use --no-audio or bloodshot review");
        return -1;
    }

    if (m->pending_off >= m->pending_len) {
        if (!fill_pending_audio(m)) return -1;
        if (m->finished_audio) return 0;
    }

    size_t avail = m->pending_len - m->pending_off;
    size_t take = avail < max_per_ch ? avail : max_per_ch;
    for (uint32_t c = 0; c < m->channels; ++c) {
        memcpy(pcm + (size_t)c * take,
               m->pending_pcm + (size_t)c * m->pending_len + m->pending_off,
               take * sizeof(float));
    }
    uint64_t chunk_pts = m->pending_pts + (uint64_t)m->pending_off;
    m->pending_off += take;
    *pts = chunk_pts;
    if (chunk_pts + (uint64_t)take >= end) {
        m->finished_audio = true;
        if (m->audio_reader) {
            [m->audio_reader cancelReading];
            m->audio_reader = nil;
            m->audio_out = nil;
        }
    }
    return (int64_t)take;
}

#pragma GCC visibility pop
