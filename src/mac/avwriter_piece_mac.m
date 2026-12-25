// A piece: a short run of frames as fragmented MP4, so a web page can append it to a playing video.
// AVAssetWriter gives the header and the one segment to this delegate instead of writing a file.
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import "avwriter_internal.h"

#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

@implementation BsAvPiece {
    NSString *_path;
    int _fd;
    int _errno;
}

- (instancetype)initWithPath:(NSString *)path {
    self = [super init];
    if (self) { _path = path; _fd = -1; }
    return self;
}

- (void)dealloc {
    if (_fd >= 0) (void)close(_fd);
}

- (void)assetWriter:(AVAssetWriter *)writer didOutputSegmentData:(NSData *)data segmentType:(AVAssetSegmentType)type {
    (void)writer; (void)type;
    @synchronized (self) {
        if (_errno) return;
        // Straight to a file of its own: never through a link, never over a file that is there.
        if (_fd < 0) _fd = open(_path.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        if (_fd < 0) { _errno = errno; return; }
        [data enumerateByteRangesUsingBlock:^(const void *bytes, NSRange range, BOOL *stop) {
            for (size_t at = 0; at < range.length;) {
                const ssize_t n = write(self->_fd, (const uint8_t *)bytes + at, range.length - at);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    self->_errno = n < 0 ? errno : EIO;
                    *stop = YES;
                    return;
                }
                at += (size_t)n;
            }
        }];
    }
}

- (bool)finish {
    @synchronized (self) {
        if (_fd < 0 && !_errno) { bs_av_set_error("the video piece is empty"); return false; }
        if (_fd >= 0 && close(_fd) && !_errno) _errno = errno;
        _fd = -1;
        if (!_errno) return true;
        bs_av_set_error([NSString stringWithFormat:@"cannot write the video piece: %s", strerror(_errno)].UTF8String);
        return false;
    }
}

@end

AVAssetWriter *bs_av_piece_open(NSString *path, BsAvPiece **out_piece) {
    AVAssetWriter *writer = [[AVAssetWriter alloc] initWithContentType:[UTType typeWithIdentifier:AVFileTypeMPEG4]];
    BsAvPiece *piece = [[BsAvPiece alloc] initWithPath:path];
    writer.outputFileTypeProfile = AVFileTypeProfileMPEG4AppleHLS;
    // Longer than any piece: everything after the header is one segment, sent when writing ends.
    writer.preferredOutputSegmentInterval = CMTimeMake(3600, 1);
    writer.initialSegmentStartTime = kCMTimeZero;
    writer.delegate = piece;
    *out_piece = piece;
    return writer;
}
