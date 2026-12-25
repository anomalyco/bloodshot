// Local AppKit NSEvent monitor for secondary and other mouse buttons in the interactive viewer.
//
// The shared shell dispatches secondary and other mouse events to AppKit, bypassing its HostEvent
// inbox. Only the visible viewer installs this local monitor. Coordinates match the flipped,
// sixteenth-point shell wire format. Keep the latest drag point, but never coalesce across a
// button transition.
//
// Compiled with: -std=c23 -fobjc-arc -Wall -Wextra -Werror

#import <AppKit/AppKit.h>
#import "err_shared.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Past this line only a BLOODSHOT_EXPORT function is visible outside the linked image (err_shared.h).
#pragma GCC visibility push(hidden)

typedef enum {
    BS_VIEWER_MOUSE_STOP = 0u,
    BS_VIEWER_MOUSE_START = 1u,
    BS_VIEWER_MOUSE_POP = 2u,
    BS_VIEWER_MOUSE_HAS_MOTION = 3u,
} BsViewerMouseOp;

enum { BS_VIEWER_MOUSE_QUEUE_CAP = 64u };

typedef struct { int32_t kind, mods, x, y; } BsMouse;
static id bmMouseMonitor;
static BsMouse bmMouseQueue[BS_VIEWER_MOUSE_QUEUE_CAP];
static unsigned bmMouseCount;

BLOODSHOT_EXPORT uint32_t bloodshot_viewer_mouse(uint32_t op, int32_t *out, size_t count) {
    if (op == BS_VIEWER_MOUSE_HAS_MOTION && bmMouseMonitor) {
        @autoreleasepool {
            NSEventMask motion = NSEventMaskLeftMouseDragged | NSEventMaskRightMouseDragged |
                                 NSEventMaskOtherMouseDragged | NSEventMaskScrollWheel;
            return [NSApp nextEventMatchingMask:motion untilDate:nil
                                          inMode:NSDefaultRunLoopMode dequeue:NO] != nil;
        }
    }
    if (op == BS_VIEWER_MOUSE_STOP) {
        if (bmMouseMonitor) [NSEvent removeMonitor:bmMouseMonitor];
        bmMouseMonitor = nil;
        bmMouseCount = 0;
    } else if (op == BS_VIEWER_MOUSE_START && !bmMouseMonitor) {
        NSEventMask mask = NSEventMaskRightMouseDown | NSEventMaskRightMouseDragged | NSEventMaskRightMouseUp |
                           NSEventMaskOtherMouseDown | NSEventMaskOtherMouseDragged | NSEventMaskOtherMouseUp;
        bmMouseMonitor = [NSEvent addLocalMonitorForEventsMatchingMask:mask handler:^NSEvent *(NSEvent *e) {
            NSView *view = e.window.contentView;
            if (!view || (e.buttonNumber != 1 && e.buttonNumber != 2)) return e;
            NSPoint pt = [view convertPoint:e.locationInWindow fromView:nil];
            int kind = e.type == NSEventTypeRightMouseDown || e.type == NSEventTypeOtherMouseDown ? 4 :
                       e.type == NSEventTypeRightMouseUp || e.type == NSEventTypeOtherMouseUp ? 5 : 3;
            if (kind == 4 && !NSPointInRect(pt, view.bounds)) return e;
            if (!view.isFlipped) pt.y = NSMaxY(view.bounds) - pt.y;
            NSEventModifierFlags flags = e.modifierFlags;
            int mods = (e.buttonNumber == 1 ? 16 : 32) |
                (flags & NSEventModifierFlagCommand ? 1 : 0) | (flags & NSEventModifierFlagShift ? 2 : 0) |
                (flags & NSEventModifierFlagOption ? 4 : 0) | (flags & NSEventModifierFlagControl ? 8 : 0);
            if (bmMouseCount == BS_VIEWER_MOUSE_QUEUE_CAP ||
                (kind == 3 && bmMouseCount && bmMouseQueue[bmMouseCount - 1].kind == 3))
                --bmMouseCount;
            bmMouseQueue[bmMouseCount++] =
                (BsMouse){kind, mods, (int32_t)lround(pt.x * 16), (int32_t)lround(pt.y * 16)};
            return nil;
        }];
    } else if (op == BS_VIEWER_MOUSE_POP && bmMouseCount && count >= 4) {
        memcpy(out, bmMouseQueue, sizeof(BsMouse));
        memmove(bmMouseQueue, bmMouseQueue + 1, --bmMouseCount * sizeof(BsMouse));
        return 1;
    }
    return 0;
}
