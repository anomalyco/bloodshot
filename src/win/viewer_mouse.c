// Thread-local Win32 message hook for secondary and middle mouse buttons in the interactive viewer.
//
// The pinned Windows shell forwards only the primary button into its HostEvent inbox. Only the
// visible viewer installs these thread-local hooks (never a global hook). Coordinates match the
// top-left, sixteenth-point shell wire format. Keep the latest drag point, but never coalesce
// across a button transition.
//
// Uses message MK_* flags and thread-queue GetKeyState (never global hardware state) so other
// focused windows cannot leak button or modifier state.
//
// Compiled with: -std=c23 -Wall -Wextra -Werror

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef enum {
    BS_VIEWER_MOUSE_STOP = 0u,
    BS_VIEWER_MOUSE_START = 1u,
    BS_VIEWER_MOUSE_POP = 2u,
    BS_VIEWER_MOUSE_HAS_MOTION = 3u,
} BsViewerMouseOp;

enum {
    BS_VIEWER_MOUSE_QUEUE_CAP = 64u,
    BS_MOUSE_MOVE = 3,
    BS_MOUSE_DOWN = 4,
    BS_MOUSE_UP = 5,
    BS_BTN_RIGHT = 16u,
    BS_BTN_MIDDLE = 32u,
};

typedef struct {
    int32_t kind, mods, x, y;
} BsMouse;

static HHOOK bm_get_hook;
static HHOOK bm_call_hook;
static DWORD bm_thread_id;
static bool bm_atexit_registered;
static BsMouse bm_queue[BS_VIEWER_MOUSE_QUEUE_CAP];
static unsigned bm_count;
static uint32_t bm_held;
static HWND bm_hwnd;
static bool bm_captured;
static int32_t bm_last_x;
static int32_t bm_last_y;

static int bm_lparam_x(LPARAM lp) {
    return (int)(short)(uint16_t)((uintptr_t)lp & 0xFFFFu);
}

static int bm_lparam_y(LPARAM lp) {
    return (int)(short)(uint16_t)(((uintptr_t)lp >> 16) & 0xFFFFu);
}

static int32_t bm_clamp_fp16(double v) {
    if (!isfinite(v)) return 0;
    double scaled = v * 16.0;
    if (scaled < -160000000.0) return -160000000;
    if (scaled > 160000000.0) return 160000000;
    return (int32_t)llround(scaled);
}

static void bm_to_fp16(HWND hwnd, LPARAM lp, int32_t *out_x, int32_t *out_y) {
    UINT dpi = hwnd ? GetDpiForWindow(hwnd) : 0u;
    double scale = dpi >= 48u ? (double)dpi / 96.0 : 1.0;
    *out_x = bm_clamp_fp16((double)bm_lparam_x(lp) / scale);
    *out_y = bm_clamp_fp16((double)bm_lparam_y(lp) / scale);
}

// Matches src/mac/viewer_mouse_mac.m: 1 = Win/Command, 2 = Shift, 4 = Alt/Option, 8 = Control.
static int32_t bm_key_mods(WPARAM mk) {
    int32_t mods = 0;
    if (((GetKeyState(VK_LWIN) | GetKeyState(VK_RWIN)) & 0x8000) != 0) mods |= 1;
    if ((mk & MK_SHIFT) != 0u || (GetKeyState(VK_SHIFT) & 0x8000) != 0) mods |= 2;
    if ((GetKeyState(VK_MENU) & 0x8000) != 0) mods |= 4;
    if ((mk & MK_CONTROL) != 0u || (GetKeyState(VK_CONTROL) & 0x8000) != 0) mods |= 8;
    return mods;
}

static void bm_push(int32_t kind, int32_t mods, int32_t x, int32_t y) {
    if (bm_count == BS_VIEWER_MOUSE_QUEUE_CAP ||
        (kind == BS_MOUSE_MOVE && bm_count > 0u && bm_queue[bm_count - 1u].kind == BS_MOUSE_MOVE)) {
        --bm_count;
    }
    bm_queue[bm_count++] = (BsMouse){kind, mods, x, y};
}

static void bm_swallow(MSG *msg) {
    msg->message = WM_NULL;
    msg->wParam = 0;
    msg->lParam = 0;
}

static void bm_release_capture(bool release) {
    HWND cap = bm_hwnd;
    bool owned = bm_captured;
    bm_hwnd = NULL;
    bm_captured = false;
    if (release && owned && cap && GetCurrentThreadId() == bm_thread_id && GetCapture() == cap) {
        (void)ReleaseCapture();
    }
}

static void bm_cancel_held(bool release) {
    uint32_t held = bm_held;
    if (held == 0u) return;
    bm_held = 0u;
    int32_t km = bm_key_mods(0);
    if ((held & BS_BTN_RIGHT) != 0u) {
        bm_push(BS_MOUSE_UP, (int32_t)BS_BTN_RIGHT | km, bm_last_x, bm_last_y);
    }
    if ((held & BS_BTN_MIDDLE) != 0u) {
        bm_push(BS_MOUSE_UP, (int32_t)BS_BTN_MIDDLE | km, bm_last_x, bm_last_y);
    }
    bm_release_capture(release);
}

static void bm_handle_cancel_msg(HWND hwnd, UINT message, LPARAM lp) {
    if (bm_held == 0u || hwnd != bm_hwnd) return;
    if (message == WM_CANCELMODE) {
        bm_cancel_held(true);
    } else if (message == WM_CAPTURECHANGED) {
        if ((HWND)lp != bm_hwnd) bm_cancel_held(false);
    } else if (message == WM_NCDESTROY) {
        bm_cancel_held(false);
    }
}

static void bm_handle_down(MSG *msg, uint32_t bit) {
    HWND hwnd = msg->hwnd;
    if (!hwnd) return;
    RECT rc;
    int px = bm_lparam_x(msg->lParam);
    int py = bm_lparam_y(msg->lParam);
    if (!GetClientRect(hwnd, &rc) || px < rc.left || px >= rc.right || py < rc.top || py >= rc.bottom) {
        return;
    }
    if (bm_held != 0u && bm_hwnd != hwnd) bm_cancel_held(true);
    int32_t fx = 0, fy = 0;
    bm_to_fp16(hwnd, msg->lParam, &fx, &fy);
    if (bm_held == 0u && GetCapture() == NULL) {
        (void)SetCapture(hwnd);
        bm_captured = (GetCapture() == hwnd);
    }
    bm_held |= bit;
    bm_hwnd = hwnd;
    bm_last_x = fx;
    bm_last_y = fy;
    bm_push(BS_MOUSE_DOWN, (int32_t)bit | bm_key_mods(msg->wParam), fx, fy);
    bm_swallow(msg);
}

static void bm_handle_up(MSG *msg, uint32_t bit) {
    if ((bm_held & bit) == 0u || msg->hwnd != bm_hwnd) return;
    int32_t fx = 0, fy = 0;
    bm_to_fp16(msg->hwnd, msg->lParam, &fx, &fy);
    bm_held &= ~bit;
    bm_last_x = fx;
    bm_last_y = fy;
    bm_push(BS_MOUSE_UP, (int32_t)bit | bm_key_mods(msg->wParam), fx, fy);
    if (bm_held == 0u) bm_release_capture((msg->wParam & MK_LBUTTON) == 0u);
    bm_swallow(msg);
}

static void bm_handle_move(MSG *msg) {
    if (bm_held == 0u || msg->hwnd != bm_hwnd) return;
    int32_t fx = 0, fy = 0;
    bm_to_fp16(msg->hwnd, msg->lParam, &fx, &fy);
    uint32_t still = 0u;
    if ((bm_held & BS_BTN_RIGHT) != 0u && (msg->wParam & MK_RBUTTON) != 0u) still |= BS_BTN_RIGHT;
    if ((bm_held & BS_BTN_MIDDLE) != 0u && (msg->wParam & MK_MBUTTON) != 0u) still |= BS_BTN_MIDDLE;
    uint32_t lost = bm_held & ~still;
    int32_t km = bm_key_mods(msg->wParam);
    bm_held = still;
    bm_last_x = fx;
    bm_last_y = fy;
    if ((lost & BS_BTN_RIGHT) != 0u) bm_push(BS_MOUSE_UP, (int32_t)BS_BTN_RIGHT | km, fx, fy);
    if ((lost & BS_BTN_MIDDLE) != 0u) bm_push(BS_MOUSE_UP, (int32_t)BS_BTN_MIDDLE | km, fx, fy);
    if (still == 0u) {
        bm_release_capture((msg->wParam & MK_LBUTTON) == 0u);
        return;
    }
    bm_push(BS_MOUSE_MOVE, (int32_t)still | km, fx, fy);
    if ((msg->wParam & MK_LBUTTON) == 0u) bm_swallow(msg);
}

static LRESULT CALLBACK bm_get_msg_proc(int code, WPARAM wparam, LPARAM lparam) {
    if (code == HC_ACTION && (wparam & PM_REMOVE) != 0u && lparam != 0) {
        MSG *msg = (MSG *)lparam;
        switch (msg->message) {
            case WM_RBUTTONDOWN:
            case WM_RBUTTONDBLCLK:
                bm_handle_down(msg, BS_BTN_RIGHT);
                break;
            case WM_MBUTTONDOWN:
            case WM_MBUTTONDBLCLK:
                bm_handle_down(msg, BS_BTN_MIDDLE);
                break;
            case WM_RBUTTONUP:
                bm_handle_up(msg, BS_BTN_RIGHT);
                break;
            case WM_MBUTTONUP:
                bm_handle_up(msg, BS_BTN_MIDDLE);
                break;
            case WM_MOUSEMOVE:
                bm_handle_move(msg);
                break;
            case WM_CANCELMODE:
            case WM_CAPTURECHANGED:
            case WM_NCDESTROY:
                bm_handle_cancel_msg(msg->hwnd, msg->message, msg->lParam);
                break;
            default:
                break;
        }
    }
    return CallNextHookEx(bm_get_hook, code, wparam, lparam);
}

// WM_CANCELMODE, WM_CAPTURECHANGED, and WM_NCDESTROY are normally sent rather than posted.
static LRESULT CALLBACK bm_call_wnd_proc(int code, WPARAM wparam, LPARAM lparam) {
    if (code == HC_ACTION && lparam != 0) {
        const CWPSTRUCT *cwp = (const CWPSTRUCT *)lparam;
        if (cwp->message == WM_CANCELMODE || cwp->message == WM_CAPTURECHANGED ||
            cwp->message == WM_NCDESTROY) {
            bm_handle_cancel_msg(cwp->hwnd, cwp->message, cwp->lParam);
        }
    }
    return CallNextHookEx(bm_call_hook, code, wparam, lparam);
}

static void bm_shutdown(void) {
    if (bm_get_hook) {
        (void)UnhookWindowsHookEx(bm_get_hook);
        bm_get_hook = NULL;
    }
    if (bm_call_hook) {
        (void)UnhookWindowsHookEx(bm_call_hook);
        bm_call_hook = NULL;
    }
    bm_held = 0u;
    bm_release_capture(true);
    bm_count = 0u;
    bm_last_x = 0;
    bm_last_y = 0;
    bm_thread_id = 0u;
}

static uint32_t bm_has_motion(void) {
    if (!bm_get_hook || GetCurrentThreadId() != bm_thread_id) return 0u;
    for (unsigned i = 0; i < bm_count; i++) {
        if (bm_queue[i].kind == BS_MOUSE_MOVE) return 1u;
    }
    MSG msg;
    if (PeekMessageW(&msg, NULL, WM_MOUSEWHEEL, WM_MOUSEWHEEL, PM_NOREMOVE | PM_NOYIELD)) return 1u;
    if (PeekMessageW(&msg, NULL, WM_MOUSEHWHEEL, WM_MOUSEHWHEEL, PM_NOREMOVE | PM_NOYIELD)) return 1u;
    if (PeekMessageW(&msg, NULL, WM_MOUSEMOVE, WM_MOUSEMOVE, PM_NOREMOVE | PM_NOYIELD)) {
        if ((msg.wParam & (MK_LBUTTON | MK_RBUTTON | MK_MBUTTON)) != 0u) return 1u;
    }
    return 0u;
}

uint32_t bloodshot_viewer_mouse(uint32_t op, int32_t *out, size_t count) {
    if (op == BS_VIEWER_MOUSE_HAS_MOTION) {
        return bm_has_motion();
    }
    if (op == BS_VIEWER_MOUSE_STOP) {
        bm_shutdown();
    } else if (op == BS_VIEWER_MOUSE_START && !bm_get_hook) {
        DWORD tid = GetCurrentThreadId();
        bm_get_hook = SetWindowsHookExW(WH_GETMESSAGE, bm_get_msg_proc, NULL, tid);
        if (bm_get_hook) {
            bm_call_hook = SetWindowsHookExW(WH_CALLWNDPROC, bm_call_wnd_proc, NULL, tid);
            if (!bm_call_hook) {
                (void)UnhookWindowsHookEx(bm_get_hook);
                bm_get_hook = NULL;
            } else {
                bm_thread_id = tid;
                if (!bm_atexit_registered) {
                    if (atexit(bm_shutdown) == 0) bm_atexit_registered = true;
                }
            }
        }
    } else if (op == BS_VIEWER_MOUSE_POP && out && bm_count > 0u && count >= 4u) {
        memcpy(out, bm_queue, sizeof(BsMouse));
        memmove(bm_queue, bm_queue + 1, --bm_count * sizeof(BsMouse));
        return 1u;
    }
    return 0u;
}
