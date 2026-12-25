// Private procedural plates. An immutable name describes the clock; an
// editor may change the pose between two requests for the same picture.
// Exactly one request (two native u32s) and one packed BGRA8 reply in flight.
// Every POSIX wait is poll-bounded, SIGPIPE is suppressed (SO_NOSIGPIPE /
// MSG_NOSIGNAL), and a failed or late I/O call shuts down the socket so a
// subsequent request never consumes stale bytes.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include "posix_ipc.h"
#ifndef BS_TAKE_TIMEOUT_MS
#define BS_TAKE_TIMEOUT_MS (100 * 1000)
#endif
#endif

#define BS_TAKE_PREFIX "motion-take:"

static inline bool bs_take_info(const char *s, uint32_t *slot, uint64_t *meta) {
    if (!s || !slot || !meta || strncmp(s, BS_TAKE_PREFIX, sizeof(BS_TAKE_PREFIX)-1)) return false;
    s += sizeof(BS_TAKE_PREFIX)-1;
    unsigned v[5] = {0};
    for (unsigned i=0; i<5; ++i) {
        const char *start=s;
        while (*s>='0' && *s<='9') {
            if (s-start>=8) return false;
            v[i]=v[i]*10u+(unsigned)(*s++-'0');
        }
        if (s==start || *s++!=(i==4 ? '\0' : ':')) return false;
    }
    unsigned w=v[1], h=v[2], rate=v[3], count=v[4];
    if (v[0]>=32 || w<16 || w>7680 || h<16 || h>7680 || (w|h)%2 ||
        !rate || rate>240 || !count || count>(1u<<20)) return false;
    *slot=v[0];
    meta[0]=meta[10]=w;
    meta[1]=meta[11]=h;
    meta[2]=rate;
    meta[3]=1;
    meta[4]=count*UINT64_C(1000000000)/rate;
    meta[5]=count;
    meta[6]=meta[8]=0x42475241; // BGRA
    meta[7]=meta[9]=meta[12]=0;
    return true;
}

#ifdef _WIN32
typedef HANDLE BsTakeInput;
static inline HANDLE bs_take_handle(const char *name) {
    const char *text=getenv(name);
    if (!text || !*text) return NULL;
    char *tail;
    uintptr_t value=(uintptr_t)strtoull(text,&tail,10);
    if (*tail || !value || value==UINTPTR_MAX) return NULL;
    HANDLE pipe=(HANDLE)value;
    return GetFileType(pipe)==FILE_TYPE_PIPE ? pipe : NULL;
}

static inline bool bs_take_send(BsTakeInput *input, const uint32_t *request) {
    HANDLE output=bs_take_handle("BLOODSHOT_TAKE_REQUEST");
    *input=bs_take_handle("BLOODSHOT_TAKE_PIXELS");
    DWORD sent;
    return *input && output && WriteFile(output,request,8,&sent,NULL) && sent==8;
}

static inline bool bs_take_read(BsTakeInput input, uint8_t *dst, size_t size) {
    while (size) {
        DWORD n;
        if (!ReadFile(input,dst,(DWORD)size,&n,NULL) || !n) return false;
        dst+=n;
        size-=(size_t)n;
    }
    return true;
}
#else
typedef int BsTakeInput;

static inline uint64_t bs_take_deadline(void) {
    return bs_posix_ipc_deadline((uint64_t)(BS_TAKE_TIMEOUT_MS));
}

static inline bool bs_take_fail(int fd) {
    return bs_posix_ipc_shutdown(fd);
}

static inline bool bs_take_fd(int *fd) {
    return bs_posix_ipc_open_fd("BLOODSHOT_TAKE_FD",fd,NULL)==BS_IPC_FD_OK;
}

static inline bool bs_take_send_until(BsTakeInput *input, const uint32_t *request, uint64_t deadline) {
    if (!input) return false;
    *input=-1;
    if (!request || !bs_take_fd(input)) return false;
    if (!bs_posix_ipc_no_sigpipe(*input)) return bs_take_fail(*input);
    const uint8_t *bytes=(const uint8_t *)request;
    size_t sent=0;
    while (sent<8) {
        if (bs_posix_ipc_wait(*input,POLLOUT,deadline)<=0) return bs_take_fail(*input);
        ssize_t n=send(*input,bytes+sent,8-sent,BS_POSIX_IPC_SEND_FLAGS);
        if (n>0) {
            sent+=(size_t)n;
            continue;
        }
        if (n<0 && (errno==EINTR || errno==EAGAIN || errno==EWOULDBLOCK)) continue;
        return bs_take_fail(*input);
    }
    return true;
}

static inline bool bs_take_read_until(BsTakeInput input, uint8_t *dst, size_t size, uint64_t deadline) {
    if (!size) return true;
    if (input<3 || !dst) return bs_take_fail(input);
    while (size) {
        if (bs_posix_ipc_wait(input,POLLIN,deadline)<=0) return bs_take_fail(input);
        ssize_t n=recv(input,dst,size,0);
        if (n>0) {
            dst+=(size_t)n;
            size-=(size_t)n;
            continue;
        }
        if (n<0 && (errno==EINTR || errno==EAGAIN || errno==EWOULDBLOCK)) continue;
        return bs_take_fail(input);
    }
    return true;
}

static inline bool bs_take_send(BsTakeInput *input, const uint32_t *request) {
    return bs_take_send_until(input,request,bs_take_deadline());
}

static inline bool bs_take_read(BsTakeInput input, uint8_t *dst, size_t size) {
    return bs_take_read_until(input,dst,size,bs_take_deadline());
}
#endif

// A padded CVPixelBuffer may require separate row reads. The wire itself
// has no padding, regardless of the host's texture pitch.
static inline bool bs_take_picture(uint32_t slot, uint32_t index, uint8_t *dst,
                                   size_t stride, size_t row, uint32_t height) {
    if (!dst || !row || !height || stride<row || stride>SIZE_MAX/height) return false;
    uint32_t request[]={slot,index};
#ifdef _WIN32
    static SRWLOCK lock=SRWLOCK_INIT;
    AcquireSRWLockExclusive(&lock);
    BsTakeInput input;
    bool ok=bs_take_send(&input,request);
    if (ok && stride==row) ok=bs_take_read(input,dst,row*height);
    else for (uint32_t y=0; ok && y<height; ++y)
        ok=bs_take_read(input,dst+y*stride,row);
    ReleaseSRWLockExclusive(&lock);
#else
    static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    BsTakeInput input=-1;
    uint64_t deadline=bs_take_deadline();
    bool ok=bs_take_send_until(&input,request,deadline);
    if (ok && stride==row) ok=bs_take_read_until(input,dst,row*height,deadline);
    else for (uint32_t y=0; ok && y<height; ++y)
        ok=bs_take_read_until(input,dst+y*stride,row,deadline);
    pthread_mutex_unlock(&lock);
#endif
    return ok;
}
