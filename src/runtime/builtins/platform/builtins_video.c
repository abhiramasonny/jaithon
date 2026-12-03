// __prim__.video_* primitives behind std.render.video: hardware or ffmpeg-piped video writing, probing and frame extraction.

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/builtins/platform/builtins_gpu.h"
#include "runtime/handles.h"

#include "vm/gc.h"

typedef struct {
    void *native;
    FILE *pipe;
    int width, height;
    int64_t count;
} VideoWriter;

static bool pipeWrite(FILE *pipe, const void *data, size_t count) {
    struct sigaction ignore = {0}, previous;
    ignore.sa_handler = SIG_IGN;
    bool restore = sigaction(SIGPIPE, &ignore, &previous) == 0;
    bool ok = fwrite(data, 4, count, pipe) == count;
    if (restore) sigaction(SIGPIPE, &previous, NULL);
    return ok;
}

static int pipeClose(FILE *pipe) {
    struct sigaction ignore = {0}, previous;
    ignore.sa_handler = SIG_IGN;
    bool restore = sigaction(SIGPIPE, &ignore, &previous) == 0;
    int status = pclose(pipe);
    if (restore) sigaction(SIGPIPE, &previous, NULL);
    return status;
}

static bool ffmpegAvailable(void) { return system("command -v ffmpeg >/dev/null 2>&1") == 0; }

static bool quoteInto(char *dst, size_t size, const char *s) {
    size_t at = 0;
    dst[at++] = '\'';
    for (; *s; s++) {
        size_t need = *s == '\'' ? 4 : 1;
        if (at + need + 2 >= size) return false;
        if (*s == '\'') {
            memcpy(dst + at, "'\\''", 4);
            at += 4;
        } else {
            dst[at++] = *s;
        }
    }
    dst[at++] = '\'';
    dst[at] = '\0';
    return true;
}

static FILE *openFfmpeg(const char *path, int w, int h, double fps, int codec, double quality, int64_t bitrate) {
    char quoted[2048];
    if (!quoteInto(quoted, sizeof quoted, path)) return NULL;
    char rate[64];
    double q = quality < 0.0 ? 0.0 : quality > 1.0 ? 1.0 : quality;
    if (bitrate > 0) snprintf(rate, sizeof rate, "-b:v %lld", (long long)bitrate);
    else snprintf(rate, sizeof rate, "-crf %d", (int)lround(35.0 - 17.0 * q));
    char cmd[4096];
    snprintf(cmd, sizeof cmd,
             "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s %dx%d -framerate %.6f -i - -an "
             "-vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -c:v %s %s %s -pix_fmt yuv420p %s",
             w, h, fps, codec == 1 ? "libx264" : "libx265", rate, codec == 1 ? "" : "-tag:v hvc1", quoted);
    return popen(cmd, "w");
}

static bool nVideoOpen(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *path;
    int64_t w, h, codec, bitrate;
    double fps, quality;
    if (!jaiArgString(args[0], 1, "video_open", &path) || !jaiArgInt(args[1], 2, "video_open", &w) ||
        !jaiArgInt(args[2], 3, "video_open", &h) || !jaiArgNumber(args[3], 4, "video_open", &fps) ||
        !jaiArgInt(args[4], 5, "video_open", &codec) || !jaiArgNumber(args[5], 6, "video_open", &quality) ||
        !jaiArgInt(args[6], 7, "video_open", &bitrate))
        return false;
    if (w < 1 || h < 1 || w > 16384 || h > 16384)
        return jaiThrow(vm.cValueError, "video_open(): size %lldx%lld is out of range", (long long)w, (long long)h);
    if (!(fps > 0.0) || fps > 1000.0) return jaiThrow(vm.cValueError, "video_open(): fps must be in (0, 1000]");
    VideoWriter *v = calloc(1, sizeof *v);
    if (v == NULL) return jaiThrow(vm.cRuntimeError, "video_open(): out of memory");
    v->width = (int)w;
    v->height = (int)h;
    bool forcePipe = getenv("JAITHON_VIDEO_FFMPEG") != NULL;
    v->native = forcePipe ? NULL : jaiVideoOpen(jaiStringCStr(path), (int)w, (int)h, fps, (int)codec, quality, bitrate);
    if (v->native == NULL) {
        char reason[512];
        snprintf(reason, sizeof reason, "%s", forcePipe ? "the ffmpeg fallback was requested" : jaiVideoError());
        bool haveFfmpeg = ffmpegAvailable();
        if (haveFfmpeg) v->pipe = openFfmpeg(jaiStringCStr(path), (int)w, (int)h, fps, (int)codec, quality, bitrate);
        if (v->pipe == NULL) {
            free(v);
            return jaiThrow(vm.cRuntimeError, "video_open(): %s%s", reason, haveFfmpeg ? "" : " (and ffmpeg is not on PATH)");
        }
    }
    *out = INT_VAL(jaiHandleAdd(HANDLE_VIDEO_WRITER, v));
    return true;
}

static bool nVideoWriteTarget(int argc, Value *args, Value *out) {
    (void)argc;
    void *v, *t;
    double seconds;
    if (!jaiHandleGet(args[0], 1, HANDLE_VIDEO_WRITER, "video_write_target", &v) ||
        !jaiHandleGet(args[1], 2, HANDLE_RENDER_TARGET, "video_write_target", &t) ||
        !jaiArgNumber(args[2], 3, "video_write_target", &seconds))
        return false;
    VideoWriter *w = v;
    if (w->native == NULL)
        return jaiThrow(vm.cRuntimeError, "video_write_target(): recording a render target needs the hardware encoder");
    if (!jaiVideoWriteTarget(w->native, t, seconds))
        return jaiThrow(vm.cRuntimeError, "video_write_target(): %s", jaiVideoError());
    w->count++;
    *out = INT_VAL(w->count);
    return true;
}

static bool nVideoWritePixels(int argc, Value *args, Value *out) {
    (void)argc;
    void *v;
    int64_t pw, ph;
    double seconds;
    if (!jaiHandleGet(args[0], 1, HANDLE_VIDEO_WRITER, "video_write_pixels", &v) ||
        !jaiArgInt(args[2], 3, "video_write_pixels", &pw) || !jaiArgInt(args[3], 4, "video_write_pixels", &ph) ||
        !jaiArgNumber(args[4], 5, "video_write_pixels", &seconds))
        return false;
    VideoWriter *w = v;
    if (pw != w->width || ph != w->height)
        return jaiThrow(vm.cValueError, "video_write_pixels(): the pixels are %lldx%lld but the video is %dx%d",
                        (long long)pw, (long long)ph, w->width, w->height);
    size_t need = (size_t)pw * (size_t)ph;
    const uint32_t *pixels = NULL;
    uint32_t *owned = NULL;
    if (IS_BYTES(args[1])) {
        ObjBytes *b = AS_BYTES(args[1]);
        if ((size_t)b->length < need * 4)
            return jaiThrow(vm.cValueError, "video_write_pixels(): %zu bytes do not fill %lldx%lld RGBA",
                            (size_t)b->length, (long long)pw, (long long)ph);
        pixels = (const uint32_t *)(const void *)b->data;
    } else if (IS_LIST(args[1])) {
        ObjList *list = AS_LIST(args[1]);
        if ((size_t)list->count < need)
            return jaiThrow(vm.cValueError, "video_write_pixels(): %d pixels do not fill %lldx%lld", list->count,
                            (long long)pw, (long long)ph);
        if (list->stg == LIST_STORE_I32) {
            pixels = (const uint32_t *)list->items;
        } else {
            owned = malloc(need * 4);
            if (owned == NULL) return jaiThrow(vm.cRuntimeError, "video_write_pixels(): out of memory");
            for (size_t i = 0; i < need; i++) {
                Value item = jaiListGet(list, (int)i);
                owned[i] = IS_INT(item) ? (uint32_t)(uint64_t)AS_INT(item) : 0u;
            }
            pixels = owned;
        }
    } else {
        return jaiThrow(vm.cTypeError, "video_write_pixels(): expected bytes or an RGBA8 array, got %s",
                        jaiTypeNameStatic(args[1]));
    }
    bool ok;
    if (w->native != NULL) ok = jaiVideoWritePixels(w->native, pixels, (int)pw, (int)ph, seconds);
    else ok = pipeWrite(w->pipe, pixels, need);
    free(owned);
    if (!ok)
        return jaiThrow(vm.cRuntimeError, "video_write_pixels(): %s",
                        w->native != NULL ? jaiVideoError() : "ffmpeg stopped accepting frames");
    w->count++;
    *out = INT_VAL(w->count);
    return true;
}

static bool nVideoClose(int argc, Value *args, Value *out) {
    (void)argc;
    void *v;
    if (!jaiHandleGet(args[0], 1, HANDLE_VIDEO_WRITER, "video_close", &v)) return false;
    VideoWriter *w = v;
    jaiHandleRelease(AS_INT(args[0]));
    int64_t frames = w->count;
    bool ok = true;
    char reason[512] = "";
    if (w->native != NULL) {
        if (jaiVideoClose(w->native) < 0) {
            ok = false;
            snprintf(reason, sizeof reason, "%s", jaiVideoError());
        }
        jaiVideoDrop(w->native);
    } else if (w->pipe != NULL && pipeClose(w->pipe) != 0) {
        ok = false;
        snprintf(reason, sizeof reason, "ffmpeg failed");
    }
    free(w);
    if (!ok) return jaiThrow(vm.cRuntimeError, "video_close(): %s", reason);
    *out = INT_VAL(frames);
    return true;
}

static bool nVideoInfo(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *path;
    if (!jaiArgString(args[0], 1, "video_info", &path)) return false;
    double info[4];
    if (!jaiVideoInfo(jaiStringCStr(path), info))
        return jaiThrow(vm.cRuntimeError, "video_info(): %s", jaiVideoError());
    ObjList *list = jaiListNew(4);
    jaiGCPushRoot(OBJ_VAL(list));
    for (int i = 0; i < 4; i++) jaiListPush(list, FLOAT_VAL(info[i]));
    jaiGCPopRoot();
    *out = OBJ_VAL(list);
    return true;
}

static bool nVideoFrame(int argc, Value *args, Value *out) {
    (void)argc;
    ObjString *path;
    double seconds;
    int64_t tw, th, dstW, x, y;
    ObjList *dst;
    if (!jaiArgString(args[0], 1, "video_frame", &path) || !jaiArgNumber(args[1], 2, "video_frame", &seconds) ||
        !jaiArgInt(args[2], 3, "video_frame", &tw) || !jaiArgInt(args[3], 4, "video_frame", &th) ||
        !jaiArgList(args[4], 5, "video_frame", &dst) || !jaiArgInt(args[5], 6, "video_frame", &dstW) ||
        !jaiArgInt(args[6], 7, "video_frame", &x) || !jaiArgInt(args[7], 8, "video_frame", &y))
        return false;
    if (dstW < 1 || dst->stg != LIST_STORE_I32 || dst->count < dstW)
        return jaiThrow(vm.cValueError, "video_frame(): the destination must be a U32 array at least %lld wide",
                        (long long)dstW);
    jaiListTouch(dst);
    int dstH = (int)(dst->count / dstW);
    if (!jaiVideoFrame(jaiStringCStr(path), seconds, (int)tw, (int)th, (uint32_t *)dst->items, (int)dstW, dstH, (int)x,
                       (int)y))
        return jaiThrow(vm.cRuntimeError, "video_frame(): %s", jaiVideoError());
    *out = NULL_VAL;
    return true;
}

void jaiRegisterVideoPrimitives(void) {
    jaiDefineNative("__prim__.video_open", nVideoOpen, 7, 7);
    jaiDefineNative("__prim__.video_write_target", nVideoWriteTarget, 3, 3);
    jaiDefineNative("__prim__.video_write_pixels", nVideoWritePixels, 5, 5);
    jaiDefineNative("__prim__.video_close", nVideoClose, 1, 1);
    jaiDefineNative("__prim__.video_info", nVideoInfo, 1, 1);
    jaiDefineNative("__prim__.video_frame", nVideoFrame, 8, 8);
}
