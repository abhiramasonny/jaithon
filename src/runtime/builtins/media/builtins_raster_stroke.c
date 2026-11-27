// fill_strokes and draw_outlines: thick strokes and one-pixel outlines for jaicv's drawing.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "runtime/builtins/text/builtins_str.h"
#include "runtime/builtins/media/points.h"
#include "runtime/builtins/media/builtins_raster.h"
#include "runtime/runtime.h"

#include "native/native.h"

// Keeps float operations unfused so results match Jaithon bit for bit.
#pragma STDC FP_CONTRACT OFF

static bool rasterOverflow(void) {
    return jaiThrow(vm.cOverflowError, "fill_strokes(): integer overflow");
}

int64_t roundHalfEven(double value) {
    double floor = (double)(int64_t)value;
    if (floor > value) floor -= 1.0;
    int64_t whole = (int64_t)floor;
    const double part = value - floor;
    if (part > 0.5) {
        whole += 1;
    } else if (part == 0.5) {
        if (whole % 2 != 0) whole += 1;
    }
    return whole;
}

#define STROKE_COORD_LIMIT ((int64_t)1 << 30)
#define STROKE_RUN_LIMIT ((int64_t)1 << 26)

static bool strokeOutOfReach(int64_t v, int64_t limit) { return v <= -limit || v >= limit; }

bool primFillStrokes(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *contours;
    int64_t offsetX, offsetY, thickness;
    if (!jaiArgList(args[7], 8, "fill_strokes", &contours)) return false;
    if (!jaiStrWantInt(args[8], "fill_strokes", "the x offset", &offsetX)) return false;
    if (!jaiStrWantInt(args[9], "fill_strokes", "the y offset", &offsetY)) return false;
    if (!jaiStrWantInt(args[10], "fill_strokes", "the thickness", &thickness)) return false;
    if (!IS_BOOL(args[11])) return jaiThrow(vm.cTypeError, "fill_strokes(): closed must be a bool");
    const bool closed = AS_BOOL(args[11]);
    if (thickness < 2 || thickness > 32767) {
        return jaiThrow(vm.cValueError, "fill_strokes(): a thickness of %lld is out of range",
                        (long long)thickness);
    }

    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    size_t total = 0;
    for (int c = 0; c < contours->count; c++) {
        const Value item = jaiListGet(contours, c);
        if (!IS_LIST(item)) {
            *out = BOOL_VAL(false);
            return true;
        }
        total += (size_t)AS_LIST(item)->count;
    }
    int64_t *ends = (int64_t *)malloc((total > 0 ? total : 1) * 4 * sizeof(int64_t));
    double *reach = (double *)malloc((total > 0 ? total : 1) * sizeof(double));
    int64_t *starts = (int64_t *)malloc((size_t)(contours->count > 0 ? contours->count : 1) * 2 *
                                        sizeof(int64_t));
    if (ends == NULL || reach == NULL || starts == NULL) {
        free(ends);
        free(reach);
        free(starts);
        return jaiThrow(vm.cRuntimeError, "fill_strokes(): out of memory");
    }
    size_t segments = 0;
    size_t opened = 0;
    bool readable = true;
    bool overflow = false;
    for (int c = 0; c < contours->count && readable && !overflow; c++) {
        ObjList *contour = AS_LIST(jaiListGet(contours, c));
        const int count = contour->count;
        if (count == 0) continue;
        int64_t px, py;
        const int from = (closed || count == 1) ? count - 1 : 0;
        if (!jaiReadPoint(&reader, jaiListGet(contour, from), &px, &py)) {
            readable = false;
            break;
        }
        if (!closed) {
            if (__builtin_add_overflow(px, offsetX, &starts[opened * 2]) ||
                __builtin_add_overflow(py, offsetY, &starts[opened * 2 + 1]) ||
                strokeOutOfReach(starts[opened * 2], STROKE_COORD_LIMIT) ||
                strokeOutOfReach(starts[opened * 2 + 1], STROKE_COORD_LIMIT)) {
                overflow = true;
                break;
            }
            opened++;
        }
        for (int i = (closed || count == 1) ? 0 : 1; i < count; i++) {
            int64_t cx, cy;
            if (!jaiReadPoint(&reader, jaiListGet(contour, i), &cx, &cy)) {
                readable = false;
                break;
            }
            int64_t runX, runY, xx, yy, squared;
            int64_t *at = ends + segments * 4;
            if (__builtin_sub_overflow(px, cx, &runX) || __builtin_sub_overflow(cy, py, &runY) ||
                __builtin_mul_overflow(runX, runX, &xx) || __builtin_mul_overflow(runY, runY, &yy) ||
                __builtin_add_overflow(xx, yy, &squared) ||
                __builtin_add_overflow(px, offsetX, &at[0]) ||
                __builtin_add_overflow(py, offsetY, &at[1]) ||
                __builtin_add_overflow(cx, offsetX, &at[2]) ||
                __builtin_add_overflow(cy, offsetY, &at[3]) ||
                strokeOutOfReach(runX, STROKE_RUN_LIMIT) || strokeOutOfReach(runY, STROKE_RUN_LIMIT) ||
                strokeOutOfReach(at[0], STROKE_COORD_LIMIT) ||
                strokeOutOfReach(at[1], STROKE_COORD_LIMIT) ||
                strokeOutOfReach(at[2], STROKE_COORD_LIMIT) ||
                strokeOutOfReach(at[3], STROKE_COORD_LIMIT)) {
                overflow = true;
                break;
            }
            reach[segments] = (double)squared;
            segments++;
            px = cx;
            py = cy;
        }
    }
    if (!readable || overflow) {
        free(ends);
        free(reach);
        free(starts);
        *out = BOOL_VAL(false);
        return true;
    }

    const int64_t odd = thickness & 1;
    const int64_t halfWidth = (int64_t)((uint64_t)thickness << (JAI_XY_SHIFT - 1));
    const double bias = (double)halfWidth + (double)odd * (double)JAI_XY_ONE * 0.5;
    const int64_t rounding = JAI_XY_ONE >> 1;
    for (size_t i = 0; i < segments; i++) {
        const double squared = reach[i];
        reach[i] = squared > 0 ? bias / sqrt(squared) : 0.0;
    }

    const int64_t radius = (halfWidth + (JAI_XY_ONE >> 1)) >> JAI_XY_SHIFT;
    int64_t *widest = (int64_t *)malloc((size_t)(radius * 2 + 1) * sizeof(int64_t));
    if (widest == NULL) {
        free(ends);
        free(reach);
        free(starts);
        return jaiThrow(vm.cRuntimeError, "fill_strokes(): out of memory");
    }
    for (int64_t i = 0; i < radius * 2 + 1; i++) widest[i] = -1;
    {
        int64_t err = 0, dx = radius, dy = 0, plus = 1, minus = (radius << 1) - 1;
        while (dx >= dy) {
            if (dx > widest[radius - dy]) widest[radius - dy] = dx;
            if (dx > widest[radius + dy]) widest[radius + dy] = dx;
            if (dy > widest[radius - dx]) widest[radius - dx] = dy;
            if (dy > widest[radius + dx]) widest[radius + dx] = dy;
            dy += 1;
            err += plus;
            plus += 2;
            if (err > 0) {
                err -= minus;
                dx -= 1;
                minus -= 2;
            }
        }
    }

    JaiSurface surface;
    if (!readSurface(args, 0, "fill_strokes", &surface)) {
        free(ends);
        free(reach);
        free(widest);
        free(starts);
        return false;
    }

    bool ok = true;
    for (size_t i = 0; i < segments && ok; i++) {
        const int64_t *at = ends + i * 4;
        int64_t riseY, runX;
        if (__builtin_sub_overflow(at[3], at[1], &riseY) ||
            __builtin_sub_overflow(at[0], at[2], &runX)) {
            ok = false;
            break;
        }
        const int64_t across = roundHalfEven((double)riseY * reach[i]);
        const int64_t along = roundHalfEven((double)runX * reach[i]);
        const int64_t fromX = (int64_t)((uint64_t)at[0] << JAI_XY_SHIFT);
        const int64_t fromY = (int64_t)((uint64_t)at[1] << JAI_XY_SHIFT);
        const int64_t toX = (int64_t)((uint64_t)at[2] << JAI_XY_SHIFT);
        const int64_t toY = (int64_t)((uint64_t)at[3] << JAI_XY_SHIFT);
        int64_t xs[4], ys[4];
        if (__builtin_add_overflow(fromX, across, &xs[0]) ||
            __builtin_add_overflow(fromY, along, &ys[0]) ||
            __builtin_sub_overflow(fromX, across, &xs[1]) ||
            __builtin_sub_overflow(fromY, along, &ys[1]) ||
            __builtin_sub_overflow(toX, across, &xs[2]) ||
            __builtin_sub_overflow(toY, along, &ys[2]) ||
            __builtin_add_overflow(toX, across, &xs[3]) ||
            __builtin_add_overflow(toY, along, &ys[3])) {
            ok = false;
            break;
        }
        convexFill(&surface, xs, ys, 4, JAI_XY_SHIFT, rounding, rounding);
    }
    for (size_t i = 0; i < segments + opened && ok; i++) {
        const int64_t toX = i < segments ? ends[i * 4 + 2] : starts[(i - segments) * 2];
        const int64_t toY = i < segments ? ends[i * 4 + 3] : starts[(i - segments) * 2 + 1];
        for (int64_t row = 0; row < radius * 2 + 1; row++) {
            const int64_t extent = widest[row];
            if (extent < 0) continue;
            int64_t x1, x2, y;
            if (__builtin_sub_overflow(toX, extent, &x1) ||
                __builtin_add_overflow(toX, extent, &x2) ||
                __builtin_add_overflow(toY, row - radius, &y)) {
                ok = false;
                break;
            }
            const int64_t start = x1 > 0 ? x1 : 0;
            const int64_t end = x2 < surface.cols - 1 ? x2 : surface.cols - 1;
            if (start > end) continue;
            surfaceRun(&surface, start, y, end - start + 1);
        }
    }
    free(ends);
    free(reach);
    free(widest);
    free(starts);
    if (!ok) return rasterOverflow();
    *out = BOOL_VAL(true);
    return true;
}

bool primDrawOutlines(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *contours;
    int64_t offsetX, offsetY, connectivity;
    if (!jaiArgList(args[7], 8, "draw_outlines", &contours)) return false;
    if (!jaiStrWantInt(args[8], "draw_outlines", "the x offset", &offsetX)) return false;
    if (!jaiStrWantInt(args[9], "draw_outlines", "the y offset", &offsetY)) return false;
    if (!jaiStrWantInt(args[10], "draw_outlines", "the connectivity", &connectivity)) return false;
    if (!IS_BOOL(args[11])) return jaiThrow(vm.cTypeError, "draw_outlines(): closed must be a bool");
    const bool closed = AS_BOOL(args[11]);
    if (connectivity != 4 && connectivity != 8) {
        return jaiThrow(vm.cValueError, "draw_outlines(): connectivity must be 4 or 8, got %lld",
                        (long long)connectivity);
    }

    size_t total = 0;
    for (int c = 0; c < contours->count; c++) {
        const Value item = jaiListGet(contours, c);
        if (!IS_LIST(item)) {
            *out = BOOL_VAL(false);
            return true;
        }
        total += (size_t)AS_LIST(item)->count;
    }
    int64_t *ends = (int64_t *)malloc((total > 0 ? total : 1) * 4 * sizeof(int64_t));
    int64_t *moved = (int64_t *)malloc((total > 0 ? total : 1) * 2 * sizeof(int64_t));
    if (ends == NULL || moved == NULL) {
        free(ends);
        free(moved);
        return jaiThrow(vm.cRuntimeError, "draw_outlines(): out of memory");
    }

    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    size_t segments = 0;
    for (int c = 0; c < contours->count; c++) {
        ObjList *contour = AS_LIST(jaiListGet(contours, c));
        const int count = contour->count;
        for (int i = 0; i < count; i++) {
            int64_t x, y;
            if (!jaiReadPoint(&reader, jaiListGet(contour, i), &x, &y)) {
                free(ends);
                free(moved);
                *out = BOOL_VAL(false);
                return true;
            }
            if (__builtin_add_overflow(x, offsetX, &moved[i * 2]) ||
                __builtin_add_overflow(y, offsetY, &moved[i * 2 + 1])) {
                free(ends);
                free(moved);
                return jaiThrow(vm.cOverflowError, "draw_outlines(): integer overflow");
            }
        }
        if (count == 0) continue;
        if (count == 1) {
            const int64_t limit = (int64_t)1 << 46;
            if (moved[0] <= -limit || moved[0] >= limit || moved[1] <= -limit || moved[1] >= limit) {
                free(ends);
                free(moved);
                *out = BOOL_VAL(false);
                return true;
            }
            int64_t *at = ends + segments * 4;
            at[0] = moved[0];
            at[1] = moved[1];
            at[2] = moved[0];
            at[3] = moved[1];
            segments++;
            continue;
        }
        const int from = closed ? count - 1 : 0;
        int64_t px = moved[from * 2], py = moved[from * 2 + 1];
        for (int i = closed ? 0 : 1; i < count; i++) {
            int64_t *at = ends + segments * 4;
            at[0] = px;
            at[1] = py;
            at[2] = moved[i * 2];
            at[3] = moved[i * 2 + 1];
            px = at[2];
            py = at[3];
            segments++;
        }
    }
    free(moved);

    JaiSurface surface;
    if (!readSurface(args, 0, "draw_outlines", &surface)) {
        free(ends);
        return false;
    }
    for (size_t i = 0; i < segments; i++) {
        const int64_t *at = ends + i * 4;
        JaiLineWalk walk;
        if (clipAndOrient(surface.cols, surface.rows, at[0], at[1], at[2], at[3], (int)connectivity,
                          &walk)) {
            lineWalk(&walk, &surface);
        }
    }
    free(ends);
    *out = BOOL_VAL(true);
    return true;
}
