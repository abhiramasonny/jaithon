/* builtins_raster_stroke.c — thick strokes and outlines for jaicv's drawing. */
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

/* `fill_strokes` reproduces Jaithon's floating point operation by operation,
 * and Jaithon never fuses a multiply into an add. */
#pragma STDC FP_CONTRACT OFF

static bool rasterOverflow(void) {
    return jaiThrow(vm.cOverflowError, "fill_strokes(): integer overflow");
}

/* OpenCV's cvRound as `thick_contours` spells it out: the floor, then up when
 * the remainder is over a half, and to even when it is exactly one. */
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

/* `fill_strokes(target, colour, cn, origin, stride, cols, rows, contours,
 *  offset_x, offset_y, thickness, closed)` -- every contour outlined with a
 *  stroke `thickness` pixels wide, closed back to its first point or not.
 *
 * Open, a run is `polylines`' open one: no closing segment, and the first
 * segment capped at its start as well as its end.
 *
 * jaicv's `thick_contours`, moved here whole: for each segment the
 * quadrilateral a pen of that width sweeps, then the round cap at each one's
 * far end, all with OpenCV's arithmetic -- the same `cvRound` of the same
 * products, the same corners, the same order of fills. What made it worth
 * moving is that its cost was all calls: a segment was a `fill_convex` and a
 * `fill_span` a cap row, each a fraction of a microsecond whatever it drew and
 * each mapping the picture again, and a frame contour is hundreds of segments.
 * Written in Jaithon, the passes that work out the corners were most of the
 * rest.
 *
 * `contours` is a list of lists of points, where a point is anything with
 * integer fields `x` and `y`. Returns false, having drawn nothing, if one is
 * not, so the caller can take its own path; every check is made before the
 * first pixel. It also declines a point beyond `STROKE_COORD_LIMIT` or a
 * segment longer than `STROKE_RUN_LIMIT` in x or y, which is where the two
 * Jaithon paths stop agreeing with it and with each other: `thick_contours`
 * squares a length in integers and throws when that overflows, `polylines`'
 * `draw_thick` squares it in floats, rounding past 2^53, and wraps a cap's
 * centre through fixed point past 2^47. Each caller's own path then decides. */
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

    /* Pass one, as `thick_contours`' first loop: every segment's two ends,
     * from the previous point to the current one, closing each contour, and
     * its squared length. */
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
    /* The extra cap an open run has at its first point, one a contour. */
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
        /* Closed, the first segment runs from the last point; open, from the
         * first, and the walk below starts at the second -- except a lone
         * point, which is its own segment either way. */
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

    /* Pass two: how far the quadrilateral stands off the segment, per unit of
     * its run. A segment of no length has no quadrilateral, only its cap. */
    const int64_t odd = thickness & 1;
    const int64_t halfWidth = thickness << (JAI_XY_SHIFT - 1);
    const double bias = (double)halfWidth + (double)odd * (double)JAI_XY_ONE * 0.5;
    const int64_t rounding = JAI_XY_ONE >> 1;
    for (size_t i = 0; i < segments; i++) {
        const double squared = reach[i];
        reach[i] = squared > 0 ? bias / sqrt(squared) : 0.0;
    }

    /* The cap disc, one span a row: `cap_rows` in contours.jai, the widest of
     * the up to four spans the midpoint circle names for each row. */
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

    /* The quadrilaterals, then the caps. */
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
        /* `<<` wraps in Jaithon; the sums are checked there and here. */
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
    /* Every segment's far end, then each open run's first point. */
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
            /* `Painter.span`: clipped to the picture's columns, nothing when
             * the clipped run is empty. */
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

/* `draw_outlines(target, colour, cn, origin, stride, cols, rows, contours,
 *  offset_x, offset_y, connectivity, closed)` -- every contour outlined one
 *  pixel wide, closed back to its first point or not, moved by the offset.
 *
 * `draw_contours` with a hairline, which is its default: `polylines`, a
 * `Painter.strokes` a contour building that contour's segments and handing
 * them to `draw_lines`. A contour is a call, a list and a surface read, and a
 * frame of contours is thousands of them: 8239 contours took 22.6 ms against
 * OpenCV's 1.6, nearly all of it the per-contour machinery around segments a
 * few pixels long. Here it is one call, and the segments are the ones
 * `strokes` made -- the previous point to the current one, starting from the
 * last -- walked by the same `clipAndOrient` and `lineWalk`. A single point
 * is the one-pixel segment `draw_thick` reduces it to.
 *
 * Returns false, having drawn nothing, when a point is not an object with
 * integer `x` and `y`, so the caller can take its own path. Moving a point
 * by the offset is checked as Jaithon checks it, and throws before anything
 * is drawn, as building the moved contours did. */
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

    /* Every point moved, contour by contour, before anything is drawn. */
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
            /* `draw_thick` takes a lone point through fixed point and back,
             * which is the point itself unless it is too far out to shift --
             * and those the caller draws. */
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
        /* Closed, from the last point round; open, from the first. */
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
