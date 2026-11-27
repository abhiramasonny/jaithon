/* builtins_raster_blend.c — anti-aliased lines and strokes for jaicv's drawing. */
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

#pragma STDC FP_CONTRACT OFF

/* --- anti-aliased drawing -------------------------------------------- */

/* Where anti-aliased drawing goes, and how far it has got.
 *
 * `Painter` draws on the device until the first blend that has to read a
 * pixel back, and only then brings the picture over to the host -- `on_host`
 * -- and draws there from then on. Which side a write lands on is visible
 * through a view of a larger picture, whose host copy is its own until it is
 * flushed, so the primitives keep to exactly that: on the device, every write
 * up to the first partial blend is made and the walk stops there, returning
 * how many steps it took; the caller moves the painter over and calls again
 * with that count, and the walk replays that far without writing and carries
 * on on the host. A step is one `blend`, or one quadrilateral fill. */
typedef struct {
    JaiSurface surface;
    bool       onHost;
    bool       integral;
    double     low, high;
    double     colourF[4];
    int64_t    step;      /* steps taken so far, written or replayed */
    int64_t    skip;      /* steps the previous call already wrote */
    int64_t    stopAt;    /* the step a device walk stopped at, or -1 */
    bool       bad;       /* a mixed value that cannot be rounded to an int */
} BlendTarget;

JAI_INLINE bool blendStopped(const BlendTarget *t) { return t->stopAt >= 0 || t->bad; }

/* `cv_round` in drawing.jai: the floor, then up past a half, and to even on
 * exactly one. */
static double blendRound(double value, bool *bad) {
    const double down = floor(value);
    if (!(down > -9.0e18 && down < 9.0e18)) {
        *bad = true;
        return 0.0;
    }
    const double fraction = value - down;
    int64_t lower = (int64_t)down;
    if (fraction > 0.5) lower += 1;
    else if (!(fraction < 0.5) && lower % 2 != 0) lower += 1;
    return (double)lower;
}

/* `Painter.blend`: `alpha` of the colour over the pixel at (x, y) -- a plain
 * write when it is all colour, nothing when it is none or off the picture. */
static void blendPixel(BlendTarget *t, int64_t x, int64_t y, double alpha) {
    if (blendStopped(t)) return;
    const int64_t step = t->step++;
    if (step < t->skip) return;
    const JaiSurface *s = &t->surface;
    if (x < 0 || y < 0 || x >= s->cols || y >= s->rows) return;
    if (alpha <= 0.0) return;
    if (alpha >= 1.0) {
        surfaceRun(s, x, y, 1);   /* `plot`, on whichever side the painter is */
        return;
    }
    if (!t->onHost) {
        t->stopAt = step;
        return;
    }
    const int64_t base = s->origin + y * s->stride + x * (int64_t)s->cn;
    if (base < 0 || base + s->cn > s->capacity) return;
    for (int c = 0; c < s->cn; c++) {
        const Value held = s->boxed[base + c];
        const double v = IS_FLOAT(held) ? AS_FLOAT(held) : (double)AS_INT(held);
        double mixed = v * (1.0 - alpha) + t->colourF[c] * alpha;
        if (t->integral) {
            mixed = blendRound(mixed, &t->bad);
            /* Jaithon's `int` refuses a NaN or an infinity where `cv_round`
             * takes it, before the channel is written; so does this. */
            if (t->bad) return;
            if (mixed < t->low) mixed = t->low;
            if (mixed > t->high) mixed = t->high;
        }
        s->boxed[base + c] = FLOAT_VAL(mixed);
    }
}

/* `draw_line_aa`: a step a pixel along the longer axis, each landing spread
 * over the four pixels around it by how near it falls to each. */
static void blendLine(BlendTarget *t, int64_t x1, int64_t y1, int64_t x2, int64_t y2) {
    const double dx = (double)(x2 - x1);
    const double dy = (double)(y2 - y1);
    const int64_t across = (int64_t)fabs(dx);
    const int64_t down = (int64_t)fabs(dy);
    const int64_t steps = across > down ? across : down;
    if (steps == 0) {
        blendPixel(t, x1, y1, 1.0);
        return;
    }
    const double stepX = dx / (double)steps;
    const double stepY = dy / (double)steps;
    double x = (double)x1;
    double y = (double)y1;
    for (int64_t i = 0; i < steps + 1 && !blendStopped(t); i++) {
        const int64_t ix = (int64_t)floor(x);
        const int64_t iy = (int64_t)floor(y);
        const double fx = x - (double)ix;
        const double fy = y - (double)iy;
        blendPixel(t, ix, iy, (1.0 - fx) * (1.0 - fy));
        blendPixel(t, ix + 1, iy, fx * (1.0 - fy));
        blendPixel(t, ix, iy + 1, (1.0 - fx) * fy);
        blendPixel(t, ix + 1, iy + 1, fx * fy);
        x += stepX;
        y += stepY;
    }
}

/* `draw_circle_aa` filled: every pixel within reach blended by how much of
 * it the disc covers. */
static void blendDisc(BlendTarget *t, int64_t cx, int64_t cy, int64_t radius) {
    if (radius < 0) return;
    const double r = (double)radius;
    const int64_t reach = radius + 2;
    for (int64_t oy = -reach; oy < reach + 1 && !blendStopped(t); oy++) {
        for (int64_t ox = -reach; ox < reach + 1 && !blendStopped(t); ox++) {
            const double distance = sqrt((double)(ox * ox + oy * oy));
            double coverage = r + 0.5 - distance;
            if (coverage < 0.0) coverage = 0.0;
            if (coverage > 1.0) coverage = 1.0;
            if (coverage > 0.0) blendPixel(t, cx + ox, cy + oy, coverage);
        }
    }
}

/* The arguments both anti-aliased primitives share: the surface, the runs,
 * whether they close, the depth's rounding and range, how many steps are
 * already written, and whether the surface is the host mirror. Returns -2,
 * the caller to draw the long way, when a point is not an object with integer
 * `x` and `y` or lies too far out to shift into fixed point exactly. */
static bool blendSetup(Value *args, const char *fnName, BlendTarget *t, ObjList **contours,
                       bool *closed, int64_t *result) {
    *result = -1;
    memset(t, 0, sizeof *t);
    t->stopAt = -1;
    if (!readSurface(args, 0, fnName, &t->surface)) return false;
    if (!jaiArgList(args[7], 8, fnName, contours)) return false;
    if (!IS_BOOL(args[8]) || !IS_BOOL(args[9]) || !IS_BOOL(args[13])) {
        return jaiThrow(vm.cTypeError, "%s(): closed, integral and on_host must be bools", fnName);
    }
    *closed = AS_BOOL(args[8]);
    t->integral = AS_BOOL(args[9]);
    t->onHost = AS_BOOL(args[13]);
    for (int i = 0; i < 2; i++) {
        if (!IS_FLOAT(args[10 + i]) && !IS_INT(args[10 + i])) {
            return jaiThrow(vm.cTypeError, "%s(): the depth's range must be numbers", fnName);
        }
    }
    t->low = IS_FLOAT(args[10]) ? AS_FLOAT(args[10]) : (double)AS_INT(args[10]);
    t->high = IS_FLOAT(args[11]) ? AS_FLOAT(args[11]) : (double)AS_INT(args[11]);
    if (!jaiStrWantInt(args[12], fnName, "the steps already taken", &t->skip)) return false;
    if (t->onHost && t->surface.boxed == NULL) {
        return jaiThrow(vm.cValueError, "%s(): on the host the target must be a list", fnName);
    }
    for (int c = 0; c < t->surface.cn; c++) {
        const Value v = t->surface.colour[c];
        t->colourF[c] = IS_FLOAT(v) ? AS_FLOAT(v) : (double)AS_INT(v);
    }
    const int64_t limit = (int64_t)1 << 40;
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    for (int c = 0; c < (*contours)->count; c++) {
        const Value item = jaiListGet(*contours, c);
        if (!IS_LIST(item)) {
            *result = -2;
            return true;
        }
        ObjList *contour = AS_LIST(item);
        for (int i = 0; i < contour->count; i++) {
            int64_t x, y;
            if (!jaiReadPoint(&reader, jaiListGet(contour, i), &x, &y) ||
                x <= -limit || x >= limit || y <= -limit || y >= limit) {
                *result = -2;
                return true;
            }
        }
    }
    return true;
}

/* `blend_outlines(target, colour, cn, origin, stride, cols, rows, contours,
 *  closed, integral, low, high, taken, on_host)` -- every run as an
 *  anti-aliased hairline: what `polylines` draws with LINE_AA one pixel wide,
 *  a `draw_line_aa` a segment and four `Painter.blend`s a step. As Jaithon
 *  calls that was 12.2 ms for 800 small contours against OpenCV's 0.24.
 *
 * Returns -1 when every run is drawn, -2 having drawn nothing when a point is
 * not one this takes, or the step a walk on the device stopped at -- see
 * `BlendTarget`. */
bool primBlendOutlines(int argc, Value *args, Value *out) {
    (void)argc;
    BlendTarget t;
    ObjList *contours;
    bool closed;
    int64_t result;
    if (!blendSetup(args, "blend_outlines", &t, &contours, &closed, &result)) return false;
    if (result == -2) {
        *out = INT_VAL(-2);
        return true;
    }
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    for (int c = 0; c < contours->count && !blendStopped(&t); c++) {
        ObjList *contour = AS_LIST(jaiListGet(contours, c));
        const int count = contour->count;
        if (count == 0) continue;
        int64_t px, py;
        if (count == 1) {
            jaiReadPoint(&reader, jaiListGet(contour, 0), &px, &py);
            blendLine(&t, px, py, px, py);
            continue;
        }
        jaiReadPoint(&reader, jaiListGet(contour, closed ? count - 1 : 0), &px, &py);
        for (int i = closed ? 0 : 1; i < count && !blendStopped(&t); i++) {
            int64_t cx, cy;
            jaiReadPoint(&reader, jaiListGet(contour, i), &cx, &cy);
            blendLine(&t, px, py, cx, cy);
            px = cx;
            py = cy;
        }
    }
    if (t.bad) return jaiThrow(vm.cValueError, "cannot convert float NaN to int");
    *out = INT_VAL(t.stopAt);
    return true;
}

/* `blend_strokes(target, colour, cn, origin, stride, cols, rows, contours,
 *  closed, integral, low, high, taken, on_host, thickness)` -- every run as
 *  an anti-aliased stroke `thickness` wide: what `polylines` draws with
 *  LINE_AA wider than a pixel, `draw_thick` a segment -- the quadrilateral
 *  with the anti-aliased roundings, then a blended disc at whichever ends the
 *  segment caps, segment by segment. A lone point is its two caps at the one
 *  place. At 800 small contours this was 40 ms against OpenCV's 2.1.
 *
 * Returns as `blend_outlines` does. */
bool primBlendStrokes(int argc, Value *args, Value *out) {
    (void)argc;
    BlendTarget t;
    ObjList *contours;
    bool closed;
    int64_t result, thickness;
    if (!blendSetup(args, "blend_strokes", &t, &contours, &closed, &result)) return false;
    if (!jaiStrWantInt(args[14], "blend_strokes", "the thickness", &thickness)) return false;
    if (thickness < 2 || thickness > 32767) {
        return jaiThrow(vm.cValueError, "blend_strokes(): a thickness of %lld is out of range",
                        (long long)thickness);
    }
    if (result == -2) {
        *out = INT_VAL(-2);
        return true;
    }
    const int64_t odd = thickness & 1;
    const int64_t halfWidth = thickness << (JAI_XY_SHIFT - 1);
    const double bias = (double)halfWidth + (double)odd * (double)JAI_XY_ONE * 0.5;
    const int64_t radius = (halfWidth + (JAI_XY_ONE >> 1)) >> JAI_XY_SHIFT;
    enum { CAP_START = 1, CAP_END = 2 };
    JaiPointReader reader;
    jaiPointReaderInit(&reader);

    for (int c = 0; c < contours->count && !blendStopped(&t); c++) {
        ObjList *contour = AS_LIST(jaiListGet(contours, c));
        const int count = contour->count;
        if (count == 0) continue;
        int64_t px, py;
        if (count == 1) {
            jaiReadPoint(&reader, jaiListGet(contour, 0), &px, &py);
            blendDisc(&t, px, py, radius);
            blendDisc(&t, px, py, radius);
            continue;
        }
        int caps = closed ? CAP_END : (CAP_START | CAP_END);
        jaiReadPoint(&reader, jaiListGet(contour, closed ? count - 1 : 0), &px, &py);
        for (int i = closed ? 0 : 1; i < count && !blendStopped(&t); i++) {
            int64_t cx, cy;
            jaiReadPoint(&reader, jaiListGet(contour, i), &cx, &cy);
            /* `draw_thick` in fixed point. */
            const int64_t x0 = px << JAI_XY_SHIFT, y0 = py << JAI_XY_SHIFT;
            const int64_t x1 = cx << JAI_XY_SHIFT, y1 = cy << JAI_XY_SHIFT;
            const double dx = (double)(x0 - x1) / (double)JAI_XY_ONE;
            const double dy = (double)(y1 - y0) / (double)JAI_XY_ONE;
            const double squared = dx * dx + dy * dy;
            if (squared > 1e-12) {
                /* A quadrilateral is one step, written on whichever side the
                 * painter is when the walk reaches it. */
                const int64_t step = t.step++;
                if (step >= t.skip) {
                    const double reach = bias / sqrt(squared);
                    const int64_t ox = roundHalfEven(dy * reach);
                    const int64_t oy = roundHalfEven(dx * reach);
                    const int64_t xs[4] = {x0 + ox, x0 - ox, x1 - ox, x1 + ox};
                    const int64_t ys[4] = {y0 + oy, y0 - oy, y1 - oy, y1 + oy};
                    convexFill(&t.surface, xs, ys, 4, JAI_XY_SHIFT, JAI_XY_ONE - 1, 0);
                }
            }
            if (caps & CAP_START) blendDisc(&t, px, py, radius);
            if (caps & CAP_END) blendDisc(&t, cx, cy, radius);
            px = cx;
            py = cy;
            caps = CAP_END;
        }
    }
    if (t.bad) return jaiThrow(vm.cValueError, "cannot convert float NaN to int");
    *out = INT_VAL(t.stopAt);
    return true;
}
