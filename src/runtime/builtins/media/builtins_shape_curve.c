/* builtins_shape_curve.c — curve simplification and the enclosing circle. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "runtime/builtins/media/points.h"
#include "runtime/builtins/media/builtins_shape.h"
#include "runtime/builtins/text/builtins_str.h"
#include "runtime/runtime.h"

#include "vm/gc.h"

#pragma STDC FP_CONTRACT OFF

/* --- curves --------------------------------------------------------- */

/* The points of `curve` as doubles, `float(point.x)` and `float(point.y)` in
 * Jaithon. NULL, having set `*readable` false, when a point is not one. */
static double *curveFloats(ObjList *curve, bool *readable) {
    const int count = curve->count;
    *readable = true;
    double *xy = (double *)malloc((size_t)(count > 0 ? count : 1) * 2 * sizeof(double));
    if (xy == NULL) return NULL;
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    for (int i = 0; i < count; i++) {
        int64_t x, y;
        if (!jaiReadPoint(&reader, jaiListGet(curve, i), &x, &y)) {
            *readable = false;
            free(xy);
            return NULL;
        }
        xy[i * 2] = (double)x;
        xy[i * 2 + 1] = (double)y;
    }
    return xy;
}

/* `furthest_from` in approx.jai: the point furthest from `origin`, the
 * earliest of a tie. */
static int curveFurthest(const double *xy, int count, int origin) {
    const double ox = xy[origin * 2];
    const double oy = xy[origin * 2 + 1];
    int far = 0;
    double furthest = -1.0;
    for (int index = 0; index < count; index++) {
        const double dx = xy[index * 2] - ox;
        const double dy = xy[index * 2 + 1] - oy;
        const double span = dx * dx + dy * dy;
        if (span > furthest) {
            furthest = span;
            far = index;
        }
    }
    return far;
}

/* One entry of `curveSimplify`'s walk: a stretch of the curve still to
 * simplify, from `first` to `last`, or, when `first` is negative, the point
 * at position `last` in `curve`, to keep. */
typedef struct {
    int first;
    int last;
} CurveSpan;

/* `douglas_peucker` in approx.jai, appending the kept points' positions in
 * `curve` to `kept`. The recursion is the same and so is the order of the
 * points it keeps: the stretch before the worst point, the worst point, the
 * stretch after it. Its stack is a heap array rather than C frames, since a
 * curve such as a spiral nests as deep as it has points and the C stack ran
 * out where the Jaithon raised a RecursionError. False when that array cannot
 * grow. */
static bool curveSimplify(const double *xy, int count, int start, int first, int last,
                          int32_t *kept, int *keptCount, double epsilon) {
    size_t capacity = 64;
    size_t depth = 0;
    CurveSpan *stack = (CurveSpan *)malloc(capacity * sizeof(CurveSpan));
    if (stack == NULL) return false;
    stack[depth++] = (CurveSpan){first, last};
    while (depth > 0) {
        const CurveSpan span = stack[--depth];
        if (span.first < 0) {
            kept[(*keptCount)++] = span.last;
            continue;
        }
        first = span.first;
        last = span.last;
        if (last <= first + 1) continue;
        int here = start + first;
        if (here >= count) here -= count;
        const double ax = xy[here * 2];
        const double ay = xy[here * 2 + 1];
        here = start + last;
        if (here >= count) here -= count;
        const double dx = xy[here * 2] - ax;
        const double dy = xy[here * 2 + 1] - ay;
        const double squared = dx * dx + dy * dy;
        double worst = 0.0;
        int worstAt = first;
        for (int index = first + 1; index < last; index++) {
            here = start + index;
            if (here >= count) here -= count;
            const double px = xy[here * 2];
            const double py = xy[here * 2 + 1];
            double gap = (px - ax) * (px - ax) + (py - ay) * (py - ay);
            if (squared > 1e-12) {
                const double dot = (px - ax) * dx + (py - ay) * dy;
                if (dot > 0.0) {
                    double t = 1.0;
                    if (dot < squared) t = dot / squared;
                    const double cx = ax + t * dx;
                    const double cy = ay + t * dy;
                    gap = (px - cx) * (px - cx) + (py - cy) * (py - cy);
                }
            }
            if (gap > worst) {
                worst = gap;
                worstAt = index;
            }
        }
        if (sqrt(worst) <= epsilon) continue;
        if (depth + 3 > capacity) {
            capacity *= 2;
            CurveSpan *grown = (CurveSpan *)realloc(stack, capacity * sizeof(CurveSpan));
            if (grown == NULL) {
                free(stack);
                return false;
            }
            stack = grown;
        }
        here = start + worstAt;
        if (here >= count) here -= count;
        /* Last in, first out: the stretch before the worst point is walked
         * whole before the point is kept and the stretch after it begun. */
        stack[depth++] = (CurveSpan){worstAt, last};
        stack[depth++] = (CurveSpan){-1, here};
        stack[depth++] = (CurveSpan){first, worstAt};
    }
    free(stack);
    return true;
}

/* `points_approx(curve, epsilon, closed)` -- `approx_poly_dp` for a curve of
 * three or more points and a tolerance that is not negative, which the caller
 * has checked: the curve cut at OpenCV's two furthest points if it is closed,
 * each half simplified by Douglas and Peucker, the result made of the
 * caller's own points in OpenCV's rotation. Null when a point is not an
 * object with integer `x` and `y`. */
bool primPointsApprox(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *curve;
    if (!jaiArgList(args[0], 1, "points_approx", &curve)) return false;
    if (!IS_FLOAT(args[1]) || !IS_BOOL(args[2])) {
        return jaiThrow(vm.cTypeError, "points_approx(): wants a float tolerance and a bool");
    }
    const double epsilon = AS_FLOAT(args[1]);
    const bool closed = AS_BOOL(args[2]);
    const int count = curve->count;
    *out = NULL_VAL;
    if (count < 3 || !(epsilon >= 0.0)) return true;
    bool readable;
    double *xy = curveFloats(curve, &readable);
    if (xy == NULL) {
        return readable ? jaiThrow(vm.cRuntimeError, "points_approx(): out of memory") : true;
    }
    int32_t *kept = (int32_t *)malloc((size_t)(count + 2) * sizeof(int32_t));
    if (kept == NULL) {
        free(xy);
        return jaiThrow(vm.cRuntimeError, "points_approx(): out of memory");
    }
    int start = 0;
    if (closed) start = curveFurthest(xy, count, curveFurthest(xy, count, 0));
    const int last = closed ? count : count - 1;
    int keptCount = 0;
    kept[keptCount++] = start;
    const bool simplified = curveSimplify(xy, count, start, 0, last, kept, &keptCount, epsilon);
    free(xy);
    if (!simplified) {
        free(kept);
        return jaiThrow(vm.cRuntimeError, "points_approx(): out of memory");
    }
    if (!closed) kept[keptCount++] = count - 1;

    ObjList *made = jaiListNew(keptCount);
    if (made == NULL) {
        free(kept);
        return false;
    }
    jaiGCPushRoot(OBJ_VAL(made));
    const bool reserved = jaiListReserveExact(made, keptCount);
    jaiGCPopRoot();
    if (!reserved) {
        free(kept);
        return jaiThrow(vm.cRuntimeError, "points_approx(): out of memory");
    }
    Value *slots = jaiListBox(made);
    for (int i = 0; i < keptCount; i++) slots[i] = jaiListGet(curve, kept[i]);
    free(kept);
    made->count = keptCount;
    jaiListTouch(made);
    *out = OBJ_VAL(made);
    return true;
}

/* --- the enclosing circle ------------------------------------------- */

/* `points_min_circle(points, out)` -- `min_enclosing_circle` in
 * shape/enclosing.jai for two or more points: the same fixed shuffle, the
 * same widest pair moved to the front, Welzl's three nested walks with the
 * same slack, and the farthest point as the final say on the radius. Every
 * floating point operation is the one written there, in its order, so the
 * circle is the same to the bit.
 *
 * Writes the centre's x and y and the radius into the first three elements of
 * `out` and returns true; false, writing nothing, when a point is not an
 * object with integer `x` and `y` or a difference of two coordinates would
 * overflow, both of which the Jaithon then meets for itself. */
bool primPointsMinCircle(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *points, *circle;
    if (!jaiArgList(args[0], 1, "points_min_circle", &points)) return false;
    if (!jaiArgList(args[1], 2, "points_min_circle", &circle)) return false;
    if (circle->count < 3) {
        return jaiThrow(vm.cValueError, "points_min_circle(): the circle list holds %d of 3 values",
                        circle->count);
    }
    const int count = points->count;
    *out = BOOL_VAL(false);
    if (count < 2) return true;
    int64_t *xs = (int64_t *)malloc((size_t)count * 2 * sizeof(int64_t));
    if (xs == NULL) return jaiThrow(vm.cRuntimeError, "points_min_circle(): out of memory");
    int64_t *ys = xs + count;
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    for (int i = 0; i < count; i++) {
        if (!jaiReadPoint(&reader, jaiListGet(points, i), &xs[i], &ys[i])) {
            free(xs);
            return true;
        }
    }

    /* `shuffle_points`: Fisher-Yates from the C standard's sample `rand`. */
    {
        int64_t state = 1;
        for (int index = count - 1; index > 0; index--) {
            state = (state * 1103515245 + 12345) % 2147483648LL;
            const int pick = (int)(state % (index + 1));
            const int64_t hx = xs[index], hy = ys[index];
            xs[index] = xs[pick];
            ys[index] = ys[pick];
            xs[pick] = hx;
            ys[pick] = hy;
        }
    }

    /* `lead_with_extremes`: the wider of the two extreme spans to the front. */
    {
        int64_t minX = xs[0], maxX = xs[0], minY = ys[0], maxY = ys[0];
        int left = 0, right = 0, top = 0, bottom = 0;
        for (int index = 1; index < count; index++) {
            const int64_t x = xs[index], y = ys[index];
            if (x < minX) {
                minX = x;
                left = index;
            }
            if (x > maxX) {
                maxX = x;
                right = index;
            }
            if (y < minY) {
                minY = y;
                top = index;
            }
            if (y > maxY) {
                maxY = y;
                bottom = index;
            }
        }
        int64_t wideI, tallI, acrossYI, acrossXI;
        if (__builtin_sub_overflow(maxX, minX, &wideI) || __builtin_sub_overflow(maxY, minY, &tallI) ||
            __builtin_sub_overflow(ys[right], ys[left], &acrossYI) ||
            __builtin_sub_overflow(xs[bottom], xs[top], &acrossXI)) {
            free(xs);
            return true;
        }
        const double wide = (double)wideI, tall = (double)tallI;
        const double acrossY = (double)acrossYI, acrossX = (double)acrossXI;
        int first = left, second = right;
        if (tall * tall + acrossX * acrossX > wide * wide + acrossY * acrossY) {
            first = top;
            second = bottom;
        }
        if (first != second) {
            int64_t hx = xs[0], hy = ys[0];
            xs[0] = xs[first];
            ys[0] = ys[first];
            xs[first] = hx;
            ys[first] = hy;
            if (second == 0) second = first;
            hx = xs[1];
            hy = ys[1];
            xs[1] = xs[second];
            ys[1] = ys[second];
            xs[second] = hx;
            ys[second] = hy;
        }
    }

    /* `welzl_walk`. */
    const double x0 = (double)xs[0];
    const double y0 = (double)ys[0];
    double cx = (x0 + (double)xs[1]) * 0.5;
    double cy = (y0 + (double)ys[1]) * 0.5;
    double r2 = (x0 - cx) * (x0 - cx) + (y0 - cy) * (y0 - cy);
    double limit = r2 + r2 * 1e-12 + 1e-12;
    for (int i = 2; i < count; i++) {
        const double ax = (double)xs[i];
        const double ay = (double)ys[i];
        const double ox = ax - cx;
        const double oy = ay - cy;
        if (ox * ox + oy * oy <= limit) continue;
        cx = (ax + x0) * 0.5;
        cy = (ay + y0) * 0.5;
        r2 = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy);
        limit = r2 + r2 * 1e-12 + 1e-12;
        for (int j = 1; j < i; j++) {
            const double bx = (double)xs[j];
            const double by = (double)ys[j];
            const double mx = bx - cx;
            const double my = by - cy;
            if (mx * mx + my * my <= limit) continue;
            cx = (ax + bx) * 0.5;
            cy = (ay + by) * 0.5;
            r2 = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy);
            limit = r2 + r2 * 1e-12 + 1e-12;
            for (int k = 0; k < j; k++) {
                const double px = (double)xs[k];
                const double py = (double)ys[k];
                const double ix = px - cx;
                const double iy = py - cy;
                if (ix * ix + iy * iy <= limit) continue;
                const double d = 2.0 * (ax * (by - py) + bx * (py - ay) + px * (ay - by));
                if (d > -1e-12 && d < 1e-12) {
                    const double ab = (ax - bx) * (ax - bx) + (ay - by) * (ay - by);
                    const double ap = (ax - px) * (ax - px) + (ay - py) * (ay - py);
                    const double bp = (bx - px) * (bx - px) + (by - py) * (by - py);
                    if (ab >= ap && ab >= bp) {
                        cx = (ax + bx) * 0.5;
                        cy = (ay + by) * 0.5;
                        r2 = ab * 0.25;
                    } else if (ap >= bp) {
                        cx = (ax + px) * 0.5;
                        cy = (ay + py) * 0.5;
                        r2 = ap * 0.25;
                    } else {
                        cx = (bx + px) * 0.5;
                        cy = (by + py) * 0.5;
                        r2 = bp * 0.25;
                    }
                } else {
                    const double a2 = ax * ax + ay * ay;
                    const double b2 = bx * bx + by * by;
                    const double p2 = px * px + py * py;
                    cx = (a2 * (by - py) + b2 * (py - ay) + p2 * (ay - by)) / d;
                    cy = (a2 * (px - bx) + b2 * (ax - px) + p2 * (bx - ax)) / d;
                    r2 = (ax - cx) * (ax - cx) + (ay - cy) * (ay - cy);
                }
                limit = r2 + r2 * 1e-12 + 1e-12;
            }
        }
    }

    /* `farthest_squared`, which has the last word on the radius. */
    double worst = 0.0;
    for (int index = 0; index < count; index++) {
        const double dx = (double)xs[index] - cx;
        const double dy = (double)ys[index] - cy;
        const double squared = dx * dx + dy * dy;
        if (squared > worst) worst = squared;
    }
    free(xs);
    if (worst > r2) r2 = worst;

    jaiListPut(circle, 0, FLOAT_VAL(cx));
    jaiListPut(circle, 1, FLOAT_VAL(cy));
    jaiListPut(circle, 2, FLOAT_VAL(sqrt(r2)));
    jaiListTouch(circle);
    *out = BOOL_VAL(true);
    return true;
}
