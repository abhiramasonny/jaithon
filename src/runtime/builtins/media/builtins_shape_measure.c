/* builtins_shape_measure.c — area, moments, Hu invariants and shape matching. */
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

/* --- measures over a contour ---------------------------------------- */

/* `points_area(contour, oriented)` -- `contour_area` for two or more points:
 * the shoelace sum in doubles, halved, its magnitude unless `oriented`. Null
 * when a point is not an object with integer `x` and `y`. */
bool primPointsArea(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *contour;
    if (!jaiArgList(args[0], 1, "points_area", &contour)) return false;
    if (!IS_BOOL(args[1])) return jaiThrow(vm.cTypeError, "points_area(): oriented must be a bool");
    const int count = contour->count;
    *out = NULL_VAL;
    if (count < 2) return true;
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    int64_t px, py;
    if (!jaiReadPoint(&reader, jaiListGet(contour, count - 1), &px, &py)) return true;
    double total = 0.0;
    for (int i = 0; i < count; i++) {
        int64_t x, y;
        if (!jaiReadPoint(&reader, jaiListGet(contour, i), &x, &y)) return true;
        total += (double)px * (double)y - (double)x * (double)py;
        px = x;
        py = y;
    }
    total *= 0.5;
    *out = FLOAT_VAL(AS_BOOL(args[1]) ? total : fabs(total));
    return true;
}

/* `points_moments(contour, out)` -- the ten sums `moments_f` accumulates over
 * a polygon by Green's theorem, for a contour of one or more points, written
 * to `out` in its order: a00, a10, a01, a20, a11, a02, a30, a21, a12, a03.
 * Every product and sum is the one `moments_f` forms, in its order, over
 * `float(point.x)` and `float(point.y)`, so `moments` makes the same Moments
 * from them to the bit -- without the list of `Point2f` it used to build
 * first. False, writing nothing, when a point is not an object with integer
 * `x` and `y`. */
bool primPointsMoments(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *contour, *sums;
    if (!jaiArgList(args[0], 1, "points_moments", &contour)) return false;
    if (!jaiArgList(args[1], 2, "points_moments", &sums)) return false;
    if (sums->count < 10) {
        return jaiThrow(vm.cValueError, "points_moments(): the sums list holds %d of 10 values",
                        sums->count);
    }
    *out = BOOL_VAL(false);
    const int count = contour->count;
    if (count == 0) return true;
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    int64_t ix, iy;
    if (!jaiReadPoint(&reader, jaiListGet(contour, count - 1), &ix, &iy)) return true;
    double a00 = 0.0, a10 = 0.0, a01 = 0.0, a20 = 0.0, a11 = 0.0;
    double a02 = 0.0, a30 = 0.0, a21 = 0.0, a12 = 0.0, a03 = 0.0;
    double px = (double)ix;
    double py = (double)iy;
    double px2 = px * px;
    double py2 = py * py;
    for (int index = 0; index < count; index++) {
        if (!jaiReadPoint(&reader, jaiListGet(contour, index), &ix, &iy)) return true;
        const double x = (double)ix;
        const double y = (double)iy;
        const double x2 = x * x;
        const double y2 = y * y;
        const double cross = px * y - x * py;
        const double sx = px + x;
        const double sy = py + y;
        a00 += cross;
        a10 += cross * sx;
        a01 += cross * sy;
        a20 += cross * (px * sx + x2);
        a11 += cross * (px * (sy + py) + x * (sy + y));
        a02 += cross * (py * sy + y2);
        a30 += cross * sx * (px2 + x2);
        a03 += cross * sy * (py2 + y2);
        a21 += cross * (px2 * (3.0 * py + y) + 2.0 * px * x * sy + x2 * (py + 3.0 * y));
        a12 += cross * (py2 * (3.0 * px + x) + 2.0 * py * y * sx + y2 * (px + 3.0 * x));
        px = x;
        py = y;
        px2 = x2;
        py2 = y2;
    }
    const double values[10] = {a00, a10, a01, a20, a11, a02, a30, a21, a12, a03};
    for (int i = 0; i < 10; i++) jaiListPut(sums, i, FLOAT_VAL(values[i]));
    jaiListTouch(sums);
    *out = BOOL_VAL(true);
    return true;
}

/* `points_hu(points)` -- the seven Hu invariants of a contour of one or more
 * points, as `hu_moments(moments(points))` makes them: the ten Green's
 * theorem sums, signed and scaled as `moments_of_sums` scales them, the
 * central and normalised moments as `Moments.init` derives them, and the
 * seven combinations `hu_moments` takes -- each operation the Jaithon's, in
 * its order. `match_shapes` asks for two of these a comparison, and making
 * each through two objects and their twenty-four fields was most of its cost:
 * 3600 comparisons took 21.7 ms against OpenCV's 2.9.
 *
 * Returns a new list of seven floats, or null when a point is not an object
 * with integer `x` and `y`. */
static bool contourHu(ObjList *contour, double hu[7]) {
    const int count = contour->count;
    if (count == 0) return false;
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    int64_t ix, iy;
    if (!jaiReadPoint(&reader, jaiListGet(contour, count - 1), &ix, &iy)) return false;
    double a00 = 0.0, a10 = 0.0, a01 = 0.0, a20 = 0.0, a11 = 0.0;
    double a02 = 0.0, a30 = 0.0, a21 = 0.0, a12 = 0.0, a03 = 0.0;
    double px = (double)ix, py = (double)iy;
    double px2 = px * px, py2 = py * py;
    for (int index = 0; index < count; index++) {
        if (!jaiReadPoint(&reader, jaiListGet(contour, index), &ix, &iy)) return false;
        const double x = (double)ix, y = (double)iy;
        const double x2 = x * x, y2 = y * y;
        const double cross = px * y - x * py;
        const double sx = px + x, sy = py + y;
        a00 += cross;
        a10 += cross * sx;
        a01 += cross * sy;
        a20 += cross * (px * sx + x2);
        a11 += cross * (px * (sy + py) + x * (sy + y));
        a02 += cross * (py * sy + y2);
        a30 += cross * sx * (px2 + x2);
        a03 += cross * sy * (py2 + y2);
        a21 += cross * (px2 * (3.0 * py + y) + 2.0 * px * x * sy + x2 * (py + 3.0 * y));
        a12 += cross * (py2 * (3.0 * px + x) + 2.0 * py * y * sx + y2 * (px + 3.0 * x));
        px = x;
        py = y;
        px2 = x2;
        py2 = y2;
    }

    /* `moments_of_sums`. */
    double m[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (!(fabs(a00) <= 1e-12)) {
        const double sign = a00 > 0.0 ? 1.0 : -1.0;
        m[0] = a00 * sign / 2.0;
        m[1] = a10 * sign / 6.0;
        m[2] = a01 * sign / 6.0;
        m[3] = a20 * sign / 12.0;
        m[4] = a11 * sign / 24.0;
        m[5] = a02 * sign / 12.0;
        m[6] = a30 * sign / 20.0;
        m[7] = a21 * sign / 60.0;
        m[8] = a12 * sign / 60.0;
        m[9] = a03 * sign / 20.0;
    }
    const double m00 = m[0], m10 = m[1], m01 = m[2], m20 = m[3], m11 = m[4];
    const double m02 = m[5], m30 = m[6], m21 = m[7], m12 = m[8], m03 = m[9];

    /* `Moments.init`. */
    double inverse = 0.0, cx = 0.0, cy = 0.0;
    if (fabs(m00) > 1e-12) {
        inverse = 1.0 / m00;
        cx = m10 * inverse;
        cy = m01 * inverse;
    }
    const double mu20 = m20 - m10 * cx;
    double mu11 = m11 - m10 * cy;
    const double mu02 = m02 - m01 * cy;
    const double kept11 = mu11;
    const double mu30 = m30 - cx * (3.0 * mu20 + cx * m10);
    mu11 = mu11 + mu11;
    const double mu21 = m21 - cx * (mu11 + cx * m01) - cy * mu20;
    const double mu12 = m12 - cy * (mu11 + cy * m10) - cx * mu02;
    const double mu03 = m03 - cy * (3.0 * mu02 + cy * m01);
    const double root = sqrt(fabs(inverse));
    const double s2 = inverse * inverse;
    const double s3 = s2 * root;
    const double n20 = mu20 * s2;
    const double n11 = kept11 * s2;
    const double n02 = mu02 * s2;
    const double n30 = mu30 * s3;
    const double n21 = mu21 * s3;
    const double n12 = mu12 * s3;
    const double n03 = mu03 * s3;

    /* `hu_moments`. */
    const double t0 = n30 + n12;
    const double t1 = n21 + n03;
    const double q0 = t0 * t0;
    const double q1 = t1 * t1;
    const double n4 = 4.0 * n11;
    const double s = n20 + n02;
    const double d = n20 - n02;
    const double sum0 = q0 - 3.0 * q1;
    const double sum1 = 3.0 * q0 - q1;
    const double values[7] = {
        s,
        d * d + n4 * n11,
        (n30 - 3.0 * n12) * (n30 - 3.0 * n12) + (3.0 * n21 - n03) * (3.0 * n21 - n03),
        q0 + q1,
        (n30 - 3.0 * n12) * t0 * sum0 + (3.0 * n21 - n03) * t1 * sum1,
        d * (q0 - q1) + n4 * t0 * t1,
        (3.0 * n21 - n03) * t0 * sum0 - (n30 - 3.0 * n12) * t1 * sum1,
    };
    for (int i = 0; i < 7; i++) hu[i] = values[i];
    return true;
}

bool primPointsHu(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *contour;
    if (!jaiArgList(args[0], 1, "points_hu", &contour)) return false;
    *out = NULL_VAL;
    double hu[7];
    if (!contourHu(contour, hu)) return true;
    ObjList *made = jaiListNew(7);
    if (made == NULL) return false;
    jaiGCPushRoot(OBJ_VAL(made));
    for (int i = 0; i < 7; i++) jaiListPush(made, FLOAT_VAL(hu[i]));
    jaiGCPopRoot();
    *out = OBJ_VAL(made);
    return true;
}

/* `math.log10` as std.math writes it: the natural logarithm over LN_10,
 * snapped to the integer when that is within 1e-10 and ten to it is exactly
 * the argument, because two roundings leave exact powers of ten just short.
 * Only ever asked of a finite argument over 1e-30 here, or a NaN or an
 * infinity, which pass through as std.math passes them. */
static double shapeLog10(double x) {
    if (x != x) return x;
    if (isinf(x)) return x;
    const double approximate = log(x) / 2.302585092994046;
    const double nearest = round(approximate);
    if (fabs(approximate - nearest) < 1e-10 && !(fabs(nearest) > 22.0) && pow(10.0, nearest) == x) {
        return nearest;
    }
    return approximate;
}

/* `std.math.fabs`, which turns a negative zero positive and passes a NaN. */
static double shapeFabs(double x) {
    if (x < 0.0) return -x;
    if (x == 0.0) return 0.0;
    return x;
}

/* `points_match(a, b, method)` -- `match_shapes`: the two contours' Hu
 * invariants compared through their signed log magnitudes, by reciprocals
 * (1), differences (2) or the largest relative difference (3), each step the
 * Jaithon's. Null when either contour is empty or has a point that is not an
 * object with integer `x` and `y`. */
bool primPointsMatch(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *a, *b;
    int64_t method;
    if (!jaiArgList(args[0], 1, "points_match", &a)) return false;
    if (!jaiArgList(args[1], 2, "points_match", &b)) return false;
    if (!jaiStrWantInt(args[2], "points_match", "the method", &method)) return false;
    *out = NULL_VAL;
    double ha[7], hb[7];
    if (!contourHu(a, ha) || !contourHu(b, hb)) return true;
    double total = 0.0, worst = 0.0;
    for (int i = 0; i < 7; i++) {
        const double ma = shapeFabs(ha[i]);
        const double mb = shapeFabs(hb[i]);
        if (ma <= 1e-30 || mb <= 1e-30) continue;
        const double sa = ha[i] < 0.0 ? -1.0 : 1.0;
        const double sb = hb[i] < 0.0 ? -1.0 : 1.0;
        const double la = sa * shapeLog10(ma);
        const double lb = sb * shapeLog10(mb);
        if (method == 1) {
            total += shapeFabs(1.0 / la - 1.0 / lb);
        } else if (method == 2) {
            total += shapeFabs(la - lb);
        } else {
            const double relative = shapeFabs((la - lb) / la);
            if (relative > worst) worst = relative;
        }
    }
    *out = FLOAT_VAL(method == 3 ? worst : total);
    return true;
}
