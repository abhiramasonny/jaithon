/* builtins_shape_fit.c — the ellipse and line fits. */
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

/* --- the ellipse fit ------------------------------------------------- */

/* `solve_dense` in geometric.jai: Gauss-Jordan elimination with partial
 * pivoting over an n by `width` system, `right` its last column, for the
 * small systems the fits make. `matrix` is n rows of width + 1. */
static void denseSolve(double *matrix, int n, int width, double *solution) {
    const int span = width + 1;
    int column = 0, pivotRow = 0;
    while (column < width && pivotRow < n) {
        int best = pivotRow;
        double bestSize = fabs(matrix[pivotRow * span + column]);
        for (int candidate = pivotRow + 1; candidate < n; candidate++) {
            const double size = fabs(matrix[candidate * span + column]);
            if (size > bestSize) {
                best = candidate;
                bestSize = size;
            }
        }
        if (bestSize < 1e-12) {
            column++;
            continue;
        }
        if (best != pivotRow) {
            for (int k = 0; k < span; k++) {
                const double held = matrix[pivotRow * span + k];
                matrix[pivotRow * span + k] = matrix[best * span + k];
                matrix[best * span + k] = held;
            }
        }
        const double leading = matrix[pivotRow * span + column];
        for (int k = column; k < span; k++) matrix[pivotRow * span + k] /= leading;
        for (int other = 0; other < n; other++) {
            if (other == pivotRow) continue;
            const double factor = matrix[other * span + column];
            if (factor == 0.0) continue;
            for (int k = column; k < span; k++) {
                matrix[other * span + k] -= factor * matrix[pivotRow * span + k];
            }
        }
        pivotRow++;
        column++;
    }
    for (int k = 0; k < width; k++) solution[k] = 0.0;
    int row = 0, lead = 0;
    while (row < n && lead < width) {
        if (fabs(matrix[row * span + lead]) < 1e-12) {
            lead++;
            continue;
        }
        solution[lead] = matrix[row * span + width];
        row++;
        lead++;
    }
}

/* `points_fit_ellipse(points, out)` -- `fit_ellipse` in shape/fit.jai for
 * five or more points: a conic by least squares about the centroid, a two by
 * two solve for its true centre, a second conic about that, and the axes and
 * angle from its eigenvalues. Every sum, product and division is the one the
 * Jaithon makes, in its order -- the normal equations accumulated row by row,
 * the same elimination with the same pivoting -- so the ellipse is the same
 * to the bit. Written there it built a list of five floats a point and walked
 * lists of lists, 159 microseconds for a 50-point blob against OpenCV's 8.
 *
 * Writes the centre's x and y, the shorter and the longer axis and the angle
 * into `out` and returns true; false, writing nothing, when a point is not an
 * object with integer `x` and `y`. A set that does not determine an ellipse
 * throws as the Jaithon does. */
bool primPointsFitEllipse(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *points, *fitted;
    if (!jaiArgList(args[0], 1, "points_fit_ellipse", &points)) return false;
    if (!jaiArgList(args[1], 2, "points_fit_ellipse", &fitted)) return false;
    if (fitted->count < 5) {
        return jaiThrow(vm.cValueError, "points_fit_ellipse(): the out list holds %d of 5 values",
                        fitted->count);
    }
    const int count = points->count;
    *out = BOOL_VAL(false);
    if (count < 5) return true;
    double *xy = (double *)malloc((size_t)count * 2 * sizeof(double));
    if (xy == NULL) return jaiThrow(vm.cRuntimeError, "points_fit_ellipse(): out of memory");
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    for (int i = 0; i < count; i++) {
        int64_t x, y;
        if (!jaiReadPoint(&reader, jaiListGet(points, i), &x, &y)) {
            free(xy);
            return true;
        }
        xy[i * 2] = (double)x;
        xy[i * 2 + 1] = (double)y;
    }

    double cx = 0.0, cy = 0.0;
    for (int i = 0; i < count; i++) {
        cx += xy[i * 2];
        cy += xy[i * 2 + 1];
    }
    cx /= (double)count;
    cy /= (double)count;

    /* `least_squares` over [-u*u, -v*v, -u*v, u, v]. */
    double normal[5 * 6];
    for (int k = 0; k < 30; k++) normal[k] = 0.0;
    for (int p = 0; p < count; p++) {
        const double u = xy[p * 2] - cx;
        const double v = xy[p * 2 + 1] - cy;
        const double row[5] = {-u * u, -v * v, -u * v, u, v};
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 5; j++) normal[i * 6 + j] += row[i] * row[j];
            normal[i * 6 + 5] += row[i];
        }
    }
    double conic[5];
    denseSolve(normal, 5, 5, conic);

    double centre[2 * 3] = {2.0 * conic[0], conic[2], conic[3], conic[2], 2.0 * conic[1], conic[4]};
    double offset[2];
    denseSolve(centre, 2, 2, offset);

    /* `least_squares` over [u*u, v*v, u*v] about the true centre. */
    double second[3 * 4];
    for (int k = 0; k < 12; k++) second[k] = 0.0;
    for (int p = 0; p < count; p++) {
        const double u = xy[p * 2] - cx - offset[0];
        const double v = xy[p * 2 + 1] - cy - offset[1];
        const double row[3] = {u * u, v * v, u * v};
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) second[i * 4 + j] += row[i] * row[j];
            second[i * 4 + 3] += row[i];
        }
    }
    free(xy);
    double shape[3];
    denseSolve(second, 3, 3, shape);
    const double a = shape[0], b = shape[1], c = shape[2];

    const double root = sqrt((a - b) * (a - b) + c * c);
    const double larger = (a + b + root) * 0.5;
    const double smaller = (a + b - root) * 0.5;
    if (fabs(larger) <= 1e-12 || fabs(smaller) <= 1e-12) {
        return jaiThrow(vm.cValueError, "these points do not determine an ellipse");
    }
    const double shortAxis = 2.0 / sqrt(fabs(larger));
    const double longAxis = 2.0 / sqrt(fabs(smaller));
    double angle = 0.5 * atan2(c, a - b) * 180.0 / 3.141592653589793 + 180.0;
    while (angle >= 180.0) angle -= 180.0;
    while (angle < 0.0) angle += 180.0;

    const double values[5] = {cx + offset[0], cy + offset[1], shortAxis, longAxis, angle};
    for (int i = 0; i < 5; i++) jaiListPut(fitted, i, FLOAT_VAL(values[i]));
    jaiListTouch(fitted);
    *out = BOOL_VAL(true);
    return true;
}

/* --- the line fit ---------------------------------------------------- */

/* `weighted_fit` in shape/fit.jai: the weighted centroid and the principal
 * direction of the weighted scatter about it. False when every weight came
 * to nothing, which the Jaithon reports as an error. */
static bool lineWeightedFit(const double *xy, const double *weights, int count, double result[4]) {
    double total = 0.0, sx = 0.0, sy = 0.0;
    for (int i = 0; i < count; i++) {
        const double w = weights[i];
        total += w;
        sx += w * xy[i * 2];
        sy += w * xy[i * 2 + 1];
    }
    if (total <= 1e-12) return false;
    const double cx = sx / total;
    const double cy = sy / total;
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (int i = 0; i < count; i++) {
        const double w = weights[i];
        const double dx = xy[i * 2] - cx;
        const double dy = xy[i * 2 + 1] - cy;
        sxx += w * dx * dx;
        syy += w * dy * dy;
        sxy += w * dx * dy;
    }
    const double difference = sxx - syy;
    const double angle = 0.5 * atan2(2.0 * sxy, difference);
    result[0] = shapeCos(angle);
    result[1] = shapeSin(angle);
    result[2] = cx;
    result[3] = cy;
    return true;
}

/* `loss_weight`: how much a point this far from the line counts next pass. */
static double lineLossWeight(int64_t distType, double r) {
    if (distType == 1) return 1.0 / (r >= 1e-6 ? r : 1e-6);
    if (distType == 5) return 1.0 / (1.0 + r / 1.3998);
    if (distType == 6) {
        const double t = r / 2.9846;
        return exp(-t * t);
    }
    if (distType == 7) {
        if (r < 1.345) return 1.0;
        return 1.345 / r;
    }
    return 1.0;
}

/* `points_fit_line(points, dist_type, out)` -- `fit_line` in shape/fit.jai
 * for two or more points: the least-squares line, then for any loss but L2
 * ten more fits each reweighted by how far every point fell from the last.
 * The same sums in the same order, so the line is the same to the bit.
 * Writes vx, vy, x0, y0 into `out` and returns true; false, writing nothing,
 * when a point is not an object with integer `x` and `y`. */
bool primPointsFitLine(int argc, Value *args, Value *out) {
    (void)argc;
    ObjList *points, *line;
    int64_t distType;
    if (!jaiArgList(args[0], 1, "points_fit_line", &points)) return false;
    if (!jaiStrWantInt(args[1], "points_fit_line", "the distance type", &distType)) return false;
    if (!jaiArgList(args[2], 3, "points_fit_line", &line)) return false;
    if (line->count < 4) {
        return jaiThrow(vm.cValueError, "points_fit_line(): the out list holds %d of 4 values",
                        line->count);
    }
    const int count = points->count;
    *out = BOOL_VAL(false);
    if (count < 2) return true;
    double *xy = (double *)malloc((size_t)count * 3 * sizeof(double));
    if (xy == NULL) return jaiThrow(vm.cRuntimeError, "points_fit_line(): out of memory");
    double *weights = xy + count * 2;
    JaiPointReader reader;
    jaiPointReaderInit(&reader);
    for (int i = 0; i < count; i++) {
        int64_t x, y;
        if (!jaiReadPoint(&reader, jaiListGet(points, i), &x, &y)) {
            free(xy);
            return true;
        }
        xy[i * 2] = (double)x;
        xy[i * 2 + 1] = (double)y;
        weights[i] = 1.0;
    }
    double result[4];
    bool ok = lineWeightedFit(xy, weights, count, result);
    if (ok && distType != 2) {
        for (int pass = 0; pass < 10 && ok; pass++) {
            for (int i = 0; i < count; i++) {
                const double dx = xy[i * 2] - result[2];
                const double dy = xy[i * 2 + 1] - result[3];
                const double away = fabs(dx * -result[1] + dy * result[0]);
                weights[i] = lineLossWeight(distType, away);
            }
            ok = lineWeightedFit(xy, weights, count, result);
        }
    }
    free(xy);
    if (!ok) return jaiThrow(vm.cValueError, "every point was weighted to nothing");
    for (int i = 0; i < 4; i++) jaiListPut(line, i, FLOAT_VAL(result[i]));
    jaiListTouch(line);
    *out = BOOL_VAL(true);
    return true;
}
