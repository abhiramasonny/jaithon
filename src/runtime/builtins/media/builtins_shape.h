/* builtins_shape.h — what builtins_shape*.c share. */
#ifndef JAI_BUILTINS_SHAPE_H
#define JAI_BUILTINS_SHAPE_H

#include "runtime/runtime.h"

double shapeCos(double x);
double shapeSin(double x);

bool primPointsApprox(int argc, Value *args, Value *out);
bool primPointsMinCircle(int argc, Value *args, Value *out);
bool primPointsArea(int argc, Value *args, Value *out);
bool primPointsMoments(int argc, Value *args, Value *out);
bool primPointsHu(int argc, Value *args, Value *out);
bool primPointsMatch(int argc, Value *args, Value *out);
bool primPointsFitEllipse(int argc, Value *args, Value *out);
bool primPointsFitLine(int argc, Value *args, Value *out);

#endif /* JAI_BUILTINS_SHAPE_H */
