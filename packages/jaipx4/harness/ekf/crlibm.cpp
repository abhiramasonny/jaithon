// Float libm computed in double and rounded once, linked into the crlibm flavor of ekfref.
#include <cmath>

extern "C" {
float sinf(float x) { return (float)sin((double)x); }
float cosf(float x) { return (float)cos((double)x); }
float tanf(float x) { return (float)tan((double)x); }
float expf(float x) { return (float)exp((double)x); }
float logf(float x) { return (float)log((double)x); }
float acosf(float x) { return (float)acos((double)x); }
float asinf(float x) { return (float)asin((double)x); }
float atanf(float x) { return (float)atan((double)x); }
float atan2f(float y, float x) { return (float)atan2((double)y, (double)x); }
float powf(float x, float y) { return (float)pow((double)x, (double)y); }
#if defined(__APPLE__)
struct __float2 __sincosf_stret(float x) { return {(float)sin((double)x), (float)cos((double)x)}; }
#endif
}
