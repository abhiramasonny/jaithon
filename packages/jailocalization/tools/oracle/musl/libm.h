// Minimal stand-in for musl's internal libm.h: just what the trig sources here use.
#ifndef JAI_MUSL_LIBM_H
#define JAI_MUSL_LIBM_H
#include <float.h>
#include <math.h>
#include <stdint.h>

#define __sin musl_kernel_sin
#define __cos musl_kernel_cos

#define predict_false(x) __builtin_expect(!!(x), 0)
#define FORCE_EVAL(x) do { volatile double __v = (x); (void)__v; } while (0)
#define EXTRACT_WORDS(hi, lo, d) do { union {double f; uint64_t i;} __u; __u.f = (d); \
  (hi) = __u.i >> 32; (lo) = (uint32_t)__u.i; } while (0)
#define GET_HIGH_WORD(hi, d) do { union {double f; uint64_t i;} __u; __u.f = (d); (hi) = __u.i >> 32; } while (0)
#define GET_LOW_WORD(lo, d) do { union {double f; uint64_t i;} __u; __u.f = (d); (lo) = (uint32_t)__u.i; } while (0)
#define SET_LOW_WORD(d, lo) do { union {double f; uint64_t i;} __u; __u.f = (d); \
  __u.i = (__u.i & 0xffffffff00000000ull) | (uint32_t)(lo); (d) = __u.f; } while (0)

int __rem_pio2_large(double *, double *, int, int, int);
int __rem_pio2(double, double *);
double __sin(double, double, int);
double __cos(double, double);
#endif
