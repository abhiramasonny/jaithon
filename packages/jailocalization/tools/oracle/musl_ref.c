// Reference outputs of the musl trig functions the exact oracle links: records of
// x, y, sin(x), cos(x), atan2(x, y), asin(x / s), acos(x / s), atan(x) as little-endian doubles.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t state = 88172645463325252ULL;

static double uniform(void)
{
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return (double)(state >> 11) / 9007199254740992.0;
}

int main(int argc, char ** argv)
{
  long n = argc > 2 ? atol(argv[2]) : 200000;
  FILE * f = fopen(argv[1], "wb");
  const double scales[6] = {1e-6, 0.01, 1.0, 4.0, 50.0, 1e6};
  for (long i = 0; i < n; ++i) {
    double s = scales[i % 6];
    double x = (uniform() * 2.0 - 1.0) * s;
    double y = (uniform() * 2.0 - 1.0) * scales[(i / 6) % 6];
    double r[8] = {x, y, sin(x), cos(x), atan2(x, y), asin(x / s), acos(x / s), atan(x)};
    fwrite(r, 8, 8, f);
  }
  fclose(f);
  return 0;
}
