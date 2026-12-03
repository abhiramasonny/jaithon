// PX4 WMM lookup reference for tests/fixtures/wmm.txt: `wmmref 300 10`. Build: clang++ -std=gnu++17 -O3 -ffp-contract=off
// -fno-builtin -I$PX4_ROOT/src/lib -I$PX4_ROOT/src wmmref.cpp $PX4_ROOT/src/lib/world_magnetic_model/geo_mag_declination.cpp crlibm.cpp
#include <cstdio>
#include <cstdlib>
#include <world_magnetic_model/geo_mag_declination.h>

static void row(double la, double lo)
{
	printf("%.17g %.17g %.9g %.9g %.9g\n", la, lo, (double)get_mag_declination_degrees(la, lo),
	       (double)get_mag_inclination_degrees(la, lo), (double)get_mag_strength_gauss(la, lo));
}

int main(int argc, char **argv)
{
	int n = argc > 1 ? atoi(argv[1]) : 20000;
	double step = argc > 2 ? atof(argv[2]) : 2.5;
	srand(1);

	for (double la = -95; la <= 95; la += step) for (double lo = -200; lo <= 200; lo += step) { row(la, lo); }

	for (int i = 0; i < n; i++) {
		double la = -90 + 180.0 * rand() / RAND_MAX, lo = -180 + 360.0 * rand() / RAND_MAX;
		if (i % 10 == 0) { la = (rand() % 19 - 9) * 10.0; lo = (rand() % 37 - 18) * 10.0; }
		if (i % 10 == 1) { la = (rand() % 19 - 9) * 10.0 + 1e-9; lo = (rand() % 37 - 18) * 10.0 - 1e-9; }
		if (i % 10 == 2) { la = (rand() % 19 - 9) * 10.0 - 1e-6; lo = (rand() % 37 - 18) * 10.0 + 1e-6; }
		row(la, lo);
	}
}
