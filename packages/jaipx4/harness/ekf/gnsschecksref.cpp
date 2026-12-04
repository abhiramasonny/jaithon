// GnssChecks reference for tests/fixtures/gnss_checks.txt: random sample sequences (jitter, glitches, fix and flag
// changes, valid and invalid velocity) through PX4's GnssChecks; each line is the inputs, then usable and internals.
#include <cstdio>
#include <cstdlib>
#include <lib/gnss/gnss_checks.hpp>

static float urand(float a, float b) { return a + (b - a) * (float)rand() / (float)RAND_MAX; }

int main(int argc, char **argv)
{
	const int n = argc > 1 ? atoi(argv[1]) : 2000;
	srand(argc > 2 ? atoi(argv[2]) : 7);
	GnssChecks checks{};
	gnssChecksSample s{};
	s.lat = 47.3977419;
	s.lon = 8.5455938;
	s.alt = 488.f;
	uint64_t t = 1000000;
	bool armed = false, in_air = false, at_rest = true;

	for (int i = 0; i < n; i++) {
		t += (uint64_t)(urand(0.f, 1.f) < 0.05f ? urand(0.5e6f, 9e6f) : urand(150e3f, 250e3f));
		s.time_us = t;
		s.lat += urand(-2e-9f, 2e-9f) + (urand(0.f, 1.f) < 0.005f ? urand(-1e-4f, 1e-4f) : 0.f);
		s.lon += urand(-2e-9f, 2e-9f);
		s.alt += urand(-0.005f, 0.005f) + (urand(0.f, 1.f) < 0.005f ? urand(-3.f, 3.f) : 0.f);
		s.vel = matrix::Vector3f(urand(-0.05f, 0.05f), urand(-0.05f, 0.05f), urand(-0.1f, 0.1f));
		if (urand(0.f, 1.f) < 0.01f) { s.vel(0) = urand(-30.f, 30.f); }
		s.vel_valid = urand(0.f, 1.f) < 0.8f;
		s.hacc = urand(0.f, 1.f) < 0.01f ? 4.f : urand(0.3f, 2.f);
		s.vacc = urand(0.f, 1.f) < 0.01f ? 6.f : urand(0.5f, 3.f);
		s.sacc = urand(0.f, 1.f) < 0.02f ? 0.7f : urand(0.1f, 0.45f);
		s.fix_type = urand(0.f, 1.f) < 0.01f ? 2 : 3;
		s.nsats = urand(0.f, 1.f) < 0.01f ? 4 : (uint8_t)urand(8.f, 20.f);
		s.pdop = urand(0.f, 1.f) < 0.01f ? 3.f : urand(0.5f, 2.f);
		s.spoofed = urand(0.f, 1.f) < 0.003f;
		s.jammed = urand(0.f, 1.f) < 0.003f;
		if (urand(0.f, 1.f) < 0.02f) { armed = !armed; }
		if (urand(0.f, 1.f) < 0.02f) { in_air = !in_air; }
		if (urand(0.f, 1.f) < 0.05f) { at_rest = !at_rest; }
		const bool usable = checks.run(s, armed, in_air, at_rest);
		printf("%llu %.17g %.17g %.9g %.9g %.9g %.9g %d %.9g %.9g %.9g %d %d %.9g %d %d %d %d %d %d %d %.9g %.9g %.9g %.9g\n",
		       (unsigned long long)s.time_us, s.lat, s.lon, (double)s.alt, (double)s.vel(0), (double)s.vel(1), (double)s.vel(2),
		       s.vel_valid, (double)s.hacc, (double)s.vacc, (double)s.sacc, s.fix_type, s.nsats, (double)s.pdop, s.spoofed,
		       s.jammed, armed, in_air, at_rest, usable, checks.getStrictFailFlags(),
		       (double)checks.horizontal_position_drift_rate_m_s(), (double)checks.vertical_position_drift_rate_m_s(),
		       (double)checks.filtered_horizontal_velocity_m_s(), (double)checks.horizontal_kinematic_inconsistency_m_s());
	}
}
