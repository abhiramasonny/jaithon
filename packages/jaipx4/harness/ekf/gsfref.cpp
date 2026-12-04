// PX4's EKF-GSF yaw estimator on synthetic IMU and velocity streams, dumping inputs and full state: `gsfref short|long <stride> <out>`.
// Build: clang++ -std=gnu++17 -O3 -ffp-contract=off -fno-builtin -Dprivate=public <INC/DEFS of build.sh> $PX4/src/modules/ekf2/EKF/yaw_estimator/EKFGSF_yaw.cpp gsfref.cpp crlibm.cpp -o gsfref
#include "yaw_estimator/EKFGSF_yaw.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>

using matrix::Vector2f;
using matrix::Vector3f;

static FILE *g_out;
static int g_stride = 1;
static long g_calls = 0;
static uint64_t g_rng = 88172645463325252ull;

static double rnd()
{
	g_rng ^= g_rng << 13;
	g_rng ^= g_rng >> 7;
	g_rng ^= g_rng << 17;
	return (double)(g_rng >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

static void f32(float v) { fprintf(g_out, " %.9g", (double)v); }

static void dump(EKFGSF_yaw &e)
{
	fprintf(g_out, "Y");
	f32(e.getYaw());
	f32(e.getYawVar());
	fprintf(g_out, " %d\n", e.isActive());
	g_calls++;
	if (g_calls % g_stride != 0) { return; }
	fprintf(g_out, "S");
	for (int m = 0; m < N_MODELS_EKFGSF; m++) {
		for (int i = 0; i < 4; i++) { f32(e._ahrs_ekf_gsf[m].q(i)); }
		for (int i = 0; i < 3; i++) { f32(e._ahrs_ekf_gsf[m].gyro_bias(i)); }
		for (int i = 0; i < 3; i++) { f32(e._ekf_gsf[m].X(i)); }
		for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { f32(e._ekf_gsf[m].P(i, j)); }
		f32(e._ekf_gsf[m].nis);
		f32(e._ekf_gsf[m].S_det_inverse);
		f32(e._ekf_gsf[m].innov(0));
		f32(e._ekf_gsf[m].innov(1));
		f32(e._model_weights(m));
	}
	for (int i = 0; i < 3; i++) { f32(e._ahrs_accel(i)); }
	f32(e._gsf_yaw);
	f32(e._gsf_yaw_variance);
	f32(e._time_since_last_vel_fusion);
	f32(e._true_airspeed);
	fprintf(g_out, " %d %d\n", e._ahrs_ekf_gsf_tilt_aligned, e._ekf_gsf_vel_fuse_started);
}

struct Sim {
	double q[4] {1, 0, 0, 0};
	double vel[3] {};
	double rate[3] {};
	double acc[3] {};
};

static void qrot(const double q[4], const double v[3], double out[3])
{
	const double a = q[0], b = q[1], c = q[2], d = q[3];
	const double R[3][3] = {
		{1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (a * c + b * d)},
		{2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b)},
		{2 * (b * d - a * c), 2 * (a * b + c * d), 1 - 2 * (b * b + c * c)}};
	for (int i = 0; i < 3; i++) { out[i] = R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2]; }
}

static void qrot_t(const double q[4], const double v[3], double out[3])
{
	const double qc[4] = {q[0], -q[1], -q[2], -q[3]};
	qrot(qc, v, out);
}

static void predict(EKFGSF_yaw &e, Sim &s, double dt, bool in_air, double noise)
{
	const double ang = sqrt(s.rate[0] * s.rate[0] + s.rate[1] * s.rate[1] + s.rate[2] * s.rate[2]) * dt;
	if (ang > 0) {
		const double ax[3] = {s.rate[0] * dt / ang, s.rate[1] * dt / ang, s.rate[2] * dt / ang};
		const double dq[4] = {cos(ang / 2), ax[0] * sin(ang / 2), ax[1] * sin(ang / 2), ax[2] * sin(ang / 2)};
		const double *q = s.q;
		double r[4] = {q[0] * dq[0] - q[1] * dq[1] - q[2] * dq[2] - q[3] * dq[3],
			       q[1] * dq[0] + q[0] * dq[1] - q[3] * dq[2] + q[2] * dq[3],
			       q[2] * dq[0] + q[3] * dq[1] + q[0] * dq[2] - q[1] * dq[3],
			       q[3] * dq[0] - q[2] * dq[1] + q[1] * dq[2] + q[0] * dq[3]};
		const double n = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
		for (int i = 0; i < 4; i++) { s.q[i] = r[i] / n; }
	}
	for (int i = 0; i < 3; i++) { s.vel[i] += s.acc[i] * dt; }
	const double sf_ned[3] = {s.acc[0], s.acc[1], s.acc[2] - 9.80665};
	double sf_body[3];
	qrot_t(s.q, sf_ned, sf_body);
	Vector3f da, dv;
	for (int i = 0; i < 3; i++) {
		da(i) = (float)((s.rate[i] + noise * 0.01 * rnd()) * dt);
		dv(i) = (float)((sf_body[i] + noise * 0.3 * rnd()) * dt);
	}
	const float fdt = (float)dt;
	fprintf(g_out, "P");
	for (int i = 0; i < 3; i++) { f32(da(i)); }
	f32(fdt);
	for (int i = 0; i < 3; i++) { f32(dv(i)); }
	f32(fdt);
	fprintf(g_out, " %d\n", in_air);
	e.predict(da, fdt, dv, fdt, in_air);
	dump(e);
}

static void fuse(EKFGSF_yaw &e, Sim &s, float acc, bool in_air, double spike = 0)
{
	const Vector2f v((float)(s.vel[0] + 0.05 * rnd() + spike), (float)(s.vel[1] + 0.05 * rnd() - spike));
	fprintf(g_out, "V");
	f32(v(0));
	f32(v(1));
	f32(acc);
	fprintf(g_out, " %d\n", in_air);
	e.fuseVelocity(v, acc, in_air);
	dump(e);
}

static void bias(EKFGSF_yaw &e, float x, float y, float z, bool force)
{
	fprintf(g_out, "B");
	f32(x);
	f32(y);
	f32(z);
	fprintf(g_out, " %d\n", force);
	e.setGyroBias(Vector3f(x, y, z), force);
	dump(e);
}

static void airspeed(EKFGSF_yaw &e, float tas)
{
	fprintf(g_out, "A");
	f32(tas);
	fprintf(g_out, "\n");
	e.setTrueAirspeed(tas);
	dump(e);
}

static void reset(EKFGSF_yaw &e)
{
	fprintf(g_out, "R\n");
	e.reset();
	dump(e);
}

static void segment(EKFGSF_yaw &e, Sim &s, int steps, double dt, int fuse_every, bool in_air, float acc,
		    double noise = 1.0, double spike = 0)
{
	for (int k = 0; k < steps; k++) {
		predict(e, s, dt, in_air, noise);
		if (fuse_every > 0 && k % fuse_every == fuse_every - 1) { fuse(e, s, acc, in_air, spike); }
	}
}

static void set(double v[3], double x, double y, double z)
{
	v[0] = x;
	v[1] = y;
	v[2] = z;
}

static void run_short(EKFGSF_yaw &e)
{
	Sim s;
	const double yaw0 = 0.7;
	s.q[0] = cos(yaw0 / 2);
	s.q[3] = sin(yaw0 / 2);
	set(s.acc, 3.0, 0, 0);
	segment(e, s, 3, 0.01, 0, false, 0.5f);
	set(s.acc, 0, 0, 0);
	segment(e, s, 30, 0.01, 0, false, 0.5f);
	bias(e, 0.001f, -0.002f, 0.003f, false);
	segment(e, s, 20, 0.01, 4, false, 0.3f);
	set(s.acc, 1.5, -0.8, -0.3);
	set(s.rate, 0.05, -0.02, 0.6);
	segment(e, s, 120, 0.01, 4, true, 0.3f);
	bias(e, 0.002f, 0.001f, -0.001f, true);
	set(s.acc, -2.0, 1.0, 0.2);
	set(s.rate, 0.3, 0.2, -1.5);
	segment(e, s, 100, 0.01, 4, true, 0.4f);
	segment(e, s, 12, 0.01, 4, true, 0.4f, 1.0, 6.0);
	airspeed(e, 15.f);
	set(s.rate, 0.0, 0.05, 0.4);
	set(s.acc, 4.0, 3.0, 0.0);
	segment(e, s, 60, 0.01, 4, true, 2.5f);
	airspeed(e, NAN);
	set(s.acc, 0, 0, 0);
	set(s.rate, 0, 0, 0.1);
	segment(e, s, 10, 0.0005, 0, true, 0.3f);
	segment(e, s, 130, 0.5, 0, true, 0.3f);
	segment(e, s, 30, 0.01, 4, false, 0.3f);
	reset(e);
	segment(e, s, 40, 0.01, 4, false, 0.0f);
}

static void run_long(EKFGSF_yaw &e)
{
	Sim s;
	for (int rep = 0; rep < 40; rep++) {
		const double yaw0 = 3.0 * rnd();
		s = Sim{};
		s.q[0] = cos(yaw0 / 2);
		s.q[3] = sin(yaw0 / 2);
		reset(e);
		set(s.acc, 0, 0, 0);
		segment(e, s, 200, 0.01, 20, false, 0.5f, 0.5);
		for (int leg = 0; leg < 12; leg++) {
			set(s.acc, 3 * rnd(), 3 * rnd(), 0.5 * rnd());
			set(s.rate, 0.4 * rnd(), 0.4 * rnd(), 2.0 * rnd());
			const bool in_air = rnd() > -0.6;
			const float acc = (float)(0.3 + 0.25 * (rnd() + 1));
			const double spike = rnd() > 0.8 ? 8.0 * rnd() : 0.0;
			segment(e, s, 150, 0.01 + 0.002 * rnd(), 20, in_air, acc, 1.0, spike);
			if (rnd() > 0.7) { bias(e, (float)(0.01 * rnd()), (float)(0.01 * rnd()), (float)(0.01 * rnd()), rnd() > 0); }
			if (rnd() > 0.8) { airspeed(e, rnd() > 0 ? (float)(10 + 10 * rnd()) : NAN); }
		}
		set(s.rate, 0, 0, 0);
		set(s.acc, 0, 0, 0);
		if (rep % 5 == 0) { segment(e, s, 130, 0.5, 0, true, 0.3f); }
	}
}

int main(int argc, char **argv)
{
	if (argc < 4) {
		fprintf(stderr, "usage: gsfref short|long <stride> <out>\n");
		return 2;
	}
	g_stride = atoi(argv[2]);
	g_out = fopen(argv[3], "w");
	EKFGSF_yaw e;
	if (!strcmp(argv[1], "short")) { run_short(e); }
	else { run_long(e); }
	fclose(g_out);
	return 0;
}
