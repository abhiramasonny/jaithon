// Records mc_att_control's stabilized setpoint path (PX4's StickYaw, AlphaFilter, SlewRate, matrix, math and
// AttitudeControl::adaptAttitudeSetpoint, with generate_attitude_setpoint, throttle_curve, the heading reset and
// the end-of-Run slews copied line for line) and mc_rate_control's acro mapping, as text rows for stab_compare.jai.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>

#include <lib/mathlib/mathlib.h>
#include <lib/mathlib/math/filter/AlphaFilter.hpp>
#include <lib/matrix/matrix/math.hpp>
#include <lib/slew_rate/SlewRate.hpp>
#include <lib/stick_yaw/StickYaw.hpp>
#include <lib/sticks/Sticks.hpp>
#include <AttitudeControl.hpp>

using namespace matrix;

extern uint64_t autoref_now;
extern std::map<std::string, float> autoref_params;

static FILE *fp;

static void f(float x) { fprintf(fp, " %.9g", (double)x); }

struct Params {
	float tilt_max_deg{35.f}, tilt_tau{0.f}, deadzone{.1f}, thr_hover{.5f}, thr_max{1.f}, manthr_min{.08f};
	int airmode{0}, curve{0};
	float y_max{150.f}, y_tau{.08f};
};

struct Stab {
	Params p;
	StickYaw stick_yaw{nullptr};
	AlphaFilter<float> roll_f, pitch_f;
	SlewRate<float> thr_min, thr_max, hover;
	float hte{NAN};
	float yaw_sp{0.f};
	float man_tilt_max{0.f};
	AttitudeControl ac;

	explicit Stab(const Params &pp) : p(pp)
	{
		thr_min.setSlewRate(0.05f);
		thr_max.setSlewRate(0.5f);
		hover.setSlewRate(0.05f);

		if (!PX4_ISFINITE(hte)) { hover.setForcedValue(p.thr_hover); }

		man_tilt_max = math::radians(p.tilt_max_deg);
	}

	float throttle_curve(float in)
	{
		float thrust = 0.f;

		switch (p.curve) {
		case 1: thrust = math::interpolate(in, -1.f, 1.f, thr_min.getState(), p.thr_max); break;

		case 2: thrust = math::interpolateNXY(in, {-1.f, 0.f, 1.f}, {thr_min.getState(), p.thr_hover, p.thr_max}); break;

		default: thrust = math::interpolateNXY(in, {-1.f, 0.f, 1.f}, {thr_min.getState(), hover.getState(), p.thr_max}); break;
		}

		return math::min(thrust, thr_max.getState());
	}

	void generate(const Vector4f &man, const Quatf &q, float dt, float unaided, Quatf &q_d, float &rate, float &thrust)
	{
		const bool arming_gesture = (man(3) < -.9f) && (p.airmode != 2);

		if (arming_gesture) {
			yaw_sp = NAN;
			stick_yaw.resetYawspeed();
		}

		const float yaw = Eulerf(q).psi();
		const float yaw_in = arming_gesture ? 0.f : Sticks::expoDeadzone(man(2), .6f, p.deadzone);
		stick_yaw.generateYawSetpoint(rate, yaw_sp, yaw_in, yaw, dt, unaided);
		roll_f.setParameters(dt, p.tilt_tau);
		pitch_f.setParameters(dt, p.tilt_tau);
		Vector2f v = Vector2f(roll_f.update(man(0) * man_tilt_max), -pitch_f.update(man(1) * man_tilt_max));
		float v_norm = v.norm();

		if (v_norm > man_tilt_max) { v *= man_tilt_max / v_norm; }

		Quatf q_sp_rp = AxisAnglef(v(0), v(1), 0.f);
		const float ysp = PX4_ISFINITE(yaw_sp) ? yaw_sp : yaw;
		const Quatf q_sp_yaw(cosf(ysp / 2.f), 0.f, 0.f, sinf(ysp / 2.f));
		q_d = q_sp_yaw * q_sp_rp;
		thrust = -throttle_curve(man(3));
	}

	void reset(const Quatf &q, float unaided)
	{
		roll_f.reset(0.f);
		pitch_f.reset(0.f);
		yaw_sp = NAN;
		stick_yaw.reset(Eulerf(q).psi(), unaided);
	}

	void heading_reset(const Quatf &dq, bool adapt)
	{
		const float delta_psi = Eulerf(dq).psi();

		if (PX4_ISFINITE(yaw_sp)) { yaw_sp = wrap_pi(yaw_sp + delta_psi); }

		stick_yaw.ekfResetHandler(delta_psi);

		if (adapt) { ac.adaptAttitudeSetpoint(dq); }
	}

	void slews(bool landed, bool spooled, float dt)
	{
		if (landed) { thr_min.update(0.f, dt); } else { thr_min.update(p.manthr_min, dt); }

		if (spooled) { thr_max.update(1.f, dt); } else { thr_max.setForcedValue(0.f); }

		if (PX4_ISFINITE(hte)) { hover.update(hte, dt); }
	}
};

static float uni(std::mt19937 &r, float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(r); }

static Quatf rand_q(std::mt19937 &r)
{
	Quatf q(uni(r, -1, 1), uni(r, -1, 1), uni(r, -1, 1), uni(r, -1, 1));
	q.normalize();
	return q;
}

static float stick(std::mt19937 &r)
{
	const int k = r() % 8;

	if (k == 0) { return 0.f; }

	if (k == 1) { return uni(r, -0.12f, 0.12f); }

	if (k == 2) { return (r() % 2) ? 1.f : -1.f; }

	return uni(r, -1.f, 1.f);
}

static void stab_scenario(unsigned seed, const Params &p, int rows)
{
	std::mt19937 r(seed);
	autoref_params["MPC_MAN_Y_MAX"] = p.y_max;
	autoref_params["MPC_MAN_Y_TAU"] = p.y_tau;
	Stab s(p);
	s.ac.setProportionalGain(Vector3f(6.5f, 6.5f, 2.8f), .4f);
	s.ac.setRateLimit(Vector3f(3.8f, 3.8f, 3.5f));
	s.ac.setRefModelFrequency(25.f);
	s.ac.setAttitudeSetpoint(rand_q(r), 0.f, -1.f);
	fprintf(fp, "S stab %u %.9g %.9g %.9g %.9g %.9g %.9g %d %d %.9g %.9g\n", seed, (double)p.tilt_max_deg,
		(double)p.tilt_tau, (double)p.deadzone, (double)p.thr_hover, (double)p.thr_max, (double)p.manthr_min,
		p.airmode, p.curve, (double)p.y_max, (double)p.y_tau);
	Quatf q = rand_q(r);
	float yaw_stick = 0.f;
	float unaided = 0.1f;

	for (int i = 0; i < rows; i++) {
		Vector4f man(stick(r), stick(r), (r() % 4) ? yaw_stick : stick(r), stick(r));
		yaw_stick = man(2);

		if (r() % 10 == 0) { man(3) = uni(r, -1.f, -0.85f); }

		if (r() % 3 == 0) { q = rand_q(r); }

		const float dt = (r() % 6 == 0) ? uni(r, 0.0002f, 0.02f) : 0.004f;

		if (r() % 40 == 0) { unaided = (r() % 3 == 0) ? NAN : uni(r, -3.2f, 3.2f); }

		else if (PX4_ISFINITE(unaided) && r() % 2) { unaided = wrap_pi(unaided + uni(r, -0.05f, 0.05f)); }

		const int mode = (r() % 15 == 0) ? 1 : 0;
		int hdg = 0;
		Quatf dq;

		if (r() % 25 == 0) {
			hdg = (r() % 2) ? 1 : 2;
			dq = Quatf(AxisAnglef(Vector3f(uni(r, -0.05f, 0.05f), uni(r, -0.05f, 0.05f), uni(r, -1.f, 1.f))));
		}

		const bool landed = r() % 5 == 0;
		const bool spooled = r() % 7 != 0;
		int hte_kind = 0;
		float hte_val = 0.f;

		if (r() % 30 == 0) {
			hte_kind = (r() % 4) ? 1 : 2;
			hte_val = uni(r, 0.f, 1.f);
		}

		fprintf(fp, "R %d %d %d %d %d", mode, hdg, landed ? 1 : 0, spooled ? 1 : 0, hte_kind);

		for (int k = 0; k < 4; k++) { f(man(k)); }

		for (int k = 0; k < 4; k++) { f(q(k)); }

		f(dt);
		f(unaided);

		for (int k = 0; k < 4; k++) { f(dq(k)); }

		f(hte_val);
		const Quatf qr0 = s.ac.getReferenceAttitude();

		for (int k = 0; k < 4; k++) { f(qr0(k)); }

		fprintf(fp, " ;");

		if (hte_kind == 1) { s.hte = math::constrain(hte_val, .05f, .9f); }

		else if (hte_kind == 2) { s.hte = p.thr_hover; }

		Quatf q_d;
		float rate = NAN;
		float thrust = NAN;

		if (mode == 0) { s.generate(man, q, dt, unaided, q_d, rate, thrust); }

		else { s.reset(q, unaided); }

		if (hdg) { s.heading_reset(dq, hdg == 1); }

		s.slews(landed, spooled, dt);

		for (int k = 0; k < 4; k++) { f(q_d(k)); }

		f(rate);
		f(thrust);
		f(s.yaw_sp);
		f(s.thr_min.getState());
		f(s.thr_max.getState());
		f(s.hover.getState());
		const Quatf qr = s.ac.getReferenceAttitude();

		for (int k = 0; k < 4; k++) { f(qr(k)); }

		fprintf(fp, "\n");
	}
}

static void acro_scenario(unsigned seed, int rows)
{
	std::mt19937 r(seed);
	const float rmax[3] = {uni(r, 30, 720), uni(r, 30, 720), uni(r, 30, 720)};
	const float e = uni(r, 0, 1), g = uni(r, 0, 1), ey = uni(r, 0, 1), gy = uni(r, 0, 1);
	const Vector3f acro_rate_max(math::radians(rmax[0]), math::radians(rmax[1]), math::radians(rmax[2]));
	fprintf(fp, "S acro %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n", seed, (double)rmax[0], (double)rmax[1], (double)rmax[2],
		(double)e, (double)g, (double)ey, (double)gy);

	for (int i = 0; i < rows; i++) {
		const Vector4f man(stick(r) * 1.1f, stick(r), stick(r), stick(r));
		fprintf(fp, "R");

		for (int k = 0; k < 4; k++) { f(man(k)); }

		fprintf(fp, " ;");
		const Vector3f man_rate_sp{
			math::superexpo(man(0), e, g),
			math::superexpo(-man(1), e, g),
			math::superexpo(man(2), ey, gy)};
		const Vector3f rates = man_rate_sp.emult(acro_rate_max);
		f(rates(0));
		f(rates(1));
		f(rates(2));
		f(-(man(3) + 1.f) * .5f);
		fprintf(fp, "\n");
	}
}

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: stabref <out.txt> <rows>\n");
		return 2;
	}

	fp = fopen(argv[1], "w");
	const int rows = atoi(argv[2]);
	Params base;
	stab_scenario(1, base, rows);
	Params tau = base;
	tau.tilt_tau = .2f;
	tau.curve = 1;
	tau.tilt_max_deg = 60.f;
	stab_scenario(2, tau, rows);
	Params c2 = base;
	c2.curve = 2;
	c2.airmode = 2;
	c2.deadzone = 0.f;
	c2.y_tau = 0.f;
	stab_scenario(3, c2, rows);
	Params steep = base;
	steep.tilt_max_deg = 89.f;
	steep.y_max = 400.f;
	stab_scenario(4, steep, rows);

	for (unsigned s = 0; s < 4; s++) { acro_scenario(10 + s, rows); }

	fclose(fp);
	return 0;
}
