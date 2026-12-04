// fwctl: drives PX4's RateControl, GainCompression, WheelController and the fixed-wing rate and attitude module
// glue (FixedwingRateControl::Run, FixedwingAttitudeControl::Run: the same statements with the uORB polling taken out)
// and records their inputs and outputs. `fwctl gen <dir> <rows>` writes frate, fatt and the fixed quaternion.
// Rows use fwref's format (`=` repeats the previous row's value).
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <lib/rate_control/rate_control.hpp>
#include <lib/rate_control/gain_compression.hpp>
#include <lib/mathlib/mathlib.h>
#include <lib/mathlib/math/filter/AlphaFilter.hpp>
#include <lib/atmosphere/atmosphere.h>
#include <modules/fw_att_control/fw_wheel_controller.h>

using namespace matrix;
using math::radians;
using math::interpolate;

static constexpr float kOneG = 9.80665f;

static std::mt19937 rng(777);
static float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static bool coin(float p) { return uni(0.f, 1.f) < p; }
static int pick(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng); }

static void put(FILE *f, float x)
{
	if (std::isnan(x)) { fputs(" nan", f); }

	else if (std::isinf(x)) { fputs(x > 0 ? " inf" : " -inf", f); }

	else { fprintf(f, " %.9g", (double)x); }
}

static void puti(FILE *f, long long x) { fprintf(f, " %lld", x); }

struct Row {
	struct Item { std::string name; char kind; float f; long long i; };
	std::vector<Item> in, out;
	static std::vector<Item> prev;
	void f(const char *n, float v) { in.push_back({n, 'f', v, 0}); }
	void i(const char *n, long long v) { in.push_back({n, 'i', 0.f, v}); }
	void of(const char *n, float v) { out.push_back({n, 'f', v, 0}); }
	void oi(const char *n, long long v) { out.push_back({n, 'i', 0.f, v}); }

	static bool same(const Item &a, const Item &b)
	{
		if (a.kind != b.kind) { return false; }

		if (a.kind == 'i') { return a.i == b.i; }

		return memcmp(&a.f, &b.f, sizeof(a.f)) == 0;
	}

	void write(FILE *fp, bool header)
	{
		if (header) {
			fputs("H", fp);

			for (auto &x : in) { fprintf(fp, " %s:%c", x.name.c_str(), x.kind); }

			fputs(" ;", fp);

			for (auto &x : out) { fprintf(fp, " %s:%c", x.name.c_str(), x.kind); }

			fputc('\n', fp);
			prev.clear();
		}

		std::vector<Item> all = in;
		all.insert(all.end(), out.begin(), out.end());
		fputs("R", fp);
		size_t run = 0;

		for (size_t k = 0; k <= all.size(); k++) {
			const bool repeat = k < all.size() && k != in.size() && k < prev.size() && same(prev[k], all[k]);

			if (repeat) { run++; continue; }

			if (run == 1) { fputs(" =", fp); }

			else if (run > 1) { fprintf(fp, " =%zu", run); }

			run = 0;

			if (k == all.size()) { break; }

			if (k == in.size()) { fputs(" ;", fp); }

			if (k < prev.size() && same(prev[k], all[k])) { run = 1; continue; }

			const Item &x = all[k];
			x.kind == 'f' ? put(fp, x.f) : puti(fp, x.i);
		}

		fputc('\n', fp);
		prev = all;
		in.clear();
		out.clear();
	}
};

std::vector<Row::Item> Row::prev;

// ---- rate control -------------------------------------------------------------------------------------------

struct RateSim {
	RateControl rate_control;
	GainCompression gc[3];
	Vector3f gains{1.f, 1.f, 1.f};
	bool gc_enabled{false};
	AlphaFilter<float> airspeed_filter{1.f};
	float airspeed_scaling{1.f};
	float battery_scale{1.f};

	void gc_reset()
	{
		for (int i = 0; i < 3; i++) { gc[i].reset(); }

		gains.setOne();
	}

	void gc_update(const Vector3f &input, float dt)
	{
		if (!gc_enabled) {
			gc_reset();
			return;
		}

		const float sample_freq = 1.f / math::constrain(dt, 0.125e-3f, 100e-3f);

		for (int i = 0; i < 3; i++) {
			gc[i].setLpfCutoffFrequency(sample_freq, 5.f);
			gc[i].setHpfCutoffFrequency(sample_freq, 2.f * 5.f);
			gains(i) = gc[i].update(input(i), dt);
		}
	}
};

struct RateParams {
	float p[3], i[3], d[3], imax[3], ff[3], trim[3], dtrim_min[3], dtrim_max[3];
	float airspd_trim, airspd_min, airspd_max, airspd_stall, rll_to_yaw, gc_min;
	int use_airspd, scale_en, gc_en, bat_en;
};

struct RateFlags {
	int tailsitter, vtol_hover, landed, in_fw, rates_en, att_en, manual, locked, reset_in, upd0, upd1, diff[3], acro_yaw;
};

static const char *kAxis[3] = {"r", "p", "y"};

static void rate_params_record(Row &row, const RateParams &q)
{
	for (int a = 0; a < 3; a++) { row.f((std::string("p_") + kAxis[a]).c_str(), q.p[a]); }

	for (int a = 0; a < 3; a++) { row.f((std::string("i_") + kAxis[a]).c_str(), q.i[a]); }

	for (int a = 0; a < 3; a++) { row.f((std::string("d_") + kAxis[a]).c_str(), q.d[a]); }

	for (int a = 0; a < 3; a++) { row.f((std::string("imax_") + kAxis[a]).c_str(), q.imax[a]); }

	for (int a = 0; a < 3; a++) { row.f((std::string("ff_") + kAxis[a]).c_str(), q.ff[a]); }

	for (int a = 0; a < 3; a++) { row.f((std::string("trim_") + kAxis[a]).c_str(), q.trim[a]); }

	for (int a = 0; a < 3; a++) { row.f((std::string("dtmin_") + kAxis[a]).c_str(), q.dtrim_min[a]); }

	for (int a = 0; a < 3; a++) { row.f((std::string("dtmax_") + kAxis[a]).c_str(), q.dtrim_max[a]); }

	row.f("asp_trim", q.airspd_trim);
	row.f("asp_min", q.airspd_min);
	row.f("asp_max", q.airspd_max);
	row.f("asp_stall", q.airspd_stall);
	row.f("rll_to_yaw", q.rll_to_yaw);
	row.f("gc_min", q.gc_min);
	row.i("use_airspd", q.use_airspd);
	row.i("scale_en", q.scale_en);
	row.i("gc_en", q.gc_en);
	row.i("bat_en", q.bat_en);
}

static void rate_flags_record(Row &row, const RateFlags &g)
{
	row.i("tailsitter", g.tailsitter);
	row.i("vtol_hover", g.vtol_hover);
	row.i("landed", g.landed);
	row.i("in_fw", g.in_fw);
	row.i("rates_en", g.rates_en);
	row.i("att_en", g.att_en);
	row.i("manual", g.manual);
	row.i("locked", g.locked);
	row.i("reset_in", g.reset_in);
	row.i("upd0", g.upd0);
	row.i("upd1", g.upd1);

	for (int a = 0; a < 3; a++) { row.i((std::string("diff_") + kAxis[a]).c_str(), g.diff[a]); }

	row.i("acro_yaw", g.acro_yaw);
}

// One FixedwingRateControl::Run cycle from "rates enabled" on, with the module's statements in order.
struct RateOut {
	Vector3f torque, control, integ;
	float thrust, airspeed, scaling;
	Vector3f gains;
};

static RateOut rate_cycle(RateSim &s, const RateParams &q, const RateFlags &g, const Vector3f &rates_in,
			  const Vector3f &accel_in, const float rates_sp_in[3], float thrust_in, float dt, float cas,
			  float battery, const float unalloc0[3], const float unalloc1[3], float acro_yaw_in,
			  const Vector3f &torque_in)
{
	RateOut out{};
	Vector3f vehicle_torque = torque_in;
	float vehicle_thrust = thrust_in;
	float airspeed_used = NAN;

	s.rate_control.setPidGains(Vector3f(q.p[0], q.p[1], q.p[2]), Vector3f(q.i[0], q.i[1], q.i[2]),
				   Vector3f(q.d[0], q.d[1], q.d[2]));
	s.rate_control.setIntegratorLimit(Vector3f(q.imax[0], q.imax[1], q.imax[2]));
	s.gc_enabled = q.gc_en;

	for (int a = 0; a < 3; a++) { s.gc[a].setCompressionGainMin(q.gc_min); }

	Vector3f rates = rates_in;
	Vector3f angular_accel = accel_in;

	if (g.tailsitter) {
		rates = Vector3f(-rates_in(2), rates_in(1), rates_in(0));
		angular_accel = Vector3f(-accel_in(2), accel_in(1), accel_in(0));
	}

	if (g.rates_en) {
		// get_airspeed_and_update_scaling
		float airspeed = q.airspd_trim;

		if (q.use_airspd && std::isfinite(cas)) {
			airspeed = math::max(0.5f, cas);

			if (dt > 1.f) {
				s.airspeed_filter.reset(airspeed);

			} else {
				airspeed = s.airspeed_filter.update(airspeed, dt);
			}

		} else {
			if (g.vtol_hover) { airspeed = q.airspd_stall; }
		}

		if (q.scale_en) {
			const float min_airspeed = math::max(q.airspd_stall, 0.1f);
			const float airspeed_constrained = math::max(airspeed, min_airspeed);
			s.airspeed_scaling = q.airspd_trim / airspeed_constrained;

			if (g.landed) { s.airspeed_scaling = math::min(s.airspeed_scaling, 1.f); }

		} else {
			s.airspeed_scaling = 1.0f;
		}

		airspeed_used = airspeed;

		if (g.reset_in) { s.rate_control.resetIntegral(); }

		const bool control_surfaces_locked = g.locked;

		if (g.landed || !g.in_fw || control_surfaces_locked) {
			s.gc_reset();
			s.rate_control.resetIntegral();
		}

		Vector3<bool> diffthr_enabled(g.diff[0], g.diff[1], g.diff[2]);

		if (g.tailsitter) { diffthr_enabled.swapRows(0, 2); }

		if (g.upd0) {
			for (size_t i = 0; i < 3; i++) {
				if (diffthr_enabled(i)) {
					s.rate_control.setPositiveSaturationFlag(i, unalloc0[i] > FLT_EPSILON);
					s.rate_control.setNegativeSaturationFlag(i, unalloc0[i] < -FLT_EPSILON);
				}
			}
		}

		if (g.upd1) {
			for (size_t i = 0; i < 3; i++) {
				if (!diffthr_enabled(i)) {
					s.rate_control.setPositiveSaturationFlag(i, unalloc1[i] > FLT_EPSILON);
					s.rate_control.setNegativeSaturationFlag(i, unalloc1[i] < -FLT_EPSILON);
				}
			}
		}

		Vector3f trim(q.trim[0], q.trim[1], q.trim[2]);
		trim *= s.airspeed_scaling * s.airspeed_scaling;

		if (airspeed < q.airspd_trim) {
			trim(0) += interpolate(airspeed, q.airspd_min, q.airspd_trim, q.dtrim_min[0], 0.0f);
			trim(1) += interpolate(airspeed, q.airspd_min, q.airspd_trim, q.dtrim_min[1], 0.0f);
			trim(2) += interpolate(airspeed, q.airspd_min, q.airspd_trim, q.dtrim_min[2], 0.0f);

		} else {
			trim(0) += interpolate(airspeed, q.airspd_trim, q.airspd_max, 0.0f, q.dtrim_max[0]);
			trim(1) += interpolate(airspeed, q.airspd_trim, q.airspd_max, 0.0f, q.dtrim_max[1]);
			trim(2) += interpolate(airspeed, q.airspd_trim, q.airspd_max, 0.0f, q.dtrim_max[2]);
		}

		Vector3f body_rates_setpoint = Vector3f(rates_sp_in[0], rates_sp_in[1], rates_sp_in[2]);

		if (g.tailsitter) { body_rates_setpoint = Vector3f(-rates_sp_in[2], rates_sp_in[1], rates_sp_in[0]); }

		const Vector3f gain_ff(q.ff[0], q.ff[1], q.ff[2]);
		Vector3f scaled_gain_ff;

		for (int i = 0; i < 3; i++) {
			scaled_gain_ff(i) = (gain_ff(i) >= 0.f) ? gain_ff(i) / s.airspeed_scaling : gain_ff(i);
		}

		s.rate_control.setFeedForwardGain(scaled_gain_ff);

		const Vector3f angular_acceleration_setpoint = s.rate_control.update(rates, body_rates_setpoint, angular_accel, dt,
				g.landed);

		Vector3f control_u = s.gains.emult(angular_acceleration_setpoint * s.airspeed_scaling * s.airspeed_scaling);

		s.gc_update(control_u, dt);

		if (!g.att_en && g.manual && !g.acro_yaw) {
			control_u(2) = acro_yaw_in;
			s.rate_control.resetIntegral(2);
		}

		out.control = control_u;

		if (control_u.isAllFinite()) {
			{ float t3[3]; matrix::constrain(control_u + trim, -1.f, 1.f).copyTo(t3); vehicle_torque = Vector3f(t3); }

		} else {
			s.rate_control.resetIntegral();
			vehicle_torque = trim;
		}

		float thrust_setpoint = thrust_in;

		if (PX4_ISFINITE(thrust_setpoint)) {
			if (q.bat_en) { thrust_setpoint *= battery; }

		} else {
			thrust_setpoint = NAN;
		}

		vehicle_thrust = thrust_setpoint;

	} else {
		s.gc_reset();
		s.rate_control.resetIntegral();
	}

	vehicle_torque(2) = math::constrain(vehicle_torque(2) + q.rll_to_yaw * vehicle_torque(0), -1.f, 1.f);

	if (g.tailsitter) {
		const float helper = vehicle_torque(0);
		vehicle_torque(0) = vehicle_torque(2);
		vehicle_torque(2) = -helper;
	}

	rate_ctrl_status_s st{};
	s.rate_control.getRateControlStatus(st);
	out.torque = vehicle_torque;
	out.thrust = vehicle_thrust;
	out.airspeed = airspeed_used;
	out.scaling = s.airspeed_scaling;
	out.integ = Vector3f(st.rollspeed_integ, st.pitchspeed_integ, st.yawspeed_integ);
	out.gains = s.gains;
	return out;
}

static float rate_noise(float scale) { return uni(-scale, scale); }

static void gen_rate(FILE *fp, int rows, int variant)
{
	RateSim sim;
	RateParams q{};
	RateFlags g{};
	static const char *names[] = {"cessna", "gain_compression", "vtol_tailsitter", "chaos"};
	fprintf(fp, "S frate %s\n", names[variant]);
	float rates[3] = {0, 0, 0};
	float sp[3] = {0, 0, 0};
	bool first = true;
	float battery = 1.f;

	auto draw_params = [&]() {
		const float s = variant == 3 ? uni(0.3f, 3.f) : uni(0.8f, 1.25f);
		const float pg[3] = {0.05f * s, 0.08f * s, 0.05f * s};

		for (int a = 0; a < 3; a++) {
			q.p[a] = pg[a];
			q.i[a] = pg[a] * uni(0.1f, 3.f);
			q.d[a] = coin(0.3f) ? 0.f : pg[a] * uni(0.f, 0.05f);
			q.imax[a] = uni(0.1f, 0.6f);
			q.ff[a] = coin(0.2f) ? -uni(0.f, 0.5f) : uni(0.2f, 0.9f) * s;
			q.trim[a] = uni(-0.1f, 0.1f);
			q.dtrim_min[a] = uni(-0.1f, 0.1f);
			q.dtrim_max[a] = uni(-0.1f, 0.1f);
		}

		q.airspd_trim = uni(12.f, 20.f);
		q.airspd_min = q.airspd_trim - uni(2.f, 6.f);
		q.airspd_max = q.airspd_trim + uni(3.f, 10.f);
		q.airspd_stall = q.airspd_min - uni(0.f, 3.f);
		q.rll_to_yaw = coin(0.5f) ? 0.f : uni(0.f, 0.4f);
		q.gc_min = uni(0.1f, 0.6f);
		q.use_airspd = coin(0.9f);
		q.scale_en = coin(0.9f);
		q.gc_en = variant == 1 ? 1 : (variant == 3 ? coin(0.5f) : 0);
		q.bat_en = variant == 3 ? coin(0.5f) : 0;

		if (variant == 3 && coin(0.1f)) { q.airspd_min = q.airspd_trim; }
	};

	auto draw_flags = [&]() {
		g.tailsitter = variant == 2 ? 1 : (variant == 3 ? coin(0.3f) : 0);
		g.vtol_hover = variant == 2 ? coin(0.3f) : (variant == 3 ? coin(0.2f) : 0);
		g.landed = coin(0.05f);
		g.in_fw = coin(0.95f);
		g.rates_en = coin(0.95f);
		g.att_en = coin(0.9f);
		g.manual = coin(0.2f);
		g.locked = coin(0.03f);
		g.reset_in = coin(0.03f);
		g.upd0 = coin(0.4f);
		g.upd1 = coin(0.6f);

		for (int a = 0; a < 3; a++) { g.diff[a] = variant >= 2 ? coin(0.4f) : 0; }

		g.acro_yaw = coin(0.5f);
	};

	draw_params();
	draw_flags();

	for (int r = 0; r < rows; r++) {
		if (coin(0.01f)) { draw_params(); }

		if (coin(0.05f)) { draw_flags(); }

		float dt = coin(0.7f) ? uni(0.0025f, 0.0075f) : uni(0.002f, 0.04f);

		if (coin(0.01f)) { dt = uni(1.01f, 3.f); }

		const float mag = coin(0.1f) ? 5.f : 1.f;

		for (int a = 0; a < 3; a++) {
			rates[a] = math::constrain(rates[a] * 0.9f + rate_noise(0.15f * mag), -3.f, 3.f);

			if (coin(0.05f)) { sp[a] = coin(0.2f) ? 0.f : uni(-1.f, 1.f) * mag; }
		}

		float accel[3];

		for (int a = 0; a < 3; a++) { accel[a] = uni(-20.f, 20.f); }

		float thrust = coin(0.05f) ? NAN : uni(0.f, 1.f);
		float cas = coin(0.1f) ? NAN : uni(0.f, q.airspd_max + 5.f);

		if (coin(0.02f)) { cas = uni(-1.f, 0.4f); }

		if (coin(0.05f)) { battery = uni(0.5f, 1.2f); }

		float un0[3], un1[3];

		for (int a = 0; a < 3; a++) {
			un0[a] = coin(0.5f) ? 0.f : uni(-0.2f, 0.2f);
			un1[a] = coin(0.5f) ? 0.f : uni(-0.2f, 0.2f);
		}

		float rr[3] = {rates[0], rates[1], rates[2]};
		float sp_use[3] = {sp[0], sp[1], sp[2]};

		if (variant == 3 && coin(0.03f)) { rr[pick(3)] = NAN; }

		if (variant == 3 && coin(0.03f)) { sp_use[pick(3)] = coin(0.5f) ? NAN : INFINITY; }

		const float acro_yaw = uni(-1.f, 1.f);
		const Vector3f torque_in(uni(-1.f, 1.f), uni(-1.f, 1.f), uni(-1.f, 1.f));

		Row row;
		rate_params_record(row, q);
		rate_flags_record(row, g);

		for (int a = 0; a < 3; a++) { row.f((std::string("rate_") + kAxis[a]).c_str(), rr[a]); }

		for (int a = 0; a < 3; a++) { row.f((std::string("accel_") + kAxis[a]).c_str(), accel[a]); }

		for (int a = 0; a < 3; a++) { row.f((std::string("sp_") + kAxis[a]).c_str(), sp_use[a]); }

		row.f("thrust", thrust);
		row.f("dt", dt);
		row.f("cas", cas);
		row.f("battery", battery);

		for (int a = 0; a < 3; a++) { row.f((std::string("un0_") + kAxis[a]).c_str(), un0[a]); }

		for (int a = 0; a < 3; a++) { row.f((std::string("un1_") + kAxis[a]).c_str(), un1[a]); }

		row.f("acro_yaw_in", acro_yaw);

		for (int a = 0; a < 3; a++) { row.f((std::string("tq_in_") + kAxis[a]).c_str(), torque_in(a)); }

		const RateOut o = rate_cycle(sim, q, g, Vector3f(rr[0], rr[1], rr[2]), Vector3f(accel[0], accel[1], accel[2]), sp_use,
					     thrust, dt, cas, battery, un0, un1, acro_yaw, torque_in);

		for (int a = 0; a < 3; a++) { row.of((std::string("torque_") + kAxis[a]).c_str(), o.torque(a)); }

		row.of("thrust_out", o.thrust);
		row.of("airspeed", o.airspeed);
		row.of("scaling", o.scaling);

		for (int a = 0; a < 3; a++) { row.of((std::string("integ_") + kAxis[a]).c_str(), o.integ(a)); }

		for (int a = 0; a < 3; a++) { row.of((std::string("gain_") + kAxis[a]).c_str(), o.gains(a)); }

		for (int a = 0; a < 3; a++) { row.of((std::string("control_") + kAxis[a]).c_str(), o.control(a)); }

		row.write(fp, first);
		first = false;
	}
}

// ---- attitude control ---------------------------------------------------------------------------------------

static inline Vector3f computeAttitudeError(const Quatf &q_current, const Quatf &q_sp)
{
	const float yaw_offset = -2.f * (q_current(0) * q_sp(3) - q_current(1) * q_sp(2) + q_current(2) * q_sp(1) - q_current(3) *
					 q_sp(0)) /
				 (q_current(0) * q_sp(0) - q_current(1) * q_sp(1) - q_current(2) * q_sp(2) + q_current(3) * q_sp(3));

	const Quatf q_yaw_offset = Quatf(1.f, 0.f, 0.f, yaw_offset / 2.f).normalized();
	const Quatf q_err = (q_current.inversed() * q_yaw_offset * q_sp).canonical();
	return 2.f * q_err.imag();
}

static const Quatf kQMcToFw{Eulerf{0.f, -M_PI_2_F, 0.f}};

struct AttParams {
	float asp_stall, asp_trim, asp_max, r_tc, p_tc, r_rmax, p_rmax_neg, p_rmax_pos, y_rmax, man_yr_max;
	float wr_p, wr_i, wr_ff, wr_imax, w_rmax;
	int use_airspd;
};

struct AttFlags {
	int rates_en, att_en, in_fw, landed, manual, autotune, tailsitter, vtol_hover, wheel_on;
};

struct AttSim {
	WheelController wheel{};
	float groundspeed{0.f};
	float steering_yaw_sp{NAN};
	float air_density{atmosphere::kAirDensitySeaLevelStandardAtmos};
	Vector3f rates_sp{};
	bool reset_integral{false};
	Quatf q_sp{};
};

struct AttOut {
	Vector3f rates_sp, att_err;
	float wheel_u, v, yaw;
	bool published;
};

static AttOut att_cycle(AttSim &s, const AttParams &q, const AttFlags &g, const Quatf &att_q, const Quatf &q_sp_in,
			float cas, float rho_in, float man_yaw, const Vector3f &autotune, float runway_yaw, float nudge,
			float gs_in, float body_yaw_rate, float dt)
{
	AttOut o{};
	const Vector3f proportional_gain(1.0f / math::max(0.01f, q.r_tc), 1.0f / math::max(0.01f, q.p_tc), 1.0f);

	s.wheel.set_k_p(q.wr_p);
	s.wheel.set_k_i(q.wr_i);
	s.wheel.set_k_ff(q.wr_ff);
	s.wheel.set_integrator_max(q.wr_imax);
	s.wheel.set_max_rate(radians(q.w_rmax));
	s.wheel.set_time_constant(0.1f);

	const Quatf q_current = g.tailsitter ? Quatf(att_q) * kQMcToFw.inversed() : Quatf(att_q);
	const matrix::Eulerf euler_angles(q_current);
	o.yaw = euler_angles.psi();

	if (g.rates_en) {
		if (g.landed || !g.in_fw) {
			s.reset_integral = true;
			s.wheel.reset_integrator();

		} else {
			s.reset_integral = false;
		}

		if (g.att_en && g.in_fw) {
			const Quatf q_sp(q_sp_in);

			if (q_sp.isAllFinite()) {
				const Vector3f att_err = computeAttitudeError(q_current, q_sp);
				o.att_err = att_err;

				Vector3f body_rates_setpoint;
				body_rates_setpoint = proportional_gain.emult(att_err);

				// get_true_airspeed_constrained
				float airspeed = q.asp_trim;

				if (q.use_airspd && PX4_ISFINITE(cas)) {
					airspeed = math::max(0.5f, cas);

				} else {
					if (g.vtol_hover) { airspeed = q.asp_stall; }
				}

				if (PX4_ISFINITE(rho_in) && (rho_in > FLT_EPSILON)) { s.air_density = rho_in; }

				const float tas = math::constrain(airspeed, q.asp_stall, q.asp_max) *
						  sqrtf(atmosphere::kAirDensitySeaLevelStandardAtmos / s.air_density);

				const float V = math::max(tas, 0.1f);
				o.v = V;
				const float q1 = 2.f * (q_current(0) * q_current(1) + q_current(2) * q_current(3));
				const float yawrate_ff = kOneG * q1 / V;
				const float pitchrate_ff = q1 * yawrate_ff / (1.f - 2.f * q_current(1) * q_current(1) - 2.f * q_current(2) * q_current(2));

				const float cos_tilt = 1.f - 2.f * (q_current(1) * q_current(1) + q_current(2) * q_current(2));
				const float tilt = acosf(math::constrain((cos_tilt), -1.f, 1.f));
				const float ff_scale = math::interpolate(tilt, radians(70.f), radians(75.f), 1.f, 0.f);

				body_rates_setpoint(1) += ff_scale * pitchrate_ff;
				body_rates_setpoint(2) += ff_scale * yawrate_ff;

				body_rates_setpoint(0) = math::constrain(body_rates_setpoint(0), -radians(q.r_rmax), radians(q.r_rmax));
				body_rates_setpoint(1) = math::constrain(body_rates_setpoint(1), -radians(q.p_rmax_neg), radians(q.p_rmax_pos));
				body_rates_setpoint(2) = math::constrain(body_rates_setpoint(2), -radians(q.y_rmax), radians(q.y_rmax));

				if (g.autotune) { body_rates_setpoint += autotune; }

				if (g.manual) {
					body_rates_setpoint(2) += math::constrain(man_yaw * radians(q.man_yr_max), -radians(q.y_rmax), radians(q.y_rmax));
				}

				if (g.tailsitter) { body_rates_setpoint = kQMcToFw.rotateVectorInverse(body_rates_setpoint); }

				s.rates_sp = body_rates_setpoint;
				o.published = true;
			}
		}
	}

	o.rates_sp = s.rates_sp;

	float wheel_u = 0.f;

	if (g.wheel_on) {
		if (PX4_ISFINITE(gs_in)) { s.groundspeed = gs_in; }

		float groundspeed_scale = 1.f;
		float gspd_scaling_trim = q.asp_stall;

		if (s.groundspeed > gspd_scaling_trim) { groundspeed_scale = gspd_scaling_trim / s.groundspeed; }

		if (PX4_ISFINITE(runway_yaw)) {
			s.steering_yaw_sp = runway_yaw;

		} else if (!PX4_ISFINITE(s.steering_yaw_sp)) {
			s.steering_yaw_sp = euler_angles.psi();
		}

		s.wheel.control_attitude(s.steering_yaw_sp, euler_angles.psi());
		const float out = s.wheel.control_bodyrate(dt, body_yaw_rate, s.groundspeed, groundspeed_scale);
		wheel_u = out + nudge;

	} else {
		s.wheel.reset_integrator();
		s.steering_yaw_sp = NAN;
		wheel_u = man_yaw;
	}

	o.wheel_u = PX4_ISFINITE(wheel_u) ? wheel_u : 0.f;
	return o;
}

static Quatf random_attitude(float roll_max, float pitch_max)
{
	const double r = uni(-roll_max, roll_max);
	const double p = uni(-pitch_max, pitch_max);
	const double y = uni(-3.14f, 3.14f);
	const double cr = cos(r / 2), sr = sin(r / 2), cp = cos(p / 2), sp = sin(p / 2), cy = cos(y / 2), sy = sin(y / 2);
	Quatf q((float)(cr * cp * cy + sr * sp * sy), (float)(sr * cp * cy - cr * sp * sy),
		(float)(cr * sp * cy + sr * cp * sy), (float)(cr * cp * sy - sr * sp * cy));
	return q.normalized();
}

static void gen_att(FILE *fp, int rows, int variant)
{
	AttSim sim;
	AttParams q{};
	AttFlags g{};
	static const char *names[] = {"cruise", "aggressive", "tailsitter", "chaos"};
	fprintf(fp, "S fatt %s\n", names[variant]);
	bool first = true;
	Quatf att = random_attitude(0.3f, 0.2f);
	Quatf sp = att;
	float groundspeed = 0.f;
	float rho = 1.225f;

	auto draw_params = [&]() {
		q.asp_trim = uni(12.f, 20.f);
		q.asp_stall = q.asp_trim - uni(4.f, 9.f);
		q.asp_max = q.asp_trim + uni(3.f, 10.f);
		q.r_tc = uni(0.2f, 1.2f);
		q.p_tc = uni(0.2f, 1.2f);

		if (variant == 3 && coin(0.1f)) { q.r_tc = uni(-1.f, 0.01f); }

		q.r_rmax = uni(30.f, 90.f);
		q.p_rmax_neg = uni(30.f, 90.f);
		q.p_rmax_pos = uni(30.f, 90.f);
		q.y_rmax = uni(30.f, 90.f);
		q.man_yr_max = uni(10.f, 60.f);
		q.wr_p = uni(0.f, 1.f);
		q.wr_i = coin(0.5f) ? 0.f : uni(0.f, 0.5f);
		q.wr_ff = uni(0.f, 1.f);
		q.wr_imax = uni(0.1f, 1.f);
		q.w_rmax = coin(0.1f) ? 0.f : uni(10.f, 90.f);
		q.use_airspd = coin(0.9f);
	};

	auto draw_flags = [&]() {
		g.rates_en = coin(0.95f);
		g.att_en = coin(0.95f);
		g.in_fw = coin(0.95f);
		g.landed = coin(0.05f);
		g.manual = coin(0.2f);
		g.autotune = variant == 3 ? coin(0.2f) : 0;
		g.tailsitter = variant == 2 ? 1 : (variant == 3 ? coin(0.3f) : 0);
		g.vtol_hover = variant >= 2 ? coin(0.3f) : 0;
		g.wheel_on = coin(0.3f);
	};

	draw_params();
	draw_flags();

	for (int r = 0; r < rows; r++) {
		if (coin(0.01f)) { draw_params(); }

		if (coin(0.05f)) { draw_flags(); }

		const float rm = variant == 1 ? 1.4f : (variant == 3 ? 3.14f : 0.6f);
		const float pm = variant == 1 ? 1.0f : (variant == 3 ? 1.55f : 0.4f);

		if (coin(0.3f)) { att = random_attitude(rm, pm); }

		else {
			// small rotation of the previous attitude
			att = random_attitude(rm, pm);
		}

		if (coin(0.5f)) { sp = random_attitude(rm, pm); }

		Quatf sp_use = sp;

		if (variant == 3 && coin(0.03f)) { sp_use(pick(4)) = NAN; }

		if (variant == 3 && coin(0.03f)) { sp_use = Quatf(0.f, 0.f, 0.f, 0.f); }

		if (variant == 3 && coin(0.05f)) { sp_use = Quatf(att(0), att(1), att(2), att(3)); }

		if (variant == 3 && coin(0.03f)) { sp_use = Quatf(att(0), -att(1), -att(2), -att(3)); }

		float cas = coin(0.1f) ? NAN : uni(0.f, q.asp_max + 5.f);

		if (coin(0.02f)) { cas = uni(-1.f, 0.4f); }

		const float rho_in = coin(0.1f) ? NAN : (coin(0.05f) ? uni(-1.f, 0.f) : uni(0.9f, 1.3f));
		const float man_yaw = uni(-1.f, 1.f);
		const Vector3f autotune(uni(-0.3f, 0.3f), uni(-0.3f, 0.3f), uni(-0.3f, 0.3f));
		float runway_yaw = coin(0.3f) ? NAN : uni(-3.14f, 3.14f);
		const float nudge = coin(0.5f) ? 0.f : uni(-0.3f, 0.3f);
		float gs_in = coin(0.4f) ? NAN : uni(0.f, 25.f);
		(void)groundspeed;
		(void)rho;
		const float body_yaw_rate = coin(0.02f) ? NAN : uni(-1.f, 1.f);
		const float dt = uni(0.002f, 0.04f);

		Row row;
		row.f("asp_stall", q.asp_stall);
		row.f("asp_trim", q.asp_trim);
		row.f("asp_max", q.asp_max);
		row.f("r_tc", q.r_tc);
		row.f("p_tc", q.p_tc);
		row.f("r_rmax", q.r_rmax);
		row.f("p_rmax_neg", q.p_rmax_neg);
		row.f("p_rmax_pos", q.p_rmax_pos);
		row.f("y_rmax", q.y_rmax);
		row.f("man_yr_max", q.man_yr_max);
		row.f("wr_p", q.wr_p);
		row.f("wr_i", q.wr_i);
		row.f("wr_ff", q.wr_ff);
		row.f("wr_imax", q.wr_imax);
		row.f("w_rmax", q.w_rmax);
		row.i("use_airspd", q.use_airspd);
		row.i("rates_en", g.rates_en);
		row.i("att_en", g.att_en);
		row.i("in_fw", g.in_fw);
		row.i("landed", g.landed);
		row.i("manual", g.manual);
		row.i("autotune", g.autotune);
		row.i("tailsitter", g.tailsitter);
		row.i("vtol_hover", g.vtol_hover);
		row.i("wheel_on", g.wheel_on);

		for (int k = 0; k < 4; k++) { row.f((std::string("q") + std::to_string(k)).c_str(), att(k)); }

		for (int k = 0; k < 4; k++) { row.f((std::string("qsp") + std::to_string(k)).c_str(), sp_use(k)); }

		row.f("cas", cas);
		row.f("rho", rho_in);
		row.f("man_yaw", man_yaw);

		for (int k = 0; k < 3; k++) { row.f((std::string("at") + std::to_string(k)).c_str(), autotune(k)); }

		row.f("runway_yaw", runway_yaw);
		row.f("nudge", nudge);
		row.f("gs", gs_in);
		row.f("body_yaw_rate", body_yaw_rate);
		row.f("dt", dt);
		row.f("qmc0", kQMcToFw(0));
		row.f("qmc1", kQMcToFw(1));
		row.f("qmc2", kQMcToFw(2));
		row.f("qmc3", kQMcToFw(3));

		const AttOut o = att_cycle(sim, q, g, att, sp_use, cas, rho_in, man_yaw, autotune, runway_yaw, nudge, gs_in,
					   body_yaw_rate, dt);

		for (int k = 0; k < 3; k++) { row.of((std::string("rsp") + std::to_string(k)).c_str(), o.rates_sp(k)); }

		row.of("wheel_u", o.wheel_u);

		for (int k = 0; k < 3; k++) { row.of((std::string("err") + std::to_string(k)).c_str(), o.att_err(k)); }

		row.of("v", o.v);
		row.of("yaw", o.yaw);
		row.oi("published", o.published);
		row.oi("reset_integral", sim.reset_integral);
		row.write(fp, first);
		first = false;
	}
}

int main(int argc, char *argv[])
{
	if (argc >= 4 && !strcmp(argv[1], "gen")) {
		const std::string dir = argv[2];
		const int rows = atoi(argv[3]);
		FILE *fr = fopen((dir + "/frate.txt").c_str(), "w");
		FILE *fa = fopen((dir + "/fatt.txt").c_str(), "w");

		if (!fr || !fa) { fprintf(stderr, "cannot write into %s\n", dir.c_str()); return 1; }

		for (int v = 0; v < 4; v++) { gen_rate(fr, rows, v); }

		for (int v = 0; v < 4; v++) { gen_att(fa, rows, v); }

		fclose(fr);
		fclose(fa);
		return 0;
	}

	fprintf(stderr, "usage: fwctl gen <dir> <rows>\n");
	return 2;
}
