// fwref: drives PX4's own TECS, NPFG (DirectionalGuidance, CourseToAirspeedRefMapper, AirspeedDirectionController)
// and fixed-wing PerformanceModel and records their inputs and outputs (`=` repeats the previous row's value):
// `fwref gen <dir> <scale>` writes tecs, tecs_parts, npfg and perf plus the bench inputs; `fwref fixture <dir>` writes
// the small set the tests use; `fwref bench <dir> <iterations>` times TECS and NPFG on the bench inputs.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <lib/tecs/TECS.hpp>
#include <lib/npfg/DirectionalGuidance.hpp>
#include <lib/npfg/CourseToAirspeedRefMapper.hpp>
#include <lib/npfg/AirspeedDirectionController.hpp>
#include <lib/fw_performance_model/PerformanceModel.hpp>

extern uint64_t fwref_now;
extern std::map<std::string, float> fwref_params;
float fwref_param(const char *name);

using matrix::Vector2f;

static std::mt19937 rng(12345);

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

// A recorded row: named inputs and outputs; the first row of a scenario also writes the names.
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

static void cessna_params()
{
	fwref_params.clear();
	fwref_params["NPFG_PERIOD"] = 12.f;
	fwref_params["FW_PSP_OFF"] = 0.f;
	fwref_params["FW_P_LIM_MIN"] = -15.f;
	fwref_params["FW_T_CLMB_MAX"] = 5.f;
	fwref_params["FW_T_SINK_MAX"] = 3.5f;
	fwref_params["FW_T_SINK_MIN"] = 3.f;
}

static const char *kPerfParams[] = {"FW_AIRSPD_MAX", "FW_AIRSPD_MIN", "FW_AIRSPD_TRIM", "FW_AIRSPD_STALL", "FW_T_CLMB_MAX",
				    "FW_T_SINK_MIN", "WEIGHT_BASE", "WEIGHT_GROSS", "WEIGHT_FUEL", "FW_SERVICE_CEIL",
				    "FW_THR_TRIM", "FW_THR_MAX", "FW_THR_MIN", "FW_THR_ASPD_MIN", "FW_THR_ASPD_MAX",
				    "FW_AIRSPD_FLP_SC", "FW_R_LIM"
				   };

// TECS setter values in the order the replay applies them.
enum TecsSetting {
	S_MAX_CLIMB, S_MAX_SINK, S_MIN_SINK, S_EAS_TRIM, S_EAS_MAX, S_THR_DAMP, S_I_THR, S_I_PITCH, S_SLEW, S_VACC,
	S_RLL2THR, S_PITCH_DAMP, S_ALT_TC, S_FD_ALT_ERR, S_HRATE_FF, S_TAS_TC, S_STE_TC, S_SEB_FF, S_LEVEL_PITCH,
	S_SPEED_WEIGHT, S_LOAD, S_EAS_MIN, S_EAS_STALL, S_COUNT
};

static const char *kTecsSettingNames[S_COUNT] = {"max_climb", "max_sink", "min_sink", "eas_trim", "eas_max", "thr_damp", "i_thr",
						 "i_pitch", "slew", "vacc", "rll2thr", "pitch_damp", "alt_tc", "fd_alt_err", "hrate_ff",
						 "tas_tc", "ste_tc", "seb_ff", "level_pitch", "speed_weight", "load", "eas_min", "eas_stall"
						};

static void apply_settings(TECS &t, const float *s)
{
	t.set_max_climb_rate(s[S_MAX_CLIMB]);
	t.set_max_sink_rate(s[S_MAX_SINK]);
	t.set_min_sink_rate(s[S_MIN_SINK]);
	t.set_equivalent_airspeed_trim(s[S_EAS_TRIM]);
	t.set_equivalent_airspeed_max(s[S_EAS_MAX]);
	t.set_throttle_damp(s[S_THR_DAMP]);
	t.set_integrator_gain_throttle(s[S_I_THR]);
	t.set_integrator_gain_pitch(s[S_I_PITCH]);
	t.set_throttle_slewrate(s[S_SLEW]);
	t.set_vertical_accel_limit(s[S_VACC]);
	t.set_roll_throttle_compensation(s[S_RLL2THR]);
	t.set_pitch_damping(s[S_PITCH_DAMP]);
	t.set_altitude_error_time_constant(s[S_ALT_TC]);
	t.set_fast_descend_altitude_error(s[S_FD_ALT_ERR]);
	t.set_altitude_rate_ff(s[S_HRATE_FF]);
	t.set_airspeed_error_time_constant(s[S_TAS_TC]);
	t.set_ste_rate_time_const(s[S_STE_TC]);
	t.set_seb_rate_ff_gain(s[S_SEB_FF]);
	t.set_level_flight_pitch(s[S_LEVEL_PITCH]);
	t.set_speed_weight(s[S_SPEED_WEIGHT]);
	t.set_load_factor(s[S_LOAD]);
	t.set_equivalent_airspeed_min(s[S_EAS_MIN]);
	t.set_equivalent_airspeed_stall(s[S_EAS_STALL]);
}

static const char *kInputNames[15] = {"alt", "alt_rate", "alt_sp", "alt_rate_sp", "eas", "accel", "eas_sp", "eas2tas", "thr_min",
				      "thr_max", "thr_trim", "pitch_min", "pitch_max", "climb_tgt", "sink_tgt"
				     };

static void input_values(const TECS::Input &in, float *v)
{
	const float x[15] = {in.altitude, in.altitude_rate, in.altitude_setpoint, in.altitude_rate_setpoint, in.equivalent_airspeed,
			     in.speed_deriv_forward, in.equivalent_airspeed_setpoint, in.eas_to_tas, in.throttle_min, in.throttle_max,
			     in.throttle_trim, in.pitch_min, in.pitch_max, in.target_climbrate, in.target_sinkrate
			    };
	memcpy(v, x, sizeof(x));
}

static void record_tecs_outputs(Row &row, const TECS &t)
{
	row.of("pitch", t.get_pitch_setpoint());
	row.of("thr", t.get_throttle_setpoint());
	row.of("underspeed", t.get_underspeed_ratio());
	row.of("alt_tc", t.get_altitude_error_time_constant());
	const TECS::DebugOutput &s = t.getStatus();
	row.of("d_alt_rate", s.control.altitude_rate_control);
	row.of("d_tas_rate", s.control.true_airspeed_derivative_control);
	row.of("d_ste_est", s.control.total_energy_rate_estimate);
	row.of("d_ste_sp", s.control.total_energy_rate_sp);
	row.of("d_seb_est", s.control.energy_balance_rate_estimate);
	row.of("d_seb_sp", s.control.energy_balance_rate_sp);
	row.of("d_pitch_i", s.control.pitch_integrator);
	row.of("d_thr_i", s.control.throttle_integrator);
	row.of("tas_sp", s.true_airspeed_sp);
	row.of("tas", s.true_airspeed_filtered);
	row.of("tas_rate", s.true_airspeed_derivative);
	row.of("alt_ref", s.altitude_reference);
	row.of("hr_ref", s.height_rate_reference);
	row.of("hr_direct", s.height_rate_direct);
	row.of("fd", s.fast_descend);
}

// A point-mass longitudinal plant: flight path angle lags pitch, airspeed follows thrust minus trim, gravity and drag.
struct LongPlant {
	float h{100.f}, v{15.f}, gamma{0.f}, eas2tas{1.f};

	void step(float dt, float pitch, float thr, float level_pitch, float thr_trim, float vtrim)
	{
		if (!std::isfinite(pitch) || !std::isfinite(thr)) { return; }

		const float k = fminf(dt / 0.6f, 1.f);
		gamma += (pitch - level_pitch - gamma) * k;
		const float vdot = 7.f * (thr - thr_trim) - 9.80665f * sinf(gamma) - 0.35f * (v - vtrim) + uni(-0.3f, 0.3f);
		v = fmaxf(v + vdot * dt, 0.f);
		h += v * sinf(gamma) * dt;
	}
	float hdot() const { return v * sinf(gamma); }
};

static void gen_tecs(FILE *fp, unsigned seed, int rows, int variant)
{
	rng.seed(seed);
	cessna_params();

	if (variant == 6) {
		fwref_params["WEIGHT_BASE"] = 10.f;
		fwref_params["WEIGHT_GROSS"] = uni(6.f, 18.f);
		fwref_params["FW_SERVICE_CEIL"] = uni(2000.f, 6000.f);
		fwref_params["FW_THR_ASPD_MIN"] = 0.4f;
		fwref_params["FW_THR_ASPD_MAX"] = 0.85f;
	}

	PerformanceModel pm;
	pm.updateParameters();
	fprintf(fp, "S tecs %u variant=%d\n", seed, variant);
	TECS *t = new TECS();
	LongPlant plant;
	plant.h = uni(50.f, 500.f);
	plant.v = uni(12.f, 18.f);
	plant.eas2tas = uni(1.f, 1.25f);
	float rho = 1.225f / (plant.eas2tas * plant.eas2tas);
	float s[S_COUNT];
	auto base_settings = [&]() {
		s[S_MAX_CLIMB] = pm.getMaximumClimbRate(rho);
		s[S_MAX_SINK] = fwref_param("FW_T_SINK_MAX");
		s[S_MIN_SINK] = pm.getMinimumSinkRate(rho);
		s[S_EAS_TRIM] = pm.getCalibratedTrimAirspeed();
		s[S_EAS_MAX] = pm.getMaximumCalibratedAirspeed();
		s[S_THR_DAMP] = fwref_param("FW_T_THR_DAMPING");
		s[S_I_THR] = fwref_param("FW_T_THR_INTEG");
		s[S_I_PITCH] = fwref_param("FW_T_I_GAIN_PIT");
		s[S_SLEW] = fwref_param("FW_THR_SLEW_MAX");
		s[S_VACC] = fwref_param("FW_T_VERT_ACC");
		s[S_RLL2THR] = fwref_param("FW_T_RLL2THR");
		s[S_PITCH_DAMP] = fwref_param("FW_T_PTCH_DAMP");
		s[S_ALT_TC] = fwref_param("FW_T_ALT_TC");
		s[S_FD_ALT_ERR] = fwref_param("FW_T_F_ALT_ERR");
		s[S_HRATE_FF] = fwref_param("FW_T_HRATE_FF");
		s[S_TAS_TC] = fwref_param("FW_T_TAS_TC");
		s[S_STE_TC] = fwref_param("FW_T_STE_R_TC");
		s[S_SEB_FF] = fwref_param("FW_T_SEB_R_FF");
		s[S_LEVEL_PITCH] = math::radians(fwref_param("FW_PSP_OFF"));
		s[S_SPEED_WEIGHT] = fwref_param("FW_T_SPDWEIGHT");
		s[S_LOAD] = 1.f;
		s[S_EAS_MIN] = pm.getMinimumCalibratedAirspeed(1.f, 0.f);
		s[S_EAS_STALL] = pm.getCalibratedStallAirspeed(1.f, 0.f);
	};
	base_settings();

	if (variant == 5) { s[S_FD_ALT_ERR] = uni(10.f, 40.f); }

	bool airspeed_enabled = variant != 2;
	bool detect_underspeed = variant == 4 || coin(0.5f);
	float alt_sp = plant.h + uni(-30.f, 30.f);
	float rate_sp = NAN;
	float eas_sp = s[S_EAS_TRIM];
	float flaps = 0.f;
	float roll = 0.f;
	uint64_t now = 1000000 + (uint64_t)pick(1000000);
	TECS::Input in{};

	for (int r = 0; r < rows; r++) {
		Row row;
		uint64_t step = 20000 + (uint64_t)pick(4001) - 2000;
		const float chaos = variant == 3 ? 0.06f : 0.004f;

		if (coin(chaos)) {
			const int what = pick(5);

			if (what == 0) { step = (uint64_t)pick(900); }

			if (what == 1) { step = 1000000 + (uint64_t)pick(1500000); }

			if (what == 2) { now -= 40000; step = 0; }

			if (what == 3) { step = 1000 + (uint64_t)pick(3); }

			if (what == 4) { step = 999000 + (uint64_t)pick(2001); }
		}

		now += step;
		fwref_now = now;
		const float dt = math::constrain(step * 1e-6f, 0.001f, 0.1f);

		if (coin(variant == 1 ? 0.02f : 0.008f)) {
			const int mode = pick(variant == 1 ? 6 : 10);

			if (mode < 3) { alt_sp = NAN; rate_sp = coin(0.3f) ? 0.f : uni(-5.f, 5.f); }

			else if (mode == 3) { alt_sp = NAN; rate_sp = NAN; }

			else if (mode == 4) { alt_sp = plant.h + uni(-80.f, 80.f); rate_sp = coin(0.2f) ? uni(-2.f, 2.f) : NAN; }

			else { alt_sp = plant.h + uni(-60.f, 60.f); rate_sp = NAN; }

			if (variant == 5 && coin(0.5f)) { alt_sp = plant.h - uni(30.f, 150.f); rate_sp = NAN; }
		}

		if (coin(0.01f)) { eas_sp = coin(0.15f) ? NAN : uni(8.f, 26.f); }

		if (coin(0.01f)) { roll = coin(0.4f) ? 0.f : uni(-0.9f, 0.9f); }

		if (coin(0.005f)) { flaps = coin(0.5f) ? 0.f : uni(0.f, 1.f); }

		if (coin(0.003f)) {
			rho = coin(0.1f) ? NAN : uni(0.3f, 1.3f);
			s[S_MAX_CLIMB] = pm.getMaximumClimbRate(rho);
			s[S_MIN_SINK] = pm.getMinimumSinkRate(rho);
		}

		if (coin(variant == 6 ? 0.02f : 0.003f)) {
			const int k = pick(S_COUNT);
			const float scale = uni(0.f, 2.f);

			if (k != S_LOAD && k != S_EAS_MIN && k != S_EAS_STALL) { s[k] = k == S_LEVEL_PITCH ? uni(-0.1f, 0.1f) : s[k] * scale; }

			if (k == S_SPEED_WEIGHT) { s[k] = coin(0.5f) ? (float)pick(3) : uni(-0.5f, 2.5f); }
		}

		if (coin(variant == 2 ? 0.01f : 0.002f)) { airspeed_enabled = !airspeed_enabled; }

		if (coin(0.003f)) { detect_underspeed = !detect_underspeed; }

		if (variant == 4 && coin(0.004f)) { plant.v = uni(4.f, 10.f); }

		if (variant == 5 && coin(t->getStatus().fast_descend > 0.f ? 0.03f : 0.003f)) { s[S_FD_ALT_ERR] = coin(0.5f) ? -1.f : uni(10.f, 40.f); }

		const float load = 1.f / cosf(roll);
		s[S_LOAD] = load;
		s[S_EAS_MIN] = pm.getMinimumCalibratedAirspeed(load, flaps);
		s[S_EAS_STALL] = pm.getCalibratedStallAirspeed(load, flaps);
		const bool reset_integrals = coin(0.003f);
		const bool alt_step = coin(0.003f);

		if (alt_step) { plant.h += uni(-25.f, 25.f); }

		float eas = plant.v / plant.eas2tas + uni(-0.2f, 0.2f);

		if (coin(variant == 2 ? 0.2f : 0.005f)) { eas = NAN; }

		const float thr_min = variant == 6 ? uni(0.f, 0.2f) : 0.f;
		const float thr_max = variant == 6 ? uni(0.7f, 1.f) : 1.f;
		in.altitude = plant.h + uni(-0.05f, 0.05f);
		in.altitude_rate = plant.hdot() + uni(-0.05f, 0.05f);
		in.altitude_setpoint = alt_sp;
		in.altitude_rate_setpoint = rate_sp;
		in.equivalent_airspeed = eas;
		in.speed_deriv_forward = coin(0.5f) ? 0.f : uni(-1.f, 1.f);
		in.equivalent_airspeed_setpoint = eas_sp;
		in.eas_to_tas = plant.eas2tas;
		in.throttle_min = thr_min;
		in.throttle_max = thr_max;
		in.throttle_trim = pm.getTrimThrottle(thr_min, thr_max, eas_sp, rho);
		in.pitch_min = math::radians(variant == 6 ? uni(-30.f, -10.f) : fwref_param("FW_P_LIM_MIN"));
		in.pitch_max = math::radians(variant == 6 ? uni(10.f, 30.f) : fwref_param("FW_P_LIM_MAX"));
		in.target_climbrate = variant == 6 ? uni(0.5f, 6.f) : fwref_param("FW_T_CLMB_R_SP");
		in.target_sinkrate = variant == 6 ? uni(0.5f, 6.f) : fwref_param("FW_T_SINK_R_SP");

		row.i("now", (long long)now);
		row.i("reset_integrals", reset_integrals);
		row.i("alt_step", alt_step);
		row.i("airspeed", airspeed_enabled);
		row.i("underspeed_on", detect_underspeed);

		for (int k = 0; k < S_COUNT; k++) { row.f(kTecsSettingNames[k], s[k]); }

		float v[15];
		input_values(in, v);

		for (int k = 0; k < 15; k++) { row.f(kInputNames[k], v[k]); }

		apply_settings(*t, s);
		t->enable_airspeed(airspeed_enabled);
		t->set_detect_underspeed_enabled(detect_underspeed);

		if (reset_integrals) { t->resetIntegrals(); }

		if (alt_step) { t->handle_alt_step(in.altitude, in.altitude_rate); }

		t->update(in);
		record_tecs_outputs(row, *t);
		row.write(fp, r == 0);
		plant.step(dt, t->get_pitch_setpoint(), t->get_throttle_setpoint(), s[S_LEVEL_PITCH], in.throttle_trim,
			   s[S_EAS_TRIM] * plant.eas2tas);
	}

	delete t;
}

// The reference model, airspeed filter and control classes called directly, with invalid time steps and NaN inputs.
static void gen_tecs_parts(FILE *fp, unsigned seed, int rows)
{
	rng.seed(seed);
	fprintf(fp, "S parts %u\n", seed);
	TECSAirspeedFilter *af = new TECSAirspeedFilter();
	TECSAltitudeReferenceModel *rm = new TECSAltitudeReferenceModel();
	TECSControl *ctl = new TECSControl();
	TECSControl::Param p{};
	TECSAltitudeReferenceModel::Param rp{};
	auto random_params = [&]() {
		p.max_sink_rate = uni(1.f, 6.f);
		p.min_sink_rate = uni(0.5f, 4.f);
		p.max_climb_rate = coin(0.05f) ? 0.f : uni(1.f, 8.f);
		p.vert_accel_limit = coin(0.1f) ? 0.f : uni(1.f, 9.f);
		p.equivalent_airspeed_trim = uni(10.f, 20.f);
		p.tas_min = uni(8.f, 14.f);
		p.tas_stall = uni(5.f, 9.f);
		p.tas_max = uni(18.f, 30.f);
		p.tas_trim = uni(12.f, 20.f);
		p.pitch_max = uni(0.2f, 0.6f);
		p.pitch_min = uni(-0.6f, -0.2f);
		p.level_flight_pitch = uni(-0.1f, 0.1f);
		p.throttle_trim = uni(0.3f, 0.8f);
		p.throttle_max = uni(0.8f, 1.f);
		p.throttle_min = uni(0.f, 0.2f);
		p.altitude_error_gain = uni(0.05f, 1.f);
		p.altitude_setpoint_gain_ff = uni(0.f, 1.f);
		p.airspeed_error_gain = uni(0.05f, 1.f);
		p.ste_rate_time_const = coin(0.1f) ? 0.f : uni(0.05f, 1.f);
		p.seb_rate_ff = uni(0.f, 1.f);
		p.pitch_speed_weight = uni(0.f, 2.f);
		p.integrator_gain_pitch = coin(0.2f) ? 0.f : uni(0.f, 0.5f);
		p.pitch_damping_gain = uni(0.f, 0.5f);
		p.integrator_gain_throttle = coin(0.2f) ? 0.f : uni(0.f, 0.2f);
		p.throttle_damping_gain = uni(0.f, 0.5f);
		p.throttle_slewrate = coin(0.5f) ? 0.f : uni(0.f, 2.f);
		p.load_factor_correction = uni(0.f, 20.f);
		p.load_factor = uni(1.f, 2.f);
		p.fast_descend = coin(0.6f) ? 0.f : (coin(0.3f) ? 1.f : uni(0.f, 1.f));
		rp.target_climbrate = uni(0.5f, 5.f);
		rp.target_sinkrate = uni(0.5f, 5.f);
		rp.vert_accel_limit = coin(0.1f) ? 0.f : uni(1.f, 9.f);
		rp.max_climb_rate = uni(1.f, 8.f);
		rp.max_sink_rate = uni(1.f, 6.f);
	};
	random_params();
	const char *pnames[29] = {"max_sink", "min_sink", "max_climb", "vacc", "eas_trim", "tas_min", "tas_stall", "tas_max", "tas_trim",
				  "pitch_max", "pitch_min", "level_pitch", "thr_trim", "thr_max", "thr_min", "alt_gain", "alt_ff",
				  "aspd_gain", "ste_tc", "seb_ff", "speed_weight", "i_pitch", "pitch_damp", "i_thr", "thr_damp", "slew",
				  "load_corr", "load", "fast"
				 };
	float alt = uni(0.f, 300.f), tas = uni(8.f, 25.f);

	for (int r = 0; r < rows; r++) {
		Row row;

		if (coin(0.01f)) { random_params(); }

		float dt = 0.02f;
		const int dk = pick(40);

		if (dk == 0) { dt = NAN; }

		else if (dk == 1) { dt = 0.f; }

		else if (dk == 2) { dt = -0.02f; }

		else if (dk == 3) { dt = 1e-8f; }

		else if (dk == 4) { dt = uni(0.1f, 2.f); }

		else if (dk < 15) { dt = uni(0.001f, 0.05f); }

		const int part = r == 0 ? 0 : pick(7);
		alt += uni(-1.f, 1.f);
		tas = fmaxf(tas + uni(-0.5f, 0.5f), 0.f);
		const float eas = coin(0.05f) ? NAN : (coin(0.05f) ? uni(-2.f, 2.f) : tas);
		const float eas_rate = coin(0.05f) ? NAN : uni(-2.f, 2.f);
		const float trim = uni(10.f, 20.f);
		const bool sensor = !coin(0.15f);
		const float sp_alt = coin(0.3f) ? NAN : alt + uni(-50.f, 50.f);
		const float sp_rate = coin(0.5f) ? NAN : (coin(0.2f) ? 0.f : uni(-4.f, 4.f));
		const float in_alt = coin(0.03f) ? NAN : alt;
		const float in_rate = coin(0.03f) ? NAN : uni(-3.f, 3.f);
		TECSControl::Setpoint csp{};
		csp.altitude_reference.alt = alt + uni(-20.f, 20.f);
		csp.altitude_reference.alt_rate = uni(-3.f, 3.f);
		csp.altitude_rate_setpoint_direct = coin(0.5f) ? NAN : uni(-4.f, 4.f);
		csp.tas_setpoint = coin(0.03f) ? NAN : uni(6.f, 28.f);
		TECSControl::Input cin{};
		cin.altitude = alt;
		cin.altitude_rate = uni(-4.f, 4.f);
		cin.tas = coin(0.03f) ? NAN : (coin(0.05f) ? 0.f : tas);
		cin.tas_rate = uni(-2.f, 2.f);
		TECSControl::Flag flag{};
		flag.airspeed_enabled = !coin(0.2f);
		flag.detect_underspeed_enabled = coin(0.5f);
		row.i("part", part);
		row.f("dt", dt);
		row.f("eas", eas);
		row.f("eas_rate", eas_rate);
		row.f("trim", trim);
		row.i("sensor", sensor);
		row.f("sp_alt", sp_alt);
		row.f("sp_rate", sp_rate);
		row.f("in_alt", in_alt);
		row.f("in_rate", in_rate);
		row.f("r_climb_tgt", rp.target_climbrate);
		row.f("r_sink_tgt", rp.target_sinkrate);
		row.f("r_vacc", rp.vert_accel_limit);
		row.f("r_max_climb", rp.max_climb_rate);
		row.f("r_max_sink", rp.max_sink_rate);
		const float pv[29] = {p.max_sink_rate, p.min_sink_rate, p.max_climb_rate, p.vert_accel_limit, p.equivalent_airspeed_trim,
				      p.tas_min, p.tas_stall, p.tas_max, p.tas_trim, p.pitch_max, p.pitch_min, p.level_flight_pitch,
				      p.throttle_trim, p.throttle_max, p.throttle_min, p.altitude_error_gain, p.altitude_setpoint_gain_ff,
				      p.airspeed_error_gain, p.ste_rate_time_const, p.seb_rate_ff, p.pitch_speed_weight,
				      p.integrator_gain_pitch, p.pitch_damping_gain, p.integrator_gain_throttle, p.throttle_damping_gain,
				      p.throttle_slewrate, p.load_factor_correction, p.load_factor, p.fast_descend
				     };

		for (int k = 0; k < 29; k++) { row.f(pnames[k], pv[k]); }

		row.f("cs_alt", csp.altitude_reference.alt);
		row.f("cs_alt_rate", csp.altitude_reference.alt_rate);
		row.f("cs_hr_direct", csp.altitude_rate_setpoint_direct);
		row.f("cs_tas_sp", csp.tas_setpoint);
		row.f("ci_alt", cin.altitude);
		row.f("ci_alt_rate", cin.altitude_rate);
		row.f("ci_tas", cin.tas);
		row.f("ci_tas_rate", cin.tas_rate);
		row.i("f_airspeed", flag.airspeed_enabled);
		row.i("f_underspeed", flag.detect_underspeed_enabled);

		if (part == 0) { af->initialize(eas, trim, sensor); }

		if (part == 1) { af->update(dt, TECSAirspeedFilter::Input{.equivalent_airspeed = eas, .equivalent_airspeed_rate = eas_rate}, TECSAirspeedFilter::Param{.equivalent_airspeed_trim = trim}, sensor); }

		if (part == 2) { rm->initialize(TECSAltitudeReferenceModel::AltitudeReferenceState{.alt = in_alt, .alt_rate = in_rate}); }

		if (part == 3) { rm->update(dt, TECSAltitudeReferenceModel::AltitudeReferenceState{.alt = sp_alt, .alt_rate = sp_rate}, in_alt, in_rate, rp); }

		if (part == 4) { ctl->initialize(csp, cin, p, flag); }

		if (part == 5) { ctl->update(dt, csp, cin, p, flag); }

		if (part == 6) { ctl->resetIntegrals(); }

		const auto as = af->getState();
		const auto ref = rm->getAltitudeReference();
		const auto &d = ctl->getDebugOutput();
		row.of("af_speed", as.speed);
		row.of("af_rate", as.speed_rate);
		row.of("ref_alt", ref.alt);
		row.of("ref_rate", ref.alt_rate);
		row.of("ref_hr_direct", rm->getHeightRateSetpointDirect());
		row.of("pitch", ctl->getPitchSetpoint());
		row.of("thr", ctl->getThrottleSetpoint());
		row.of("underspeed", ctl->getUnderspeedRatio());
		row.of("d_alt_rate", d.altitude_rate_control);
		row.of("d_tas_rate", d.true_airspeed_derivative_control);
		row.of("d_ste_est", d.total_energy_rate_estimate);
		row.of("d_ste_sp", d.total_energy_rate_sp);
		row.of("d_seb_est", d.energy_balance_rate_estimate);
		row.of("d_seb_sp", d.energy_balance_rate_sp);
		row.of("d_pitch_i", d.pitch_integrator);
		row.of("d_thr_i", d.throttle_integrator);
		row.write(fp, r == 0);
	}

	delete af;
	delete rm;
	delete ctl;
}

// Path geometry the way FixedWingModeManager's navigate* methods compute it (not part of the port).
struct Geometry {
	bool valid;
	Vector2f tangent, closest;
	float curvature;
};

static Geometry geometry(int mode, const Vector2f &pos, const Vector2f &gvel, const Vector2f &a, const Vector2f &b,
			 float radius, bool ccw, float bearing, float curvature)
{
	Geometry g{false, Vector2f{1.f, 0.f}, pos, 0.f};

	if (mode == 0) {
		const Vector2f seg = b - a;

		if (seg.norm() <= FLT_EPSILON) { return g; }

		g.tangent = seg.normalized();
		g.closest = a + (pos - a).dot(g.tangent) * g.tangent;

	} else if (mode == 1) {
		const Vector2f to_wp = b - pos;

		if (to_wp.norm() < FLT_EPSILON) { return g; }

		g.tangent = to_wp.normalized();
		g.closest = b;

	} else if (mode == 2) {
		const float dir = ccw ? -1.f : 1.f;
		const Vector2f c2v = pos - a;
		Vector2f u;

		if (c2v.norm() < 0.1f) { u = gvel.norm() < 0.1f ? Vector2f{1.f, 0.f} : gvel.normalized(); }

		else { u = c2v.normalized(); }

		g.tangent = dir * Vector2f{-u(1), u(0)};
		g.curvature = dir / radius;
		g.closest = a + u * radius;

	} else if (mode == 3) {
		g.tangent = Vector2f{cosf(bearing), sinf(bearing)};
		g.closest = pos;

	} else {
		const Vector2f t = Vector2f{cosf(bearing), sinf(bearing)} * uni(0.5f, 2.f);
		g.tangent = t.normalized();
		g.closest = a;
		g.curvature = curvature;
	}

	g.valid = true;
	return g;
}

static void gen_npfg(FILE *fp, unsigned seed, int rows, int variant)
{
	rng.seed(seed);
	cessna_params();
	fprintf(fp, "S npfg %u variant=%d\n", seed, variant);
	DirectionalGuidance *npfg = new DirectionalGuidance();
	CourseToAirspeedRefMapper mapper;
	AirspeedDirectionController adc;
	float period = fwref_param("NPFG_PERIOD"), damping = fwref_param("NPFG_DAMPING"), roll_tc = fwref_param("NPFG_ROLL_TC");
	float sw_mult = fwref_param("NPFG_SW_DST_MLT"), safety = fwref_param("NPFG_PERIOD_SF");
	bool lb = fwref_param("NPFG_LB_PERIOD") > 0.5f, ub = fwref_param("NPFG_UB_PERIOD") > 0.5f;
	const float min_gs = fwref_param("FW_GND_SPD_MIN");
	const float tas_max = fwref_param("FW_AIRSPD_MAX");
	Vector2f pos{uni(-300.f, 300.f), uni(-300.f, 300.f)};
	float psi = uni(-3.1f, 3.1f);
	float va = uni(12.f, 20.f);
	float va_sp = 15.f;
	Vector2f wind{uni(-5.f, 5.f), uni(-5.f, 5.f)};

	if (variant == 2) { wind = Vector2f{uni(-25.f, 25.f), uni(-25.f, 25.f)}; }

	int mode = pick(5);
	Vector2f a{uni(-400.f, 400.f), uni(-400.f, 400.f)}, b{uni(-400.f, 400.f), uni(-400.f, 400.f)};
	float radius = uni(30.f, 200.f), bearing = uni(-3.1f, 3.1f), curvature = uni(-0.02f, 0.02f);
	bool ccw = coin(0.5f);
	const float dt = 0.02f;

	for (int r = 0; r < rows; r++) {
		Row row;

		if (coin(0.003f) || variant == 3) {
			period = coin(0.1f) ? uni(-1.f, 1.f) : uni(5.f, 25.f);
			damping = coin(0.1f) ? uni(-0.5f, 1.5f) : uni(0.4f, 1.f);
			roll_tc = coin(0.3f) ? 0.f : uni(0.1f, 2.f);
			sw_mult = uni(0.f, 1.f);
			safety = uni(0.5f, 3.f);
			lb = !coin(0.2f);
			ub = !coin(0.3f);
		}

		if (coin(0.004f) || variant == 3) {
			mode = pick(5);
			a = Vector2f{uni(-400.f, 400.f), uni(-400.f, 400.f)};
			b = coin(0.05f) ? a : Vector2f{uni(-400.f, 400.f), uni(-400.f, 400.f)};
			radius = uni(30.f, 200.f);
			ccw = coin(0.5f);
			bearing = uni(-3.1f, 3.1f);
			curvature = coin(0.3f) ? 0.f : uni(-0.05f, 0.05f);

			if (mode == 2 && coin(0.1f)) { a = pos; }

			if (mode == 1 && coin(0.05f)) { b = pos; }
		}

		if (coin(0.003f)) { wind = variant == 2 || coin(0.2f) ? Vector2f{uni(-30.f, 30.f), uni(-30.f, 30.f)} : Vector2f{uni(-6.f, 6.f), uni(-6.f, 6.f)}; }

		if (coin(0.003f)) { va_sp = coin(0.05f) ? 0.f : uni(9.f, 25.f); }

		if (coin(0.002f)) { va = coin(0.3f) ? 0.f : uni(0.f, 8.f); }

		if (variant == 3) {
			pos = Vector2f{uni(-500.f, 500.f), uni(-500.f, 500.f)};
			psi = uni(-3.2f, 3.2f);
			va = coin(0.1f) ? 0.f : uni(0.f, 30.f);
			wind = coin(0.1f) ? Vector2f{0.f, 0.f} : Vector2f{uni(-30.f, 30.f), uni(-30.f, 30.f)};
			va_sp = coin(0.05f) ? 0.f : uni(0.f, 30.f);
		}

		const Vector2f air{va * cosf(psi), va * sinf(psi)};
		const Vector2f gvel = air + wind;
		const Geometry g = geometry(mode, pos, gvel, a, b, radius, ccw, bearing, curvature);

		if (!g.valid) {
			pos += gvel * dt;
			continue;
		}

		npfg->setPeriod(period);
		npfg->setDamping(damping);
		npfg->enablePeriodLB(lb);
		npfg->enablePeriodUB(ub);
		npfg->setRollTimeConst(roll_tc);
		npfg->setSwitchDistanceMultiplier(sw_mult);
		npfg->setPeriodSafetyFactor(safety);
		adc.setPGainFromPeriodAndDamping(damping, period);
		const DirectionalGuidanceOutput out = npfg->guideToPath(pos, gvel, wind, g.tangent, g.closest, g.curvature);
		const float course = out.course_setpoint;
		const float va_sp_true = va_sp * 1.05f;
		const float heading_sp = mapper.mapCourseSetpointToHeadingSetpoint(course, wind, va_sp_true);
		const float min_as = mapper.getMinAirspeedForCurrentBearing(course, wind, tas_max * 1.05f, min_gs);
		const Vector2f av = gvel - wind;
		const float heading = atan2f(av(1), av(0));
		const float as_norm = av.norm();
		const float lat_cmd = adc.controlHeading(heading_sp, heading, as_norm);
		const float radius_query = coin(0.5f) ? 500.f : uni(0.f, 300.f);
		row.f("period", period);
		row.f("damping", damping);
		row.f("roll_tc", roll_tc);
		row.f("sw_mult", sw_mult);
		row.f("safety", safety);
		row.i("lb", lb);
		row.i("ub", ub);
		row.f("px", pos(0));
		row.f("py", pos(1));
		row.f("gx", gvel(0));
		row.f("gy", gvel(1));
		row.f("wx", wind(0));
		row.f("wy", wind(1));
		row.f("tx", g.tangent(0));
		row.f("ty", g.tangent(1));
		row.f("cx", g.closest(0));
		row.f("cy", g.closest(1));
		row.f("curv", g.curvature);
		row.f("radius_q", radius_query);
		row.f("map_bearing", course);
		row.f("map_as", va_sp_true);
		row.f("map_as_max", tas_max * 1.05f);
		row.f("map_min_gs", min_gs);
		row.f("hc_sp", heading_sp);
		row.f("hc_heading", heading);
		row.f("hc_as", as_norm);
		row.of("course", course);
		row.of("lat_ff", out.lateral_acceleration_feedforward);
		row.of("feas", npfg->getBearingFeasibility());
		row.of("feas_track", npfg->getBearingFeasibilityOnTrack());
		row.of("track_err", npfg->getSignedTrackError());
		row.of("teb", npfg->getTrackErrorBound());
		row.of("period_adapted", npfg->getAdaptedPeriod());
		row.of("switch_500", npfg->switchDistance(500.f));
		row.of("switch_q", npfg->switchDistance(radius_query));
		row.of("heading_sp", heading_sp);
		row.of("min_as", min_as);
		row.of("lat_cmd", lat_cmd);
		row.write(fp, r == 0);

		const float lat = math::constrain((std::isfinite(lat_cmd) ? lat_cmd : 0.f) + out.lateral_acceleration_feedforward, -9.f, 9.f);

		if (va > 1.f && std::isfinite(lat)) { psi = matrix::wrap_pi(psi + lat / va * dt); }

		va += (va_sp - va) * 0.02f;
		pos += gvel * dt;
	}

	delete npfg;
}

static void gen_perf(FILE *fp, unsigned seed, int rows)
{
	rng.seed(seed);
	cessna_params();
	fprintf(fp, "S perf %u\n", seed);
	PerformanceModel *pm = new PerformanceModel();
	auto randomise = [&]() {
		cessna_params();

		if (coin(0.8f)) {
			fwref_params["FW_AIRSPD_MIN"] = uni(8.f, 14.f);
			fwref_params["FW_AIRSPD_MAX"] = coin(0.05f) ? uni(3.f, 9.f) : uni(18.f, 30.f);
			fwref_params["FW_AIRSPD_TRIM"] = coin(0.1f) ? fwref_params["FW_AIRSPD_MIN"] : uni(12.f, 22.f);
			fwref_params["FW_AIRSPD_STALL"] = uni(5.f, 12.f);

			if (coin(0.1f)) { fwref_params["FW_AIRSPD_MAX"] = fwref_params["FW_AIRSPD_TRIM"]; }
		}

		if (coin(0.5f)) {
			fwref_params["WEIGHT_BASE"] = coin(0.1f) ? -1.f : uni(5.f, 20.f);
			fwref_params["WEIGHT_GROSS"] = coin(0.1f) ? -1.f : uni(3.f, 45.f);
			fwref_params["WEIGHT_FUEL"] = coin(0.3f) ? -1.f : uni(0.f, 5.f);
		}

		if (coin(0.5f)) { fwref_params["FW_SERVICE_CEIL"] = coin(0.2f) ? 0.f : uni(500.f, 12000.f); }

		if (coin(0.6f)) {
			fwref_params["FW_THR_TRIM"] = uni(0.3f, 0.8f);
			fwref_params["FW_THR_ASPD_MIN"] = coin(0.3f) ? 0.f : uni(0.1f, 0.6f);
			fwref_params["FW_THR_ASPD_MAX"] = coin(0.3f) ? 0.f : uni(0.6f, 1.f);
		}

		if (coin(0.3f)) { fwref_params["FW_AIRSPD_FLP_SC"] = uni(0.5f, 1.f); }

		if (coin(0.3f)) { fwref_params["FW_R_LIM"] = uni(20.f, 80.f); }

		if (coin(0.3f)) { fwref_params["FW_T_CLMB_MAX"] = uni(1.f, 10.f); fwref_params["FW_T_SINK_MIN"] = uni(0.5f, 4.f); }

		pm->updateParameters();
	};

	for (int r = 0; r < rows; r++) {
		Row row;

		if (r == 0 || coin(0.02f)) { randomise(); }

		const int rk = pick(12);
		float rho = uni(0.2f, 1.4f);

		if (rk == 0) { rho = NAN; }

		if (rk == 1) { rho = 0.f; }

		if (rk == 2) { rho = 1.225f; }

		if (rk == 3) { rho = INFINITY; }

		float load = uni(0.5f, 3.f);

		if (coin(0.05f)) { load = coin(0.5f) ? 0.f : -1.f; }

		if (coin(0.02f)) { load = NAN; }

		const float flaps = coin(0.5f) ? 0.f : uni(0.f, 1.f);
		const float aspd = coin(0.05f) ? NAN : uni(5.f, 30.f);
		const float thr_min = uni(0.f, 0.2f);
		const float thr_max = uni(0.6f, 1.f);
		const bool set_fuel = coin(0.1f);
		const float fuel = coin(0.2f) ? NAN : uni(-0.5f, 1.5f);
		const int percent = coin(0.5f) ? 255 : pick(120);
		const float remaining = coin(0.3f) ? NAN : uni(-1.f, 6.f);
		const float capacity = coin(0.2f) ? 0.f : uni(0.f, 5.f);
		const float consumed = coin(0.3f) ? NAN : uni(-1.f, 6.f);

		for (const char *n : kPerfParams) { row.f(n, fwref_param(n)); }

		row.f("rho", rho);
		row.f("load", load);
		row.f("flaps", flaps);
		row.f("aspd", aspd);
		row.f("thr_min", thr_min);
		row.f("thr_max", thr_max);
		row.i("set_fuel", set_fuel);
		row.f("fuel", fuel);
		row.i("percent", percent);
		row.f("remaining", remaining);
		row.f("capacity", capacity);
		row.f("consumed", consumed);

		if (set_fuel) { pm->setFuelFractionRemaining(fuel); }

		fuel_tank_status_s tank{};
		tank.percent_remaining = (uint8_t)percent;
		tank.remaining_fuel = remaining;
		tank.maximum_fuel_capacity = capacity;
		tank.consumed_fuel = consumed;
		row.of("max_climb", pm->getMaximumClimbRate(rho));
		row.of("min_sink", pm->getMinimumSinkRate(rho));
		row.of("weight_ratio", pm->getWeightRatio());
		row.of("trim_thr", pm->getTrimThrottle(thr_min, thr_max, aspd, rho));
		row.of("density_scale", pm->getAirDensityThrottleScale(rho));
		row.of("trim_as", pm->getCalibratedTrimAirspeed());
		row.of("min_as", pm->getMinimumCalibratedAirspeed(load, flaps));
		row.of("stall_as", pm->getCalibratedStallAirspeed(load, flaps));
		row.of("max_as", pm->getMaximumCalibratedAirspeed());
		row.oi("sane", pm->runSanityChecks());
		row.oi("fuel_comp", pm->isFuelCompensationEnabled());
		row.of("tank_fraction", PerformanceModel::getFuelFractionRemaining(tank));
		row.write(fp, r == 0);
	}

	delete pm;
}

// Bench inputs: one TECS flight (time and the 15 inputs per row, settings fixed) and one NPFG flight.
static void gen_bench(const std::string &dir, int rows)
{
	rng.seed(4242);
	cessna_params();
	PerformanceModel pm;
	pm.updateParameters();
	FILE *fp = fopen((dir + "/bench_tecs.txt").c_str(), "w");
	TECS *t = new TECS();
	float s[S_COUNT] = {pm.getMaximumClimbRate(1.225f), fwref_param("FW_T_SINK_MAX"), pm.getMinimumSinkRate(1.225f),
			    pm.getCalibratedTrimAirspeed(), pm.getMaximumCalibratedAirspeed(), fwref_param("FW_T_THR_DAMPING"),
			    fwref_param("FW_T_THR_INTEG"), fwref_param("FW_T_I_GAIN_PIT"), 0.f, fwref_param("FW_T_VERT_ACC"),
			    fwref_param("FW_T_RLL2THR"), fwref_param("FW_T_PTCH_DAMP"), fwref_param("FW_T_ALT_TC"), 20.f,
			    fwref_param("FW_T_HRATE_FF"), fwref_param("FW_T_TAS_TC"), fwref_param("FW_T_STE_R_TC"),
			    fwref_param("FW_T_SEB_R_FF"), 0.f, 1.f, 1.f, pm.getMinimumCalibratedAirspeed(1.f, 0.f),
			    pm.getCalibratedStallAirspeed(1.f, 0.f)
			   };
	fputs("C", fp);

	for (float v : s) { put(fp, v); }

	fputc('\n', fp);
	apply_settings(*t, s);
	t->enable_airspeed(true);
	t->set_detect_underspeed_enabled(true);
	LongPlant plant;
	uint64_t now = 1000000;
	float alt_sp = 150.f;

	for (int r = 0; r < rows; r++) {
		now += 20000;
		fwref_now = now;

		if (r % 1500 == 0) { alt_sp = 100.f + uni(-60.f, 60.f); }

		TECS::Input in{plant.h, plant.hdot(), alt_sp, NAN, plant.v, 0.f, 15.f, 1.f, 0.f, 1.f, 0.6f, -0.26f, 0.52f, 3.f, 2.f};

		if (r % 4000 > 3000) { in.altitude_setpoint = NAN; in.altitude_rate_setpoint = 1.5f; }

		float v[15];
		input_values(in, v);
		fprintf(fp, "R %llu", (unsigned long long)now);

		for (float x : v) { put(fp, x); }

		fputc('\n', fp);
		t->update(in);
		plant.step(0.02f, t->get_pitch_setpoint(), t->get_throttle_setpoint(), 0.f, 0.6f, 15.f);
	}

	fclose(fp);
	delete t;
	fp = fopen((dir + "/bench_npfg.txt").c_str(), "w");
	DirectionalGuidance npfg;
	npfg.setPeriod(12.f);
	npfg.setDamping(0.7f);
	npfg.setRollTimeConst(0.5f);
	CourseToAirspeedRefMapper mapper;
	AirspeedDirectionController adc;
	adc.setPGainFromPeriodAndDamping(0.7f, 12.f);
	Vector2f pos{-200.f, 50.f}, wind{3.f, -4.f};
	float psi = 0.5f;

	for (int r = 0; r < rows; r++) {
		const Vector2f gvel = Vector2f{15.f * cosf(psi), 15.f * sinf(psi)} + wind;
		const int mode = (r / 2000) % 3 == 0 ? 0 : ((r / 2000) % 3 == 1 ? 2 : 1);
		const Geometry g = geometry(mode, pos, gvel, Vector2f{0.f, 0.f}, Vector2f{300.f, 400.f}, 80.f, false, 0.f, 0.f);
		fprintf(fp, "R");

		for (float x : {pos(0), pos(1), gvel(0), gvel(1), wind(0), wind(1), g.tangent(0), g.tangent(1), g.closest(0), g.closest(1), g.curvature}) { put(fp, x); }

		fputc('\n', fp);
		const DirectionalGuidanceOutput out = npfg.guideToPath(pos, gvel, wind, g.tangent, g.closest, g.curvature);
		const float heading_sp = mapper.mapCourseSetpointToHeadingSetpoint(out.course_setpoint, wind, 15.f);
		const float lat = adc.controlHeading(heading_sp, psi, 15.f) + out.lateral_acceleration_feedforward;
		psi = matrix::wrap_pi(psi + math::constrain(lat, -9.f, 9.f) / 15.f * 0.02f);
		pos += gvel * 0.02f;
	}

	fclose(fp);
}

static std::vector<std::vector<double>> read_rows(const std::string &path, std::vector<float> *header)
{
	std::vector<std::vector<double>> rows;
	FILE *fp = fopen(path.c_str(), "r");

	if (!fp) { perror(path.c_str()); exit(1); }

	char line[4096];

	while (fgets(line, sizeof(line), fp)) {
		std::vector<double> v;
		char *p = line + 1;
		char *end = nullptr;

		for (;;) {
			const double x = strtod(p, &end);

			if (end == p) { break; }

			v.push_back(x);
			p = end;
		}

		if (line[0] == 'C' && header) { header->assign(v.begin(), v.end()); }

		if (line[0] == 'R') { rows.push_back(v); }
	}

	fclose(fp);
	return rows;
}

static int bench(const std::string &dir, long iterations)
{
	std::vector<float> settings;
	const auto trows = read_rows(dir + "/bench_tecs.txt", &settings);
	const auto nrows = read_rows(dir + "/bench_npfg.txt", nullptr);
	const size_t n = trows.size();
	std::vector<uint64_t> stamps(n);
	std::vector<float> tin(n * 15);

	for (size_t r = 0; r < n; r++) {
		stamps[r] = (uint64_t)trows[r][0];

		for (int k = 0; k < 15; k++) { tin[r * 15 + k] = (float)trows[r][1 + k]; }
	}

	const uint64_t span = stamps[n - 1] - stamps[0] + 20000;
	double best_tecs = 1e30, tecs_sum = 0.0;

	for (int run = 0; run < 7; run++) {
		TECS *t = new TECS();
		apply_settings(*t, settings.data());
		t->enable_airspeed(true);
		t->set_detect_underspeed_enabled(true);
		double sum = 0.0;
		const auto t0 = std::chrono::steady_clock::now();

		for (long k = 0; k < iterations; k++) {
			const size_t r = (size_t)(k % (long)n);
			fwref_now = stamps[r] + (uint64_t)(k / (long)n) * span;
			const float *x = &tin[r * 15];
			t->update(TECS::Input{x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], x[12], x[13], x[14]});
			sum += (double)t->get_pitch_setpoint() + (double)t->get_throttle_setpoint();
		}

		const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / iterations;
		best_tecs = ns < best_tecs ? ns : best_tecs;
		tecs_sum = sum;
		delete t;
	}

	const size_t m = nrows.size();
	std::vector<float> nin(m * 11);

	for (size_t r = 0; r < m; r++) {
		for (int k = 0; k < 11; k++) { nin[r * 11 + k] = (float)nrows[r][k]; }
	}

	double best_npfg = 1e30, npfg_sum = 0.0;

	for (int run = 0; run < 7; run++) {
		DirectionalGuidance *npfg = new DirectionalGuidance();
		npfg->setPeriod(12.f);
		npfg->setDamping(0.7f);
		npfg->setRollTimeConst(0.5f);
		CourseToAirspeedRefMapper mapper;
		AirspeedDirectionController adc;
		adc.setPGainFromPeriodAndDamping(0.7f, 12.f);
		double sum = 0.0;
		const auto t0 = std::chrono::steady_clock::now();

		for (long k = 0; k < iterations; k++) {
			const float *x = &nin[(size_t)(k % (long)m) * 11];
			const Vector2f wind{x[4], x[5]};
			const DirectionalGuidanceOutput out = npfg->guideToPath(Vector2f{x[0], x[1]}, Vector2f{x[2], x[3]}, wind,
							      Vector2f{x[6], x[7]}, Vector2f{x[8], x[9]}, x[10]);
			const float heading_sp = mapper.mapCourseSetpointToHeadingSetpoint(out.course_setpoint, wind, 15.f);
			const float heading = atan2f(x[3] - x[5], x[2] - x[4]);
			sum += (double)adc.controlHeading(heading_sp, heading, 15.f) + (double)out.lateral_acceleration_feedforward;
		}

		const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / iterations;
		best_npfg = ns < best_npfg ? ns : best_npfg;
		npfg_sum = sum;
		delete npfg;
	}

	printf("tecs_ns %.2f sum %.9g\n", best_tecs, tecs_sum);
	printf("npfg_ns %.2f sum %.9g\n", best_npfg, npfg_sum);
	return 0;
}

static FILE *open_out(const std::string &dir, const char *name)
{
	FILE *f = fopen((dir + "/" + name + ".txt").c_str(), "w");

	if (!f) { perror(name); exit(1); }

	return f;
}

static void write_all(const std::string &dir, int tecs_rows, int tecs_runs, int parts_rows, int npfg_rows, int npfg_runs,
		      int perf_rows)
{
	FILE *f = open_out(dir, "tecs");

	for (int i = 0; i < tecs_runs; i++) { gen_tecs(f, 100 + i, tecs_rows, i % 7); }

	fclose(f);
	f = open_out(dir, "tecs_parts");
	gen_tecs_parts(f, 300, parts_rows);
	fclose(f);
	f = open_out(dir, "npfg");

	for (int i = 0; i < npfg_runs; i++) { gen_npfg(f, 500 + i, npfg_rows, i % 4); }

	fclose(f);
	f = open_out(dir, "perf");
	for (int i = 0; i < 4; i++) { gen_perf(f, 700 + i, perf_rows / 4); }
	fclose(f);
}

int main(int argc, char *argv[])
{
	if (argc == 3 && strcmp(argv[1], "fixture") == 0) {
		write_all(argv[2], 70, 7, 250, 80, 4, 240);
		return 0;
	}

	if (argc == 4 && strcmp(argv[1], "gen") == 0) {
		const int scale = atoi(argv[3]);
		write_all(argv[2], 3000 * scale, 7, 20000 * scale, 5200 * scale, 4, 20000 * scale);
		gen_bench(argv[2], 20000);
		return 0;
	}

	if (argc == 4 && strcmp(argv[1], "bench") == 0) { return bench(argv[2], atol(argv[3])); }

	fprintf(stderr, "usage: fwref gen <dir> <scale> | fwref fixture <dir> | fwref bench <dir> <iterations>\n");
	return 2;
}
