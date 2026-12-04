// fwlat: drives PX4's TECS, NPFG mapper and heading controller, PerformanceModel and SlewRate through the statements of
// FwLateralLongitudinalControl::Run (the uORB polling replaced by recorded "updated" flags and values) and records
// inputs and outputs in fwref's row format. `fwlat gen <dir> <rows>` writes flat.txt. Fuel tank compensation and the
// roll-warning event are not driven (they do not feed the setpoints).
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <lib/tecs/TECS.hpp>
#include <lib/npfg/CourseToAirspeedRefMapper.hpp>
#include <lib/npfg/AirspeedDirectionController.hpp>
#include <lib/fw_performance_model/PerformanceModel.hpp>
#include <lib/slew_rate/SlewRate.hpp>
#include <lib/geo/geo.h>
#include <lib/atmosphere/atmosphere.h>

extern uint64_t fwref_now;
extern std::map<std::string, float> fwref_params;
float fwref_param(const char *name);

using namespace matrix;
using math::constrain;
using math::radians;

static std::mt19937 rng(4242);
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

static constexpr float MAX_ALT_REF_RATE_FOR_LEVEL_FLIGHT = 0.1f;
static constexpr hrt_abstime WIND_EST_TIMEOUT = 10000000;
static constexpr float TECS_ALT_TIME_CONST_SLEW_RATE = 1.0f;
static constexpr float HORIZONTAL_EVH_FACTOR_COURSE_VALID{3.f};
static constexpr float HORIZONTAL_EVH_FACTOR_COURSE_INVALID{2.f};
static constexpr float COS_HEADING_TRACK_ANGLE_NOT_PUSHED_BACK{0.09f};
static constexpr float COS_HEADING_TRACK_ANGLE_PUSHED_BACK{0.f};
static constexpr float ROLL_LIMIT_UNDERSPEED = 20.f;
static constexpr float ASPD_SP_SLEW_RATE = 1.f;

// The module parameters the controller reads, in recording order; the performance model's own set comes from kPerf.
static const char *kModuleParams[] = {
	"FW_PSP_OFF", "FW_USE_AIRSPD", "NAV_FW_ALT_RAD", "FW_R_LIM", "FW_P_LIM_MAX", "FW_P_LIM_MIN", "FW_PN_R_SLEW_MAX",
	"FW_T_HRATE_FF", "FW_T_ALT_TC", "FW_T_F_ALT_ERR", "FW_T_THR_INTEG", "FW_T_I_GAIN_PIT", "FW_T_PTCH_DAMP",
	"FW_T_RLL2THR", "FW_T_SINK_MAX", "FW_T_TAS_TC", "FW_T_THR_DAMPING", "FW_T_VERT_ACC", "FW_T_STE_R_TC",
	"FW_T_SEB_R_FF", "FW_T_SPDWEIGHT", "FW_T_CLMB_R_SP", "FW_T_SINK_R_SP", "FW_THR_MAX", "FW_THR_MIN",
	"FW_THR_SLEW_MAX", "FW_LND_THRTC_SC", "FW_T_THR_LOW_HGT", "FW_WIND_ARSP_SC", "FW_GND_SPD_MIN", "NPFG_DAMPING",
	"NPFG_PERIOD"
};

static const char *kPerf[] = {"FW_AIRSPD_MAX", "FW_AIRSPD_MIN", "FW_AIRSPD_TRIM", "FW_AIRSPD_STALL", "FW_T_CLMB_MAX",
			      "FW_T_SINK_MIN", "WEIGHT_BASE", "WEIGHT_GROSS", "WEIGHT_FUEL", "FW_SERVICE_CEIL",
			      "FW_THR_TRIM", "FW_THR_ASPD_MIN", "FW_THR_ASPD_MAX", "FW_AIRSPD_FLP_SC"
			     };

struct Config {
	float pitch_min{0}, pitch_max{0}, throttle_min{0}, throttle_max{0}, climb_rate_target{0}, sink_rate_target{0},
	      speed_weight{0};
	bool disable_underspeed_protection{false}, enforce_low_height_condition{false};
	uint64_t timestamp{0};
};

struct Inputs {
	uint64_t now, hrt_now;
	float z, vx, vy, vz, ref_alt, evh, dist_bottom;
	int z_global, dist_bottom_valid, z_reset_counter;
	int air_data_updated;
	float rho;
	int landed_updated, landed;
	int vtype_fw, in_transition, is_vtol, tailsitter;
	int cm_position, cm_velocity, cm_altitude, cm_climb_rate, cm_manual;
	int flaps_updated;
	float flaps;
	int att_updated;
	float q[4];
	int asp_updated;
	float cas, tas;
	int asp_synth;
	uint64_t asp_ts;
	int wind_updated;
	float wn, we;
	int ls_updated;
	float ls_alt, ls_hrate, ls_eas, ls_pitch, ls_thr;
	int lat_updated;
	float lat_course, lat_airspeed_dir, lat_accel;
	int lcfg_updated, lcfg_ever;
	float lcfg_pitch_min, lcfg_pitch_max, lcfg_thr_min, lcfg_thr_max, lcfg_climb, lcfg_sink, lcfg_weight;
	int lcfg_enforce, lcfg_disable_us;
	int latcfg_updated, latcfg_ever;
	float latcfg_accel_max;
	int params_updated;
};

struct Out {
	float q[4];
	float thrust, lateral_accel_sp, can_run, pitch_sp, throttle_sp, airspeed_sp, underspeed, alt_tc, roll_body, yaw;
	int published, phase;
};

struct Lat {
	std::map<std::string, float> p;
	uint64_t last_time_loop_ran{0};
	uint8_t z_reset_counter{0};
	uint64_t time_airspeed_last_valid{0};
	float air_density{atmosphere::kAirDensitySeaLevelStandardAtmos};
	SlewRate<float> tecs_alt_tc_slew;
	float altitude_msl{0.f}, airspeed_eas{0.f}, eas2tas{1.f}, height_rate{0.f};
	bool wind_valid{false};
	uint64_t time_wind_last_received{0};
	SlewRate<float> roll_slew;
	float yaw{0.f};
	Vector2f ground_speed, wind_speed;
	bool landed{false};
	float can_run_factor{0.f};
	float load_factor{1.f};
	SlewRate<float> airspeed_slew{NAN};
	PerformanceModel perf;
	TECS tecs;
	CourseToAirspeedRefMapper course_to_airspeed;
	AirspeedDirectionController airspeed_direction_control;
	float min_airspeed_from_guidance{0.f};
	float flaps_setpoint{0.f};
	Config lc;
	float lat_accel_max{0.f};
	uint64_t lat_cfg_ts{0};
	// last setpoints
	float ls_alt{NAN}, ls_hrate{NAN}, ls_eas{NAN}, ls_pitch{NAN}, ls_thr{NAN};
	float lat_course{NAN}, lat_airspeed_dir{NAN}, lat_accel{NAN};
	// quasi uORB local position
	float lp_vx{0}, lp_vy{0}, lp_vz{0}, lp_z{0}, lp_ref_alt{0}, lp_evh{0}, lp_dist_bottom{0};
	bool lp_z_global{false}, lp_dist_bottom_valid{false};
	uint8_t lp_z_reset_counter{0};
	bool is_tailsitter{false}, is_vtol{false}, in_transition{false}, vtype_fw{true};
	float P(const char *n) const { return p.at(n); }
	bool tecs_started{false};

	void parameters_update()
	{
		fwref_params.clear();

		for (auto &kv : p) { fwref_params[kv.first] = kv.second; }

		perf.updateParameters();
		perf.runSanityChecks();

		tecs.set_max_climb_rate(perf.getMaximumClimbRate(air_density));
		tecs.set_max_sink_rate(P("FW_T_SINK_MAX"));
		tecs.set_min_sink_rate(perf.getMinimumSinkRate(air_density));
		tecs.set_equivalent_airspeed_trim(perf.getCalibratedTrimAirspeed());
		tecs.set_equivalent_airspeed_max(perf.getMaximumCalibratedAirspeed());
		tecs.set_throttle_damp(P("FW_T_THR_DAMPING"));
		tecs.set_integrator_gain_throttle(P("FW_T_THR_INTEG"));
		tecs.set_integrator_gain_pitch(P("FW_T_I_GAIN_PIT"));
		tecs.set_throttle_slewrate(P("FW_THR_SLEW_MAX"));
		tecs.set_vertical_accel_limit(P("FW_T_VERT_ACC"));
		tecs.set_roll_throttle_compensation(P("FW_T_RLL2THR"));
		tecs.set_pitch_damping(P("FW_T_PTCH_DAMP"));
		tecs.set_altitude_error_time_constant(P("FW_T_ALT_TC"));
		tecs.set_fast_descend_altitude_error(P("FW_T_F_ALT_ERR"));
		tecs.set_altitude_rate_ff(P("FW_T_HRATE_FF"));
		tecs.set_airspeed_error_time_constant(P("FW_T_TAS_TC"));
		tecs.set_ste_rate_time_const(P("FW_T_STE_R_TC"));
		tecs.set_seb_rate_ff_gain(P("FW_T_SEB_R_FF"));
		tecs.set_level_flight_pitch(radians(P("FW_PSP_OFF")));

		roll_slew.setSlewRate(radians(P("FW_PN_R_SLEW_MAX")));
		airspeed_direction_control.setPGainFromPeriodAndDamping(P("NPFG_DAMPING"), P("NPFG_PERIOD"));
	}

	void init()
	{
		parameters_update();
		airspeed_slew.setSlewRate(ASPD_SP_SLEW_RATE);
		tecs_alt_tc_slew.setSlewRate(TECS_ALT_TIME_CONST_SLEW_RATE);
		tecs_alt_tc_slew.setForcedValue(P("FW_T_ALT_TC") * P("FW_LND_THRTC_SC"));
	}

	void setDefaultLong(uint64_t ts)
	{
		lc.timestamp = ts;
		lc.pitch_min = radians(P("FW_P_LIM_MIN"));
		lc.pitch_max = radians(P("FW_P_LIM_MAX"));
		lc.throttle_min = P("FW_THR_MIN");
		lc.throttle_max = P("FW_THR_MAX");
		lc.climb_rate_target = P("FW_T_CLMB_R_SP");
		lc.sink_rate_target = P("FW_T_SINK_R_SP");
		lc.disable_underspeed_protection = false;
		lc.enforce_low_height_condition = false;
	}

	void updateLong(const Inputs &in, bool published)
	{
		// the subscription copy leaves the zero initialised struct when nothing was ever published
		float pitch_min = published ? in.lcfg_pitch_min : 0.f;
		float pitch_max = published ? in.lcfg_pitch_max : 0.f;
		float thr_min = published ? in.lcfg_thr_min : 0.f;
		float thr_max = published ? in.lcfg_thr_max : 0.f;
		float climb = published ? in.lcfg_climb : 0.f;
		float sink = published ? in.lcfg_sink : 0.f;
		float weight = published ? in.lcfg_weight : 0.f;
		const bool enforce = published ? in.lcfg_enforce : false;
		const bool disable_us = published ? in.lcfg_disable_us : false;

		if (PX4_ISFINITE(pitch_min)) {
			lc.pitch_min = math::constrain(pitch_min, radians(P("FW_P_LIM_MIN")), radians(P("FW_P_LIM_MAX")));

		} else {
			lc.pitch_min = radians(P("FW_P_LIM_MIN"));
		}

		if (PX4_ISFINITE(pitch_max)) {
			lc.pitch_max = math::constrain(pitch_max, lc.pitch_min, radians(P("FW_P_LIM_MAX")));

		} else {
			lc.pitch_max = radians(P("FW_P_LIM_MAX"));
		}

		if (PX4_ISFINITE(thr_min)) {
			lc.throttle_min = math::constrain(thr_min, P("FW_THR_MIN"), P("FW_THR_MAX"));

		} else {
			lc.throttle_min = P("FW_THR_MIN");
		}

		if (PX4_ISFINITE(thr_max)) {
			lc.throttle_max = math::constrain(thr_max, lc.throttle_min, P("FW_THR_MAX"));

		} else {
			lc.throttle_max = P("FW_THR_MAX");
		}

		if (PX4_ISFINITE(climb)) {
			lc.climb_rate_target = math::max(0.0f, climb);

		} else {
			lc.climb_rate_target = P("FW_T_CLMB_R_SP");
		}

		if (PX4_ISFINITE(sink)) {
			lc.sink_rate_target = math::max(0.0f, sink);

		} else {
			lc.sink_rate_target = P("FW_T_SINK_R_SP");
		}

		if (PX4_ISFINITE(weight)) {
			lc.speed_weight = math::constrain(weight, 0.f, 2.f);

		} else {
			lc.speed_weight = P("FW_T_SPDWEIGHT");
		}

		lc.enforce_low_height_condition = enforce;
		lc.disable_underspeed_protection = disable_us;
		lc.timestamp = published ? 1 : 0;
	}

	void updateControllerConfiguration(const Inputs &in, uint64_t timestamp)
	{
		if (lat_cfg_ts == 0) {
			lat_cfg_ts = timestamp;
			lat_accel_max = tanf(radians(P("FW_R_LIM"))) * CONSTANTS_ONE_G;
		}

		if (lc.timestamp == 0) { setDefaultLong(timestamp); }

		if (in.lcfg_updated || in.params_updated) { updateLong(in, in.lcfg_ever); }

		if (in.latcfg_updated || in.params_updated) {
			const float accel_max_in = in.latcfg_ever ? in.latcfg_accel_max : 0.f;
			lat_cfg_ts = in.latcfg_ever ? 1 : 0;

			if (PX4_ISFINITE(accel_max_in) && (accel_max_in >= 0.f)) {
				lat_accel_max = math::min(accel_max_in, tanf(radians(P("FW_R_LIM"))) * CONSTANTS_ONE_G);

			} else {
				lat_accel_max = tanf(radians(P("FW_R_LIM"))) * CONSTANTS_ONE_G;
			}
		}
	}

	bool checkLowHeight() const
	{
		return P("FW_T_THR_LOW_HGT") >= 0.f && lp_dist_bottom_valid && lp_dist_bottom < P("FW_T_THR_LOW_HGT");
	}

	void updateTECSAltTc(bool is_low_height, float dt)
	{
		float tc = P("FW_T_ALT_TC");

		if (is_low_height) { tc *= P("FW_LND_THRTC_SC"); }

		tecs_alt_tc_slew.update(tc, dt);
	}

	float guidanceQuality() const
	{
		if (wind_valid) { return 1.f; }

		const Vector2f ground_vel(lp_vx, lp_vy);
		const float ground_speed_n(ground_vel.norm());
		const float low_ground_speed_factor(math::constrain((ground_speed_n - HORIZONTAL_EVH_FACTOR_COURSE_INVALID *
							    lp_evh) / ((HORIZONTAL_EVH_FACTOR_COURSE_VALID - HORIZONTAL_EVH_FACTOR_COURSE_INVALID)*lp_evh),
							    0.f, 1.f));

		const Vector2f heading_vector(matrix::Dcm2f(yaw)*Vector2f({1.f, 0.f}));
		const Vector2f ground_vel_norm(ground_vel.normalized());
		const float flying_forward_factor(math::constrain((heading_vector.dot(ground_vel_norm) -
						  COS_HEADING_TRACK_ANGLE_PUSHED_BACK) / ((COS_HEADING_TRACK_ANGLE_NOT_PUSHED_BACK -
								  COS_HEADING_TRACK_ANGLE_PUSHED_BACK)),
						  0.f, 1.f));

		return flying_forward_factor * low_ground_speed_factor;
	}

	float adapt_airspeed_setpoint(float dt, float cas_sp, float min_guidance, float wind_speed_n)
	{
		const bool fly_trim_airspeed = !PX4_ISFINITE(cas_sp) || cas_sp <= FLT_EPSILON;
		const float min_perf = perf.getMinimumCalibratedAirspeed(load_factor, flaps_setpoint);
		const float max_perf = perf.getMaximumCalibratedAirspeed();
		const float wind_margin = (fly_trim_airspeed && wind_valid && P("FW_WIND_ARSP_SC") > FLT_EPSILON)
					  ? P("FW_WIND_ARSP_SC") * wind_speed_n : 0.f;
		const float max_airspeed = math::max(max_perf, min_perf);
		const float min_airspeed = math::min(min_perf + wind_margin, max_airspeed);
		const float unconstrained = math::max(fly_trim_airspeed ? perf.getCalibratedTrimAirspeed() : cas_sp, min_guidance);
		const float sp = math::constrain(unconstrained, min_airspeed, max_airspeed);
		const float slewed = PX4_ISFINITE(airspeed_slew.getState()) ? airspeed_slew.update(sp, dt) : airspeed_eas;
		airspeed_slew.setForcedValue(math::constrain(slewed, min_airspeed, max_airspeed));
		return airspeed_slew.getState();
	}

	// Returns the flight phase: 0 unknown, 1 level, 2 climb, 3 descend (flight_phase_estimation_s order).
	int tecs_update(float dt, float alt_sp, float airspeed_sp, float pitch_min, float pitch_max, float thr_min,
			float thr_max, float sink_rate, float climb_rate, bool disable_us, float hgt_rate_sp, uint64_t hrt_now)
	{
		if (is_vtol && (!vtype_fw || in_transition)) {
			airspeed_slew.setForcedValue(NAN);
			return 0;
		}

		const float thr_trim = perf.getTrimThrottle(thr_min, thr_max, airspeed_sp, air_density);
		tecs.set_detect_underspeed_enabled(!disable_us);
		const float airspeed_rate_estimate = 0.f;
		fwref_now = hrt_now;
		tecs.update(TECS::Input {
			.altitude = altitude_msl,
			.altitude_rate = height_rate,
			.altitude_setpoint = alt_sp,
			.altitude_rate_setpoint = hgt_rate_sp,
			.equivalent_airspeed = airspeed_eas,
			.speed_deriv_forward = airspeed_rate_estimate,
			.equivalent_airspeed_setpoint = airspeed_sp,
			.eas_to_tas = eas2tas,
			.throttle_min = thr_min,
			.throttle_max = thr_max,
			.throttle_trim = thr_trim,
			.pitch_min = pitch_min,
			.pitch_max = pitch_max,
			.target_climbrate = climb_rate,
			.target_sinkrate = sink_rate,
		});

		if (!in_transition && vtype_fw) {
			const TECS::DebugOutput &o{tecs.getStatus()};
			const float rad = P("NAV_FW_ALT_RAD");

			if ((fabsf(o.height_rate_reference) < MAX_ALT_REF_RATE_FOR_LEVEL_FLIGHT) &&
			    fabsf(altitude_msl - o.altitude_reference) < rad) {
				return 1;

			} else if (((o.altitude_reference - altitude_msl) >= rad) ||
				   (o.height_rate_reference >= MAX_ALT_REF_RATE_FOR_LEVEL_FLIGHT)) {
				return 2;

			} else if (((altitude_msl - o.altitude_reference) >= rad) ||
				   (o.height_rate_reference <= -MAX_ALT_REF_RATE_FOR_LEVEL_FLIGHT)) {
				return 3;
			}
		}

		return 0;
	}

	Out run(const Inputs &in)
	{
		Out out{};
		out.phase = -1;

		if (in.params_updated) { parameters_update(); }

		// the module only runs a cycle when the local position was updated: always the case in the driver
		lp_z = in.z;
		lp_vx = in.vx;
		lp_vy = in.vy;
		lp_vz = in.vz;
		lp_ref_alt = in.ref_alt;
		lp_evh = in.evh;
		lp_dist_bottom = in.dist_bottom;
		lp_z_global = in.z_global;
		lp_dist_bottom_valid = in.dist_bottom_valid;
		lp_z_reset_counter = (uint8_t)in.z_reset_counter;

		const uint64_t now = in.now;
		const float control_interval = math::constrain((now - last_time_loop_ran) * 1e-6f, 0.001f, 0.1f);
		last_time_loop_ran = now;

		updateControllerConfiguration(in, now);

		tecs.set_speed_weight(lc.speed_weight);
		updateTECSAltTc(checkLowHeight() || lc.enforce_low_height_condition, control_interval);
		tecs.set_altitude_error_time_constant(tecs_alt_tc_slew.getState());

		if (in.air_data_updated) {
			air_density = PX4_ISFINITE(in.rho) ? in.rho : air_density;
			tecs.set_max_climb_rate(perf.getMaximumClimbRate(air_density));
			tecs.set_min_sink_rate(perf.getMinimumSinkRate(air_density));
		}

		if (in.landed_updated) { landed = in.landed; }

		is_vtol = in.is_vtol;
		is_tailsitter = in.tailsitter;
		in_transition = in.in_transition;
		vtype_fw = in.vtype_fw;

		if (in.flaps_updated) { flaps_setpoint = in.flaps; }

		// update_control_state
		{
			float ref_alt{0.f};

			if (lp_z_global && PX4_ISFINITE(lp_ref_alt)) { ref_alt = lp_ref_alt; }

			altitude_msl = -lp_z + ref_alt;
			height_rate = -lp_vz;

			// airspeed
			if (P("FW_USE_AIRSPD") != 0.f && in.asp_updated) {
				if (PX4_ISFINITE(in.cas) && PX4_ISFINITE(in.tas) && !in.asp_synth) {
					time_airspeed_last_valid = in.asp_ts;
					airspeed_eas = in.cas;

					if (fabsf(in.cas) > FLT_EPSILON) {
						eas2tas = constrain(in.tas / in.cas, 0.9f, 2.0f);
					}
				}
			}

			const bool airspeed_valid = (in.hrt_now - time_airspeed_last_valid) < 1000000;

			if (!airspeed_valid) { eas2tas = 1.f; }

			tecs.enable_airspeed(airspeed_valid);

			// attitude
			if (in.att_updated) {
				Dcmf R{Quatf(in.q)};

				if (is_tailsitter) {
					const Dcmf R_offset{Eulerf{0.f, M_PI_2_F, 0.f}};
					R = R * R_offset;
				}

				const Eulerf euler_angles(R);
				yaw = euler_angles.psi();
				load_factor = 1.0f / math::max(cosf(euler_angles.phi()), FLT_EPSILON);
				tecs.set_load_factor(load_factor);
				tecs.set_equivalent_airspeed_min(perf.getMinimumCalibratedAirspeed(load_factor, flaps_setpoint));
				tecs.set_equivalent_airspeed_stall(perf.getCalibratedStallAirspeed(load_factor, flaps_setpoint));
			}

			// wind
			if (in.wind_updated) {
				wind_valid = PX4_ISFINITE(in.wn) && PX4_ISFINITE(in.we);
				time_wind_last_received = now;
				wind_speed(0) = in.wn;
				wind_speed(1) = in.we;

			} else {
				wind_valid = wind_valid && (now - time_wind_last_received) < WIND_EST_TIMEOUT;
			}

			if (!wind_valid) { wind_speed.setZero(); }

			ground_speed = Vector2f(lp_vx, lp_vy);
		}

		if (lp_z_reset_counter != z_reset_counter) {
			tecs.handle_alt_step(altitude_msl, height_rate);
		}

		const bool should_run = (in.cm_position || in.cm_velocity || in.cm_altitude || in.cm_climb_rate) &&
					(in.vtype_fw || in.in_transition);
		int current_phase = 0;

		if (should_run) {
			float pitch_sp{NAN};
			float throttle_sp{NAN};

			if (in.ls_updated) {
				ls_alt = in.ls_alt;
				ls_hrate = in.ls_hrate;
				ls_eas = in.ls_eas;
				ls_pitch = in.ls_pitch;
				ls_thr = in.ls_thr;
			}

			const float airspeed_sp_eas = adapt_airspeed_setpoint(control_interval, ls_eas, min_airspeed_from_guidance,
						      wind_speed.length());
			const float altitude_sp = PX4_ISFINITE(ls_hrate) ? NAN : ls_alt;

			current_phase = tecs_update(control_interval, altitude_sp, airspeed_sp_eas, lc.pitch_min, lc.pitch_max,
						    lc.throttle_min, lc.throttle_max, lc.sink_rate_target, lc.climb_rate_target,
						    lc.disable_underspeed_protection, ls_hrate, in.hrt_now);

			pitch_sp = PX4_ISFINITE(ls_pitch) ? ls_pitch : tecs.get_pitch_setpoint();
			throttle_sp = PX4_ISFINITE(ls_thr) ? ls_thr : tecs.get_throttle_setpoint();
			out.pitch_sp = pitch_sp;
			out.throttle_sp = throttle_sp;
			out.airspeed_sp = airspeed_sp_eas;

			float roll_sp {NAN};

			if (in.lat_updated) {
				lat_course = in.lat_course;
				lat_airspeed_dir = in.lat_airspeed_dir;
				lat_accel = in.lat_accel;
			}

			float airspeed_direction_sp{NAN};
			float lateral_accel_sp {NAN};
			const Vector2f airspeed_vector = ground_speed - wind_speed;

			if (PX4_ISFINITE(lat_course) && !PX4_ISFINITE(lat_airspeed_dir)) {
				const float true_airspeed_sp = airspeed_sp_eas * eas2tas;
				airspeed_direction_sp = course_to_airspeed.mapCourseSetpointToHeadingSetpoint(lat_course, wind_speed,
							true_airspeed_sp);
				const float max_true_airspeed = perf.getMaximumCalibratedAirspeed() * eas2tas;
				min_airspeed_from_guidance = course_to_airspeed.getMinAirspeedForCurrentBearing(lat_course, wind_speed,
							     max_true_airspeed, P("FW_GND_SPD_MIN")) / eas2tas;

			} else if (PX4_ISFINITE(lat_airspeed_dir)) {
				airspeed_direction_sp = lat_airspeed_dir;
				min_airspeed_from_guidance = 0.f;

			} else {
				min_airspeed_from_guidance = 0.f;
			}

			if (PX4_ISFINITE(airspeed_direction_sp)) {
				const float heading = atan2f(airspeed_vector(1), airspeed_vector(0));
				lateral_accel_sp = airspeed_direction_control.controlHeading(airspeed_direction_sp, heading,
						   airspeed_vector.norm());
			}

			if (PX4_ISFINITE(lat_accel)) {
				lateral_accel_sp = PX4_ISFINITE(lateral_accel_sp) ? lateral_accel_sp + lat_accel : lat_accel;
			}

			if (!PX4_ISFINITE(lateral_accel_sp)) { lateral_accel_sp = 0.f; }

			// getCorrectedLateralAccelSetpoint
			can_run_factor = math::constrain(guidanceQuality(), 0.f, 1.f);
			lateral_accel_sp = can_run_factor * lateral_accel_sp;
			lateral_accel_sp = math::constrain(lateral_accel_sp, -lat_accel_max, lat_accel_max);
			roll_sp = atanf(lateral_accel_sp / CONSTANTS_ONE_G);
			out.lateral_accel_sp = lateral_accel_sp;
			out.can_run = can_run_factor;

			float roll_body = PX4_ISFINITE(roll_sp) ? roll_sp : 0.0f;
			float pitch_body = PX4_ISFINITE(pitch_sp) ? pitch_sp : 0.0f;
			float yaw_body = yaw;
			const float thrust_body_x = PX4_ISFINITE(throttle_sp) ? throttle_sp : 0.0f;

			if (in.cm_manual) {
				roll_body = constrain(roll_body, -radians(P("FW_R_LIM")), radians(P("FW_R_LIM")));
				pitch_body = constrain(pitch_body, radians(P("FW_P_LIM_MIN")), radians(P("FW_P_LIM_MAX")));
			}

			const float underspeed_ratio = tecs.get_underspeed_ratio();
			out.underspeed = underspeed_ratio;

			if (underspeed_ratio > FLT_EPSILON) {
				const float roll_limit_normal = radians(P("FW_R_LIM"));
				const float roll_limit = math::lerp(roll_limit_normal,
								    math::min(radians(ROLL_LIMIT_UNDERSPEED), roll_limit_normal), underspeed_ratio);
				roll_body = constrain(roll_body, -roll_limit, roll_limit);
			}

			roll_body = roll_slew.update(roll_body, control_interval);
			out.roll_body = roll_body;
			const Quatf q(Eulerf(roll_body, pitch_body, yaw_body));

			for (int k = 0; k < 4; k++) { out.q[k] = q(k); }

			out.thrust = thrust_body_x;
			out.published = 1;

		} else {
			airspeed_slew.setForcedValue(NAN);
		}

		out.yaw = yaw;
		out.phase = current_phase;
		out.alt_tc = tecs.get_altitude_error_time_constant();
		z_reset_counter = lp_z_reset_counter;
		return out;
	}
};

static void record_inputs(Row &r, const Inputs &in, const Lat &lat)
{
	for (const char *n : kModuleParams) { r.f(n, lat.p.at(n)); }

	for (const char *n : kPerf) { r.f(n, lat.p.at(n)); }

	r.i("now", (long long)in.now);
	r.i("hrt_now", (long long)in.hrt_now);
	r.f("z", in.z); r.f("vx", in.vx); r.f("vy", in.vy); r.f("vz", in.vz); r.f("ref_alt", in.ref_alt);
	r.f("evh", in.evh); r.f("dist_bottom", in.dist_bottom);
	r.i("z_global", in.z_global); r.i("dist_bottom_valid", in.dist_bottom_valid);
	r.i("z_reset_counter", in.z_reset_counter);
	r.i("air_data_updated", in.air_data_updated); r.f("rho", in.rho);
	r.i("landed_updated", in.landed_updated); r.i("landed", in.landed);
	r.i("vtype_fw", in.vtype_fw); r.i("in_transition", in.in_transition); r.i("is_vtol", in.is_vtol);
	r.i("tailsitter", in.tailsitter);
	r.i("cm_position", in.cm_position); r.i("cm_velocity", in.cm_velocity); r.i("cm_altitude", in.cm_altitude);
	r.i("cm_climb_rate", in.cm_climb_rate); r.i("cm_manual", in.cm_manual);
	r.i("flaps_updated", in.flaps_updated); r.f("flaps", in.flaps);
	r.i("att_updated", in.att_updated);

	for (int k = 0; k < 4; k++) { r.f((std::string("q") + std::to_string(k)).c_str(), in.q[k]); }

	r.i("asp_updated", in.asp_updated); r.f("cas", in.cas); r.f("tas", in.tas); r.i("asp_synth", in.asp_synth);
	r.i("asp_ts", (long long)in.asp_ts);
	r.i("wind_updated", in.wind_updated); r.f("wn", in.wn); r.f("we", in.we);
	r.i("ls_updated", in.ls_updated); r.f("ls_alt", in.ls_alt); r.f("ls_hrate", in.ls_hrate); r.f("ls_eas", in.ls_eas);
	r.f("ls_pitch", in.ls_pitch); r.f("ls_thr", in.ls_thr);
	r.i("lat_updated", in.lat_updated); r.f("lat_course", in.lat_course); r.f("lat_airspeed_dir", in.lat_airspeed_dir);
	r.f("lat_accel", in.lat_accel);
	r.i("lcfg_updated", in.lcfg_updated); r.i("lcfg_ever", in.lcfg_ever);
	r.f("lcfg_pitch_min", in.lcfg_pitch_min); r.f("lcfg_pitch_max", in.lcfg_pitch_max);
	r.f("lcfg_thr_min", in.lcfg_thr_min); r.f("lcfg_thr_max", in.lcfg_thr_max); r.f("lcfg_climb", in.lcfg_climb);
	r.f("lcfg_sink", in.lcfg_sink); r.f("lcfg_weight", in.lcfg_weight); r.i("lcfg_enforce", in.lcfg_enforce);
	r.i("lcfg_disable_us", in.lcfg_disable_us);
	r.i("latcfg_updated", in.latcfg_updated); r.i("latcfg_ever", in.latcfg_ever); r.f("latcfg_accel_max", in.latcfg_accel_max);
	r.i("params_updated", in.params_updated);
}

static void default_params(Lat &lat)
{
	lat.p.clear();
	// the defaults come from PX4's generated table through the stub; then rc_cessna style overrides
	for (const char *n : kModuleParams) { lat.p[n] = fwref_param(n); }

	for (const char *n : kPerf) { lat.p[n] = fwref_param(n); }
}

static void randomise_params(Lat &lat, int variant)
{
	auto &p = lat.p;

	if (variant == 0) {
		p["FW_AIRSPD_MIN"] = 10.f; p["FW_AIRSPD_TRIM"] = 15.f; p["FW_AIRSPD_MAX"] = 20.f; p["FW_AIRSPD_STALL"] = 7.f;
		p["FW_T_CLMB_MAX"] = 5.f; p["FW_T_SINK_MAX"] = 3.5f; p["FW_T_SINK_MIN"] = 3.f;
		p["NPFG_PERIOD"] = 12.f; p["FW_PSP_OFF"] = 0.f; p["FW_P_LIM_MIN"] = -15.f;
		return;
	}

	p["FW_AIRSPD_MIN"] = uni(8.f, 14.f);
	p["FW_AIRSPD_TRIM"] = uni(p["FW_AIRSPD_MIN"] + 1.f, 22.f);
	p["FW_AIRSPD_MAX"] = uni(p["FW_AIRSPD_TRIM"] + 2.f, 30.f);
	p["FW_AIRSPD_STALL"] = uni(5.f, p["FW_AIRSPD_MIN"]);
	p["FW_T_CLMB_MAX"] = uni(2.f, 8.f);
	p["FW_T_SINK_MIN"] = uni(1.f, 3.f);
	p["FW_T_SINK_MAX"] = uni(3.f, 6.f);
	p["FW_R_LIM"] = uni(25.f, 60.f);
	p["FW_P_LIM_MAX"] = uni(10.f, 40.f);
	p["FW_P_LIM_MIN"] = -uni(5.f, 30.f);
	p["FW_PN_R_SLEW_MAX"] = uni(0.f, 90.f);
	p["FW_T_ALT_TC"] = uni(2.f, 10.f);
	p["FW_LND_THRTC_SC"] = uni(0.5f, 1.2f);
	p["FW_T_THR_LOW_HGT"] = coin(0.5f) ? -1.f : uni(5.f, 30.f);
	p["FW_WIND_ARSP_SC"] = coin(0.5f) ? 0.f : uni(0.f, 1.f);
	p["FW_GND_SPD_MIN"] = uni(0.f, 8.f);
	p["NPFG_DAMPING"] = uni(0.5f, 1.f);
	p["NPFG_PERIOD"] = uni(6.f, 20.f);
	p["FW_THR_MAX"] = uni(0.7f, 1.f);
	p["FW_THR_MIN"] = uni(0.f, 0.2f);
	p["FW_T_SPDWEIGHT"] = uni(0.f, 2.f);
	p["FW_USE_AIRSPD"] = coin(0.9f) ? 1.f : 0.f;
	p["FW_T_CLMB_R_SP"] = uni(1.f, 5.f);
	p["FW_T_SINK_R_SP"] = uni(1.f, 4.f);

	if (variant == 3) {
		p["WEIGHT_BASE"] = 10.f;
		p["WEIGHT_GROSS"] = uni(6.f, 18.f);
		p["FW_SERVICE_CEIL"] = uni(2000.f, 6000.f);
		p["FW_THR_ASPD_MIN"] = 0.4f;
		p["FW_THR_ASPD_MAX"] = 0.85f;
	}
}

static void gen_lat(FILE *fp, int rows, int variant)
{
	static const char *names[] = {"cessna", "random", "wind", "weight"};
	fprintf(fp, "S flat %s\n", names[variant]);
	fwref_params.clear();
	Lat *lat = new Lat();
	default_params(*lat);
	randomise_params(*lat, variant);
	lat->init();

	uint64_t now = 5000000 + pick(1000000);
	uint64_t asp_ts = now;
	float z = -uni(30.f, 200.f), vx = uni(10.f, 15.f), vy = uni(-3.f, 3.f), vz = 0.f;
	float cas = lat->p.at("FW_AIRSPD_TRIM");
	float yaw = uni(-3.1f, 3.1f), roll = 0.f, pitch = 0.f;
	float wn = 0.f, we = 0.f;
	bool lcfg_ever = false, latcfg_ever = false;
	Inputs in{};
	bool first = true;
	float ls_alt = -z + uni(-20.f, 20.f), ls_eas = coin(0.5f) ? NAN : lat->p.at("FW_AIRSPD_TRIM");

	for (int r = 0; r < rows; r++) {
		const uint64_t step = coin(0.02f) ? (uint64_t)pick(200000) : 10000 + (uint64_t)pick(8001);
		now += step;
		in.now = now;
		in.hrt_now = now + (uint64_t)pick(3000);

		z = math::constrain(z + vz * step * 1e-6f + uni(-0.1f, 0.1f), -400.f, 5.f);
		vz = math::constrain(vz * 0.95f + uni(-0.3f, 0.3f), -4.f, 4.f);
		vx = math::constrain(vx + uni(-0.2f, 0.2f), -3.f, 25.f);
		vy = math::constrain(vy + uni(-0.2f, 0.2f), -8.f, 8.f);
		roll = math::constrain(roll + uni(-0.05f, 0.05f), -1.2f, 1.2f);
		pitch = math::constrain(pitch + uni(-0.02f, 0.02f), -0.6f, 0.6f);
		yaw = matrix::wrap_pi(yaw + uni(-0.03f, 0.03f));

		if (variant == 2 && coin(0.05f)) { wn = uni(-8.f, 8.f); we = uni(-8.f, 8.f); }

		in.z = z; in.vx = vx; in.vy = vy; in.vz = vz;
		in.ref_alt = coin(0.5f) ? 400.f : (coin(0.2f) ? NAN : 0.f);
		in.z_global = coin(0.8f);
		in.evh = coin(0.1f) ? 0.1f : uni(0.2f, 2.f);
		in.dist_bottom = uni(0.f, 60.f);
		in.dist_bottom_valid = coin(0.7f);
		in.z_reset_counter = coin(0.01f) ? ((int)(lat->z_reset_counter) + 1) & 0xff : lat->lp_z_reset_counter;
		in.air_data_updated = coin(0.05f);
		in.rho = coin(0.1f) ? NAN : uni(0.9f, 1.3f);
		in.landed_updated = coin(0.05f);
		in.landed = coin(0.2f);
		in.is_vtol = variant >= 2 ? coin(0.3f) : 0;
		in.vtype_fw = coin(0.9f);
		in.in_transition = in.is_vtol ? coin(0.3f) : 0;
		in.tailsitter = variant == 3 ? coin(0.3f) : 0;
		in.cm_position = coin(0.8f);
		in.cm_velocity = coin(0.8f);
		in.cm_altitude = coin(0.5f);
		in.cm_climb_rate = coin(0.5f);
		in.cm_manual = coin(0.2f);
		in.flaps_updated = coin(0.05f);
		in.flaps = coin(0.5f) ? 0.f : uni(0.f, 1.f);
		in.att_updated = coin(0.8f);
		const double rd = roll, pd = pitch, yd = yaw;
		const double cr = cos(rd / 2), sr = sin(rd / 2), cp = cos(pd / 2), sp = sin(pd / 2), cy = cos(yd / 2), sy = sin(yd / 2);
		Quatf qa((float)(cr * cp * cy + sr * sp * sy), (float)(sr * cp * cy - cr * sp * sy),
			 (float)(cr * sp * cy + sr * cp * sy), (float)(cr * cp * sy - sr * sp * cy));
		qa.normalize();

		for (int k = 0; k < 4; k++) { in.q[k] = qa(k); }

		cas = math::constrain(cas + uni(-0.3f, 0.3f), 2.f, 30.f);
		in.asp_updated = coin(0.7f);
		in.cas = coin(0.03f) ? NAN : cas;
		in.tas = coin(0.03f) ? NAN : cas * uni(1.f, 1.2f);

		if (coin(0.02f)) { in.cas = uni(-0.0001f, 0.0001f); }

		in.asp_synth = coin(0.05f);

		if (in.asp_updated && !in.asp_synth && PX4_ISFINITE(in.cas) && PX4_ISFINITE(in.tas)) { asp_ts = in.hrt_now; }

		in.asp_ts = coin(0.9f) ? asp_ts : in.hrt_now;
		in.wind_updated = variant == 2 ? coin(0.3f) : coin(0.02f);
		in.wn = coin(0.03f) ? NAN : wn;
		in.we = we;
		in.ls_updated = coin(0.2f);

		if (in.ls_updated) {
			ls_alt = coin(0.1f) ? NAN : -z + uni(-40.f, 40.f);
			ls_eas = coin(0.4f) ? NAN : uni(5.f, 25.f);
		}

		in.ls_alt = ls_alt;
		in.ls_hrate = coin(0.1f) ? uni(-3.f, 3.f) : NAN;
		in.ls_eas = ls_eas;
		in.ls_pitch = coin(0.05f) ? uni(-0.3f, 0.3f) : NAN;
		in.ls_thr = coin(0.05f) ? uni(0.f, 1.f) : NAN;
		in.lat_updated = coin(0.3f);
		in.lat_course = coin(0.7f) ? uni(-3.14f, 3.14f) : NAN;
		in.lat_airspeed_dir = coin(0.15f) ? uni(-3.14f, 3.14f) : NAN;
		in.lat_accel = coin(0.2f) ? uni(-3.f, 3.f) : NAN;
		in.lcfg_updated = coin(0.05f);

		if (in.lcfg_updated) { lcfg_ever = true; }

		in.lcfg_ever = lcfg_ever;
		in.lcfg_pitch_min = coin(0.3f) ? NAN : uni(-0.5f, 0.1f);
		in.lcfg_pitch_max = coin(0.3f) ? NAN : uni(-0.1f, 0.6f);
		in.lcfg_thr_min = coin(0.3f) ? NAN : uni(0.f, 0.3f);
		in.lcfg_thr_max = coin(0.3f) ? NAN : uni(0.5f, 1.f);
		in.lcfg_climb = coin(0.3f) ? NAN : uni(-1.f, 6.f);
		in.lcfg_sink = coin(0.3f) ? NAN : uni(-1.f, 5.f);
		in.lcfg_weight = coin(0.3f) ? NAN : uni(-0.5f, 2.5f);
		in.lcfg_enforce = coin(0.2f);
		in.lcfg_disable_us = coin(0.2f);
		in.latcfg_updated = coin(0.05f);

		if (in.latcfg_updated) { latcfg_ever = true; }

		in.latcfg_ever = latcfg_ever;
		in.latcfg_accel_max = coin(0.2f) ? NAN : (coin(0.1f) ? -1.f : uni(1.f, 12.f));
		in.params_updated = first || coin(0.01f);

		if (in.params_updated && !first) { randomise_params(*lat, variant == 0 ? 1 : variant); }

		Row row;
		record_inputs(row, in, *lat);
		const Out o = lat->run(in);

		for (int k = 0; k < 4; k++) { row.of((std::string("oq") + std::to_string(k)).c_str(), o.q[k]); }

		row.of("thrust", o.thrust);
		row.of("lat_accel_sp", o.lateral_accel_sp);
		row.of("can_run", o.can_run);
		row.of("pitch_sp", o.pitch_sp);
		row.of("throttle_sp", o.throttle_sp);
		row.of("airspeed_sp", o.airspeed_sp);
		row.of("underspeed", o.underspeed);
		row.of("alt_tc", o.alt_tc);
		row.of("roll_body", o.roll_body);
		row.oi("published", o.published);
		row.oi("phase", o.phase);
		row.of("yaw", o.yaw);
		row.write(fp, first);
		first = false;
	}

	delete lat;
}

int main(int argc, char *argv[])
{
	if (argc >= 4 && !strcmp(argv[1], "gen")) {
		const std::string dir = argv[2];
		const int rows = atoi(argv[3]);
		FILE *fp = fopen((dir + "/flat.txt").c_str(), "w");

		if (!fp) { fprintf(stderr, "cannot write into %s\n", dir.c_str()); return 1; }

		for (int v = 0; v < 4; v++) { gen_lat(fp, rows, v); }

		fclose(fp);
		return 0;
	}

	fprintf(stderr, "usage: fwlat gen <dir> <rows>\n");
	return 2;
}
