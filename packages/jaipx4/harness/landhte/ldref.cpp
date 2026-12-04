// Runs PX4's MulticopterLandDetector, MulticopterHoverThrustEstimator and ZeroOrderHoverThrustEkf on event files
// (harness uORB, parameter table, settable clock). `gen <dir> [tick_us] [scale]` writes the scenarios with PX4's
// outputs; `run <events> <out>` replays one event file (a ULog replay) and writes it back with the outputs.
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <land_detector/MulticopterLandDetector.h>
#include <mc_hover_thrust_estimator/MulticopterHoverThrustEstimator.hpp>
#include <mc_hover_thrust_estimator/zero_order_hover_thrust_ekf.hpp>

#undef param_get

ORB_DEFINE(actuator_armed, struct actuator_armed_s, 0, 0u, 0, 1);
ORB_DEFINE(parameter_update, struct parameter_update_s, 0, 0u, 0, 1);
ORB_DEFINE(sensor_selection, struct sensor_selection_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_acceleration, struct vehicle_acceleration_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_angular_velocity, struct vehicle_angular_velocity_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_imu_status, struct vehicle_imu_status_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_land_detected, struct vehicle_land_detected_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_local_position, struct vehicle_local_position_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_status, struct vehicle_status_s, 0, 0u, 0, 1);
ORB_DEFINE(hover_thrust_estimate, struct hover_thrust_estimate_s, 0, 0u, 0, 1);
ORB_DEFINE(trajectory_setpoint, struct trajectory_setpoint_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_control_mode, struct vehicle_control_mode_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_thrust_setpoint, struct vehicle_thrust_setpoint_s, 0, 0u, 0, 1);
ORB_DEFINE(takeoff_status, struct takeoff_status_s, 0, 0u, 0, 1);
ORB_DEFINE(vehicle_attitude, struct vehicle_attitude_s, 0, 0u, 0, 1);
ORB_DEFINE(control_allocator_status, struct control_allocator_status_s, 0, 0u, 0, 1);

static hrt_abstime g_now = 0;

struct ParamDef {
	const char *name;
	param_t handle;
	bool is_int;
	double value;
};

static ParamDef g_params[] = {
	{"LNDMC_Z_VEL_MAX", (param_t)px4::params::LNDMC_Z_VEL_MAX, false, 0.25},
	{"LNDMC_XY_VEL_MAX", (param_t)px4::params::LNDMC_XY_VEL_MAX, false, 1.5},
	{"LNDMC_ROT_MAX", (param_t)px4::params::LNDMC_ROT_MAX, false, 20.0},
	{"LNDMC_ALT_GND", (param_t)px4::params::LNDMC_ALT_GND, false, 2.0},
	{"LND_FLIGHT_T_HI", (param_t)px4::params::LND_FLIGHT_T_HI, true, 0},
	{"LND_FLIGHT_T_LO", (param_t)px4::params::LND_FLIGHT_T_LO, true, 0},
	{"MPC_THR_MIN", (param_t)px4::params::MPC_THR_MIN, false, 0.12},
	{"MPC_THR_HOVER", (param_t)px4::params::MPC_THR_HOVER, false, 0.6},
	{"MPC_MANTHR_MIN", (param_t)px4::params::MPC_MANTHR_MIN, false, 0.08},
	{"MPC_LAND_SPEED", (param_t)px4::params::MPC_LAND_SPEED, false, 0.7},
	{"MPC_LAND_CRWL", (param_t)px4::params::MPC_LAND_CRWL, false, 0.3},
	{"HTE_HT_NOISE", (param_t)px4::params::HTE_HT_NOISE, false, 0.0036},
	{"HTE_ACC_GATE", (param_t)px4::params::HTE_ACC_GATE, false, 3.0},
	{"HTE_HT_ERR_INIT", (param_t)px4::params::HTE_HT_ERR_INIT, false, 0.1},
	{"HTE_THR_RANGE", (param_t)px4::params::HTE_THR_RANGE, false, 0.2},
	{"HTE_VXY_THR", (param_t)px4::params::HTE_VXY_THR, false, 10.0},
	{"HTE_VZ_THR", (param_t)px4::params::HTE_VZ_THR, false, 2.0},
};

static std::map<param_t, double> g_values;

static void reset_params()
{
	g_values.clear();

	for (const ParamDef &p : g_params) { g_values[p.handle] = p.value; }
}

static const ParamDef *param_def(param_t h)
{
	for (const ParamDef &p : g_params) {
		if (p.handle == h) { return &p; }
	}

	return nullptr;
}

extern "C" {

hrt_abstime hrt_absolute_time(void) { return g_now; }
hrt_abstime hrt_elapsed_time(const hrt_abstime *then) { return g_now - *then; }

param_t param_find(const char *name)
{
	for (const ParamDef &p : g_params) {
		if (strcmp(p.name, name) == 0) { return p.handle; }
	}

	return PARAM_INVALID;
}

int param_get(param_t param, void *val)
{
	const ParamDef *d = param_def(param);

	if (!d) { return -1; }

	if (d->is_int) {
		*static_cast<int32_t *>(val) = (int32_t)g_values[param];

	} else {
		*static_cast<float *>(val) = (float)g_values[param];
	}

	return 0;
}

int param_get_mark_used(param_t param, void *val) { return param_get(param, val); }

int param_set_no_notification(param_t param, const void *val)
{
	const ParamDef *d = param_def(param);

	if (!d) { return -1; }

	g_values[param] = d->is_int ? *static_cast<const int32_t *>(val) : *static_cast<const float *>(val);
	return 0;
}

int param_set(param_t param, const void *val) { return param_set_no_notification(param, val); }
const char *param_name(param_t param) { return "ldref"; }
param_type_t param_type(param_t param) { return PARAM_TYPE_FLOAT; }

perf_counter_t perf_alloc(enum perf_counter_type type, const char *name) { return nullptr; }
void perf_free(perf_counter_t handle) {}
void perf_begin(perf_counter_t handle) {}
void perf_end(perf_counter_t handle) {}
void perf_print_counter(perf_counter_t handle) {}

void px4_log_modulename(int level, const char *module_name, const char *fmt, ...) {}
void px4_log_error(const char *module, const char *fmt, ...) {}
void px4_log_warn(const char *module, const char *fmt, ...) {}
void PRINT_MODULE_DESCRIPTION(const char *description) {}
void PRINT_MODULE_USAGE_NAME(const char *executable_name, const char *category) {}
void PRINT_MODULE_USAGE_COMMAND_DESCR(const char *name, const char *description) {}

}

int ModuleBase::main(Descriptor &desc, int argc, char *argv[]) { return 0; }
void ModuleBase::exit_and_cleanup(Descriptor &desc) {}
int ModuleBase::print_status() { return 0; }

namespace land_detector
{
int LandDetector::task_spawn(int argc, char *argv[]) { return 0; }
int LandDetector::print_usage(const char *reason) { return 0; }
int LandDetector::print_status() { return 0; }
}

static bool g_in_run = false;
static bool g_ld_pub = false;
static bool g_hte_pub = false;
static vehicle_land_detected_s g_ld_last{};
static hover_thrust_estimate_s g_hte_last{};

static void on_publish(const orb_metadata *meta, const void *data)
{
	if (!g_in_run) { return; }

	if (meta == ORB_ID(vehicle_land_detected)) {
		g_ld_pub = true;
		memcpy(&g_ld_last, data, sizeof(g_ld_last));

	} else if (meta == ORB_ID(hover_thrust_estimate)) {
		g_hte_pub = true;
		memcpy(&g_hte_last, data, sizeof(g_hte_last));
	}
}

template<typename T>
static void publish(const orb_metadata *meta, const T &msg, uint8_t instance = 0)
{
	uORB::harness_publish(meta, instance, &msg, sizeof(T));
}

static std::string fmt(const char *f, ...)
{
	char buf[512];
	va_list a;
	va_start(a, f);
	vsnprintf(buf, sizeof(buf), f, a);
	va_end(a);
	return buf;
}

static std::string g9(float v)
{
	for (int p = 1; p < 9; p++) {
		const std::string s = fmt("%.*g", p, (double)v);

		if (strtof(s.c_str(), nullptr) == v) { return s; }
	}

	return fmt("%.9g", (double)v);
}

struct Exec {
	land_detector::MulticopterLandDetector *ld{nullptr};
	MulticopterHoverThrustEstimator *hte{nullptr};
	ZeroOrderHoverThrustEkf ekf{};
	std::vector<std::string> out;

	~Exec()
	{
		delete ld;
		delete hte;
	}

	void start()
	{
		if (!ld) {
			ld = new land_detector::MulticopterLandDetector();
			hte = new MulticopterHoverThrustEstimator();
		}
	}

	void ekf_state()
	{
		out.push_back("S " + g9(ekf.getHoverThrustEstimate()) + " " + g9(ekf.getHoverThrustEstimateVar()) + " "
			      + g9(ekf.getInnovation()) + " " + g9(ekf.getInnovationVar()) + " "
			      + g9(ekf.getInnovationTestRatio()) + " " + g9(ekf.getAccelNoiseVar()));
	}

	void line(const std::string &l)
	{
		if (l[0] == 'L' || l[0] == 'H' || l[0] == 'S') { return; }

		out.push_back(l);
		std::istringstream s(l);
		std::string tag;
		s >> tag;
		auto F = [&]() { std::string w; s >> w; return strtof(w.c_str(), nullptr); };
		auto U = [&]() { std::string w; s >> w; return (uint64_t)strtoull(w.c_str(), nullptr, 10); };
		auto B = [&]() { std::string w; s >> w; return w == "1"; };

		if (tag == "P") {
			std::string name;
			double v;
			s >> name >> v;

			for (ParamDef &p : g_params) {
				if (name == p.name) { g_values[p.handle] = v; }
			}

			return;
		}

		if (tag == "E") {
			std::string op;
			s >> op;

			if (op == "p") { ekf.predict(F()); }
			else if (op == "f") { float a = F(); ekf.fuseAccZ(a, F()); }
			else if (op == "h") { ekf.setHoverThrust(F()); }
			else if (op == "n") { ekf.setProcessNoiseStdDev(F()); }
			else if (op == "s") { ekf.setMeasurementNoiseScale(F()); }
			else if (op == "e") { ekf.setHoverThrustStdDev(F()); }
			else if (op == "g") { ekf.setAccelInnovGate(F()); }
			else if (op == "mn") { ekf.setMinHoverThrust(F()); }
			else if (op == "mx") { ekf.setMaxHoverThrust(F()); }
			else if (op == "r") { ekf.resetAccelNoise(); }

			ekf_state();
			return;
		}

		start();

		if (tag == "t") {
			g_now = U();

		} else if (tag == "lp") {
			vehicle_local_position_s m{};
			m.timestamp = U();
			m.timestamp_sample = U();
			m.vx = F(); m.vy = F(); m.vz = F(); m.z_deriv = F(); m.az = F(); m.evh = F(); m.dist_bottom = F();
			m.dist_bottom_sensor_bitfield = (uint8_t)U();
			m.xy_valid = B(); m.z_valid = B(); m.v_xy_valid = B(); m.v_z_valid = B();
			m.dist_bottom_valid = B(); m.dead_reckoning = B();
			publish(ORB_ID(vehicle_local_position), m);

		} else if (tag == "av") {
			vehicle_angular_velocity_s m{};
			m.timestamp = g_now;
			m.timestamp_sample = U();
			m.xyz[0] = F(); m.xyz[1] = F(); m.xyz[2] = F();
			publish(ORB_ID(vehicle_angular_velocity), m);

		} else if (tag == "ac") {
			vehicle_acceleration_s m{};
			m.timestamp = g_now;
			m.timestamp_sample = U();
			m.xyz[0] = F(); m.xyz[1] = F(); m.xyz[2] = F();
			publish(ORB_ID(vehicle_acceleration), m);

		} else if (tag == "ts") {
			vehicle_thrust_setpoint_s m{};
			m.timestamp = U();
			m.timestamp_sample = m.timestamp;
			m.xyz[0] = F(); m.xyz[1] = F(); m.xyz[2] = F();
			publish(ORB_ID(vehicle_thrust_setpoint), m);

		} else if (tag == "aa") {
			actuator_armed_s m{};
			m.timestamp = g_now;
			m.armed = B();
			publish(ORB_ID(actuator_armed), m);

		} else if (tag == "vs") {
			vehicle_status_s m{};
			m.timestamp = g_now;
			m.arming_state = (uint8_t)U();
			publish(ORB_ID(vehicle_status), m);

		} else if (tag == "cm") {
			vehicle_control_mode_s m{};
			m.timestamp = g_now;
			m.flag_control_climb_rate_enabled = B();
			publish(ORB_ID(vehicle_control_mode), m);

		} else if (tag == "tr") {
			trajectory_setpoint_s m{};
			m.timestamp = g_now;
			m.velocity[0] = NAN; m.velocity[1] = NAN;
			m.velocity[2] = F();
			publish(ORB_ID(trajectory_setpoint), m);

		} else if (tag == "to") {
			takeoff_status_s m{};
			m.timestamp = g_now;
			m.takeoff_state = (uint8_t)U();
			publish(ORB_ID(takeoff_status), m);

		} else if (tag == "is") {
			vehicle_imu_status_s m{};
			m.timestamp = U();
			m.gyro_vibration_metric = F();
			m.accel_vibration_metric = F();
			publish(ORB_ID(vehicle_imu_status), m);

		} else if (tag == "at") {
			vehicle_attitude_s m{};
			m.timestamp = U();
			m.timestamp_sample = m.timestamp;
			m.q[0] = F(); m.q[1] = F(); m.q[2] = F(); m.q[3] = F();
			publish(ORB_ID(vehicle_attitude), m);

		} else if (tag == "ca") {
			control_allocator_status_s m{};
			m.timestamp = g_now;
			m.unallocated_thrust[0] = F(); m.unallocated_thrust[1] = F(); m.unallocated_thrust[2] = F();
			publish(ORB_ID(control_allocator_status), m);

		} else if (tag == "hx") {
			hover_thrust_estimate_s m{};
			m.timestamp = U();
			m.hover_thrust = F();
			m.valid = B();
			publish(ORB_ID(hover_thrust_estimate), m);

		} else if (tag == "lx") {
			vehicle_land_detected_s m{};
			m.timestamp = g_now;
			m.landed = B();
			publish(ORB_ID(vehicle_land_detected), m);

		} else if (tag == "rl") {
			g_in_run = true;
			g_ld_pub = false;
			((px4::WorkItem *)ld)->Run();
			g_in_run = false;
			const vehicle_land_detected_s &d = g_ld_last;
			out.push_back(g_ld_pub ? fmt("L 1 %" PRIu64 " %d %d %d %d %d %d %d %d %d %d %d %d", d.timestamp,
						     d.freefall, d.ground_contact, d.maybe_landed, d.landed, d.in_ground_effect, d.in_descend,
						     d.has_low_throttle, d.vertical_movement, d.horizontal_movement, d.rotational_movement,
						     d.close_to_ground_or_skipped_check, d.at_rest) : std::string("L 0"));

		} else if (tag == "rh") {
			g_in_run = true;
			g_hte_pub = false;
			((px4::WorkItem *)hte)->Run();
			g_in_run = false;
			const hover_thrust_estimate_s &h = g_hte_last;
			out.push_back(g_hte_pub ? fmt("H 1 %" PRIu64 " %" PRIu64 " ", h.timestamp, h.timestamp_sample) + g9(h.hover_thrust)
				      + " " + g9(h.hover_thrust_var) + " " + g9(h.accel_innov) + " " + g9(h.accel_innov_var) + " "
				      + g9(h.accel_innov_test_ratio) + " " + g9(h.accel_noise_var) + (h.valid ? " 1" : " 0")
				      : std::string("H 0"));
		}
	}
};

static void execute(const std::vector<std::string> &lines, const std::string &path)
{
	reset_params();
	uORB::harness_store().clear();
	uORB::harness_hook() = on_publish;
	g_now = 0;
	g_ld_last = {};
	g_hte_last = {};
	Exec e;

	for (const std::string &l : lines) {
		if (!l.empty()) { e.line(l); }
	}

	FILE *f = fopen(path.c_str(), "w");

	for (const std::string &l : e.out) { fprintf(f, "%s\n", l.c_str()); }

	fclose(f);
}

static constexpr float G = 9.80665f;

// Synthetic multicopter: commanded vertical acceleration through a true hover thrust, ground contact, noise.
struct Scenario {
	std::vector<std::string> L;
	std::mt19937_64 rng;
	std::normal_distribution<float> nd{0.f, 1.f};
	std::uniform_real_distribution<float> ud{0.f, 1.f};
	uint64_t now;
	uint64_t tick;

	float vx{0}, vy{0}, vz{0}, z{0}, ground_z{0}, dist_offset{0.1f};
	float thr{0}, hover_true{0.6f}, tilt{0.05f}, ux{0}, uz{0};
	float vz_sp{NAN};
	float acc_noise{0.3f}, gyro_noise{0.01f}, vel_noise{0.02f}, az_noise{0.4f};
	float accel_scale{1.f};
	float evh{0.2f};
	float vib_g{0.001f}, vib_a{0.1f};
	bool armed{false}, climb{true}, on_ground{true};
	bool lpos{true}, xy_valid{true}, z_valid{true}, v_xy_valid{true}, v_z_valid{true}, dist_valid{true}, dead{false};
	int bitfield{1};
	int takeoff{1};
	int64_t lpos_skew{0}, acc_skew{0};
	float nan_az{0}, nan_thr{0}, nan_vz{0};
	int ld_every{1};
	int ticks{0};

	Scenario(uint64_t seed, uint64_t tick_us, uint64_t t0) : rng(seed), now(t0), tick(tick_us) {}

	void emit(const std::string &s) { L.push_back(s); }
	float n(float s) { return roundf(nd(rng) * s * 1000.f) / 1000.f; }
	bool chance(float p) { return ud(rng) < p; }

	void set_armed(bool a)
	{
		armed = a;
		emit(fmt("aa %d", a));
		emit(fmt("vs %d", a ? 2 : 1));
	}

	void set_climb(bool c)
	{
		climb = c;
		emit(fmt("cm %d", c));
	}

	void set_takeoff(int s)
	{
		takeoff = s;
		emit(fmt("to %d", s));
	}

	void set_vz_sp(float v)
	{
		vz_sp = v;
		emit("tr " + g9(v));
	}

	// Thrust for a commanded upward acceleration, then the physics of one tick.
	void fly(float acc_up_cmd)
	{
		if (armed) { thr = hover_true * (1.f + acc_up_cmd / G); }

		step();
	}

	void step()
	{
		const float dt = tick * 1e-6f;
		float acc_up = armed ? G * thr * cosf(tilt) / hover_true - G : -G;

		if (on_ground && acc_up <= 0.f) {
			acc_up = 0.f;
			vz = 0.f;

		} else {
			on_ground = false;
			vz -= acc_up * dt;
			z += vz * dt;

			if (z >= ground_z) {
				z = ground_z;
				vz = 0.f;
				on_ground = true;
			}
		}

		now += tick;
		ticks++;
		emit(fmt("t %" PRIu64, now));
		const float sf = (acc_up + G) * accel_scale;
		emit(fmt("ac %" PRIu64 " ", now + acc_skew) + g9(n(acc_noise)) + " " + g9(n(acc_noise)) + " " + g9(-sf + n(acc_noise)));
		emit(fmt("av %" PRIu64 " ", now) + g9(n(gyro_noise)) + " " + g9(n(gyro_noise)) + " " + g9(n(gyro_noise)));
		const float tz = nan_thr != 0.f ? NAN : -thr;
		emit(fmt("ts %" PRIu64 " ", now) + g9(0.f) + " " + g9(thr * sinf(tilt)) + " " + g9(tz));
		const float c = cosf(tilt * 0.5f), s = sinf(tilt * 0.5f);
		emit(fmt("at %" PRIu64 " ", now) + g9(c) + " " + g9(s) + " " + g9(0.f) + " " + g9(0.f));
		emit("ca " + g9(ux) + " " + g9(0.f) + " " + g9(uz));

		if (ticks % 50 == 0) { emit(fmt("is %" PRIu64 " ", now) + g9(vib_g) + " " + g9(vib_a)); }

		if (lpos) {
			const float vzm = nan_vz != 0.f ? NAN : vz + n(vel_noise);
			const float az = nan_az != 0.f ? NAN : -acc_up + n(az_noise);
			emit(fmt("lp %" PRIu64 " %" PRIu64 " ", now + lpos_skew, now + lpos_skew) + g9(vx + n(vel_noise)) + " "
			     + g9(vy + n(vel_noise)) + " " + g9(vzm) + " " + g9(vz + n(vel_noise)) + " " + g9(az) + " " + g9(evh)
			     + " " + g9(ground_z - z + dist_offset + n(0.01f)) + fmt(" %d %d %d %d %d %d %d", bitfield, xy_valid,
					     z_valid, v_xy_valid, v_z_valid, dist_valid, dead));
			emit("rh");
		}

		if (ticks % ld_every == 0) { emit("rl"); }
	}

	void hold(float seconds, float acc_up_cmd = 0.f)
	{
		for (int i = 0; i < std::max(1, (int)(seconds * 1e6f / tick)); i++) { fly(acc_up_cmd); }
	}

	void idle(float seconds)
	{
		for (int i = 0; i < std::max(1, (int)(seconds * 1e6f / tick)); i++) { step(); }
	}

	// Velocity loop: track vz_target with a first-order response.
	void track(float seconds, float vz_target, float gain = 2.f)
	{
		for (int i = 0; i < std::max(1, (int)(seconds * 1e6f / tick)); i++) { fly(-(vz_target - vz) * gain); }
	}
};

static std::vector<std::string> ld_flight(uint64_t tick, float scale)
{
	Scenario s(1, tick, 500000);
	s.ld_every = tick >= 20000 ? 1 : 20000 / tick;
	s.set_climb(true);
	s.set_takeoff(1);
	s.hold(2.f * scale);
	s.set_armed(true);
	s.set_takeoff(2);
	s.thr = 0.f;
	s.idle(1.f * scale);
	s.set_takeoff(3);
	s.thr = 0.12f;
	s.step();
	s.set_vz_sp(-1.5f);
	s.set_takeoff(4);

	for (int i = 0; i < (int)(1e6f * scale / tick); i++) {
		s.thr = 0.12f + 0.6f * i * tick / (1e6f * scale);
		s.step();
	}

	s.set_takeoff(5);
	s.track(4.f * scale, -1.5f);
	s.set_vz_sp(0.f);
	s.track(4.f * scale, 0.f);
	s.hover_true = 0.66f;
	s.track(4.f * scale, 0.f);
	s.vx = 3.f;
	s.track(1.f * scale, 0.f);
	s.vx = 11.f;
	s.track(1.f * scale, 2.5f);
	s.vx = 0.2f;
	s.set_vz_sp(0.7f);

	while (s.z < s.ground_z - 0.05f) { s.track(0.02f, 0.7f); }

	while (!s.on_ground) { s.track(0.02f, 0.7f); }

	for (int bounce = 0; bounce < 2; bounce++) {
		for (int i = 0; i < (int)(2e6f * scale / tick); i++) {
			s.thr = std::max(0.12f, s.hover_true * 0.8f - 0.5f * i * tick / (1e6f * scale));
			s.step();
		}

		s.thr = 0.12f;
		s.idle(2.f * scale);

		if (bounce == 0) {
			s.thr = s.hover_true * 1.3f;
			s.idle(0.3f);
			s.thr = s.hover_true * 0.8f;

			while (!s.on_ground) { s.step(); }
		}
	}
	s.set_armed(false);
	s.set_takeoff(1);
	s.set_vz_sp(NAN);
	s.thr = 0.f;
	s.hold(1.5f * scale);
	return s.L;
}

static std::vector<std::string> ld_edge(uint64_t tick, float scale)
{
	Scenario s(2, tick, 200000);
	s.ld_every = tick >= 20000 ? 1 : 20000 / tick;
	s.hold(0.6f);
	s.set_armed(true);
	s.set_takeoff(5);
	s.set_climb(false);
	s.thr = 0.07f;
	s.idle(1.f * scale);
	s.v_z_valid = false;
	s.idle(9.f);
	s.v_z_valid = true;
	s.set_climb(true);
	s.set_vz_sp(-2.f);
	s.track(2.f * scale, -2.f);
	s.nan_thr = 1.f;
	s.track(0.3f, -2.f);
	s.nan_thr = 0.f;
	s.nan_az = 1.f;
	s.track(0.3f, -2.f);
	s.nan_az = 0.f;
	s.nan_vz = 1.f;
	s.track(0.4f, -2.f);
	s.nan_vz = 0.f;
	s.set_vz_sp(NAN);
	s.track(0.3f, 0.f);
	s.emit(fmt("hx %" PRIu64 " ", s.now) + g9(NAN) + " 1");
	s.track(0.3f, 0.f);
	s.lpos = false;
	s.track(1.5f, 0.f);
	s.lpos = true;
	s.dist_valid = false;
	s.track(1.f, 0.f);
	s.dist_valid = true;
	s.accel_scale = 0.1f;
	s.track(0.6f, 0.f);
	s.accel_scale = 1.f;
	s.track(0.5f, 0.f);
	s.vib_g = 0.05f;
	s.vib_a = 2.f;
	s.track(1.2f, 0.f);
	s.vib_g = 0.001f;
	s.vib_a = 0.1f;
	s.acc_skew = -3000000;
	s.track(0.2f, 0.f);
	s.acc_skew = 0;
	s.lpos_skew = 2000000;
	s.track(0.2f, 0.f);
	s.lpos_skew = 0;
	s.dead = true;
	s.vx = 1.2f;
	s.track(0.5f, 0.f);
	s.dead = false;
	s.vx = 0.f;
	s.evh = 0.5f;
	s.track(0.5f, 0.f);
	s.bitfield = 0;
	s.v_xy_valid = false;
	s.z_valid = false;
	s.track(0.3f, 0.f);
	s.v_xy_valid = true;
	s.z_valid = true;
	s.set_armed(false);
	s.thr = 0.f;
	s.track(0.4f, 0.f);
	s.set_armed(true);
	s.ux = 0.02f;
	s.uz = 0.05f;
	s.track(0.4f, 0.f);

	for (int i = 0; i < 6; i++) {
		s.now += 7000;
		s.emit(fmt("t %" PRIu64, s.now));
		s.emit("rl");
		s.emit("rh");
	}

	s.set_vz_sp(0.7f);

	while (!s.on_ground) { s.track(0.02f, 0.7f); }

	s.thr = 0.1f;
	s.idle(3.f * scale);
	return s.L;
}

static std::vector<std::string> ld_fuzz(uint64_t seed, int steps)
{
	Scenario s(seed, 10000, 1000000);
	std::uniform_real_distribution<float> u(-1.f, 1.f);

	for (int i = 0; i < steps; i++) {
		if (s.chance(0.01f)) { s.set_armed(!s.armed); }

		if (s.chance(0.01f)) { s.set_climb(!s.climb); }

		if (s.chance(0.01f)) { s.set_takeoff(1 + (int)(s.ud(s.rng) * 5)); }

		if (s.chance(0.03f)) { s.set_vz_sp(s.chance(0.1f) ? NAN : u(s.rng) * 2.f); }

		if (s.chance(0.02f)) { s.lpos = !s.lpos; }

		if (s.chance(0.02f)) { s.v_z_valid = !s.v_z_valid; }

		if (s.chance(0.02f)) { s.z_valid = !s.z_valid; }

		if (s.chance(0.02f)) { s.v_xy_valid = !s.v_xy_valid; }

		if (s.chance(0.02f)) { s.dist_valid = !s.dist_valid; }

		if (s.chance(0.01f)) { s.bitfield = 1 - s.bitfield; }

		if (s.chance(0.01f)) { s.dead = !s.dead; }

		if (s.chance(0.02f)) { s.vx = u(s.rng) * 3.f; }

		if (s.chance(0.02f)) { s.dist_offset = s.ud(s.rng) * 4.f; }

		if (s.chance(0.02f)) { s.accel_scale = s.chance(0.5f) ? 0.1f : 1.f; }

		if (s.chance(0.01f)) { s.hover_true = 0.4f + 0.4f * s.ud(s.rng); }

		if (s.chance(0.01f)) { s.vib_g = s.chance(0.5f) ? 0.05f : 0.001f; }

		if (s.chance(0.005f)) { s.emit(fmt("hx %" PRIu64 " ", s.now) + g9(0.3f + 0.5f * s.ud(s.rng)) + (s.chance(0.5f) ? " 1" : " 0")); }

		s.nan_thr = s.chance(0.01f) ? 1.f : 0.f;
		s.nan_az = s.chance(0.01f) ? 1.f : 0.f;
		s.nan_vz = s.chance(0.01f) ? 1.f : 0.f;
		s.ld_every = s.chance(0.3f) ? 1 : 2;
		s.fly(s.chance(0.5f) ? u(s.rng) * 6.f : -(0.f - s.vz));
	}

	return s.L;
}

static std::vector<std::string> ekf_ops(uint64_t seed, int count)
{
	std::mt19937_64 rng(seed);
	std::uniform_real_distribution<float> u(0.f, 1.f);
	std::normal_distribution<float> nd(0.f, 1.f);
	std::vector<std::string> L;
	float hover = 0.5f;

	for (int i = 0; i < count; i++) {
		const float r = u(rng);

		if (r < 0.40f) {
			const float dt = u(rng) < 0.05f ? (u(rng) < 0.5f ? 0.f : NAN) : 0.004f + 0.03f * u(rng);
			L.push_back("E p " + g9(dt));

		} else if (r < 0.88f) {
			float thr = 0.2f + 0.7f * u(rng);
			float acc = G * thr / hover - G + nd(rng) * 0.5f;

			if (u(rng) < 0.08f) { acc += 30.f * (u(rng) - 0.5f); }

			if (u(rng) < 0.01f) { thr = NAN; }

			if (u(rng) < 0.01f) { acc = NAN; }

			if (u(rng) < 0.01f) { thr = 0.f; }

			L.push_back("E f " + g9(acc) + " " + g9(thr));

		} else if (r < 0.90f) {
			hover = 0.2f + 0.7f * u(rng);
			L.push_back("E h " + g9(u(rng) < 0.5f ? hover : 1.5f * u(rng)));

		} else if (r < 0.92f) {
			L.push_back("E n " + g9(0.001f + 0.01f * u(rng)));

		} else if (r < 0.95f) {
			L.push_back("E s " + g9(1.f + 3.f * u(rng)));

		} else if (r < 0.96f) {
			L.push_back("E e " + g9(0.01f + 0.2f * u(rng)));

		} else if (r < 0.97f) {
			L.push_back("E g " + g9(1.f + 4.f * u(rng)));

		} else if (r < 0.98f) {
			L.push_back("E mn " + g9(u(rng)));

		} else if (r < 0.99f) {
			L.push_back("E mx " + g9(u(rng)));

		} else {
			L.push_back("E r");
		}
	}

	return L;
}

static std::vector<std::string> read_lines(const char *path)
{
	std::ifstream f(path);
	std::vector<std::string> v;
	std::string l;

	while (std::getline(f, l)) { v.push_back(l); }

	return v;
}

int main(int argc, char *argv[])
{
	if (argc >= 3 && strcmp(argv[1], "gen") == 0) {
		const std::string dir = argv[2];
		const uint64_t tick = argc > 3 ? strtoull(argv[3], nullptr, 10) : 10000;
		const float scale = argc > 4 ? strtof(argv[4], nullptr) : 1.f;
		const int ops = argc > 5 ? atoi(argv[5]) : 20000;
		execute(ld_flight(tick, scale), dir + "/ld_flight.txt");
		execute(ld_edge(tick, scale), dir + "/ld_edge.txt");
		execute(ld_fuzz(7, ops / 4), dir + "/ld_fuzz.txt");
		execute(ekf_ops(11, ops), dir + "/hte_ekf.txt");
		return 0;
	}

	if (argc == 4 && strcmp(argv[1], "run") == 0) {
		execute(read_lines(argv[2]), argv[3]);
		return 0;
	}

	fprintf(stderr, "usage: ldref gen <dir> [tick_us] [scale] [ops] | ldref run <events> <out>\n");
	return 1;
}
