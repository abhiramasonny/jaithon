// PX4's sensor path (simulator_mavlink's HIL handling, the PX4 sensor drivers and the sensors module) on event
// files: `run <events> <out>` replays one file, `gen <dir> <base> [n]` writes randomized scenarios from a base file.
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

#include <sensors.hpp>
#include <lib/drivers/accelerometer/PX4Accelerometer.hpp>
#include <lib/drivers/barometer/PX4Barometer.hpp>
#include <lib/drivers/gyroscope/PX4Gyroscope.hpp>
#include <lib/drivers/magnetometer/PX4Magnetometer.hpp>
#include <lib/drivers/device/Device.hpp>
#include <drivers/drv_sensor.h>
#include <uORB/topics/estimator_sensor_bias.h>
#include <uORB/topics/estimator_status_flags.h>
#include <uORB/topics/sensor_gnss.h>
#include <uORB/topics/vehicle_control_mode.h>
#include <uORB/topics/vehicle_land_detected.h>
#include <uORB/topics/vehicle_status.h>

#undef param_get

static hrt_abstime g_now = 0;
static FILE *g_out = nullptr;

static constexpr int NPARAMS = sizeof(px4::parameters) / sizeof(px4::parameters[0]);
static double g_values[NPARAMS];
static std::map<std::string, int> g_index;

static void reset_params()
{
	g_index.clear();

	for (int i = 0; i < NPARAMS; i++) {
		g_index[px4::parameters[i].name] = i;
		g_values[i] = px4::parameters_type[i] == PARAM_TYPE_INT32 ? px4::parameters[i].val.i : px4::parameters[i].val.f;
	}
}

static bool set_param(const std::string &name, double v)
{
	auto it = g_index.find(name);

	if (it == g_index.end()) { return false; }

	g_values[it->second] = v;
	return true;
}

extern "C" {

hrt_abstime hrt_absolute_time(void) { return g_now; }
hrt_abstime hrt_elapsed_time(const hrt_abstime *then) { return g_now - *then; }

param_t param_find(const char *name)
{
	auto it = g_index.find(name);
	return it == g_index.end() ? PARAM_INVALID : (param_t)it->second;
}

param_t param_find_no_notification(const char *name) { return param_find(name); }

int param_get(param_t param, void *val)
{
	if (param >= NPARAMS) { return -1; }

	if (px4::parameters_type[param] == PARAM_TYPE_INT32) {
		*static_cast<int32_t *>(val) = (int32_t)g_values[param];

	} else {
		*static_cast<float *>(val) = (float)g_values[param];
	}

	return 0;
}

int param_get_mark_used(param_t param, void *val) { return param_get(param, val); }

int param_set_no_notification(param_t param, const void *val)
{
	if (param >= NPARAMS) { return -1; }

	g_values[param] = px4::parameters_type[param] == PARAM_TYPE_INT32 ? *static_cast<const int32_t *>(val) :
			  *static_cast<const float *>(val);
	return 0;
}

int param_set(param_t param, const void *val) { return param_set_no_notification(param, val); }
int param_set_no_autosave(param_t param, const void *val) { return param_set_no_notification(param, val); }
int param_reset(param_t param) { return 0; }
int param_reset_no_notification(param_t param) { return 0; }
void param_notify_changes(void) {}
const char *param_name(param_t param) { return param < NPARAMS ? px4::parameters[param].name : ""; }
param_type_t param_type(param_t param) { return param < NPARAMS ? px4::parameters_type[param] : PARAM_TYPE_UNKNOWN; }
bool param_value_unsaved(param_t param) { return false; }
int param_get_default_value(param_t param, void *default_val) { return param_get(param, default_val); }

perf_counter_t perf_alloc(enum perf_counter_type type, const char *name) { return nullptr; }
perf_counter_t perf_alloc_once(enum perf_counter_type type, const char *name) { return nullptr; }
void perf_free(perf_counter_t handle) {}
void perf_begin(perf_counter_t handle) {}
void perf_end(perf_counter_t handle) {}
void perf_count(perf_counter_t handle) {}
void perf_set_elapsed(perf_counter_t handle, int64_t elapsed) {}
void perf_print_counter(perf_counter_t handle) {}

void px4_log_modulename(int level, const char *module_name, const char *fmt, ...) {}
void px4_log_raw(int level, const char *fmt, ...) {}
void px4_log_error(const char *module, const char *fmt, ...) {}
void px4_log_warn(const char *module, const char *fmt, ...) {}
void mavlink_vasprintf(int severity, orb_advert_t *mavlink_log_pub, const char *fmt, ...) {}
void mavlink_log_and_print(int severity, int log_level, const char *module_name, orb_advert_t *mavlink_log_pub,
			   const char *fmt, ...) {}
void px4_log_info(const char *module, const char *fmt, ...) {}
void PRINT_MODULE_DESCRIPTION(const char *description) {}
void PRINT_MODULE_USAGE_NAME(const char *executable_name, const char *category) {}
void PRINT_MODULE_USAGE_COMMAND_DESCR(const char *name, const char *description) {}
void PRINT_MODULE_USAGE_PARAM_FLAG(char option_char, const char *description, bool is_optional) {}
int px4_getopt(int argc, char *argv[], const char *options, int *myoptind, const char **myoptarg) { return -1; }

int orb_group_count(const struct orb_metadata *meta)
{
	int n = 0;

	for (auto &kv : uORB::harness_nodes()) {
		if (kv.second.meta == meta && kv.second.advertised) { n++; }
	}

	return n;
}
}

namespace events
{
void send(event_s &event) {}
namespace util
{
void sendWithoutMessage(uint32_t id, Log external, LogInternal internal) {}
}
}

// harness work queues: rate_ctrl (0), nav_and_controllers (-13), INS0 (-14); FIFO within a queue
static std::vector<px4::WorkItem *> g_queue;
static std::vector<px4::ScheduledWorkItem *> g_timers;

void px4::harness_schedule(px4::WorkItem *item)
{
	if (!item->queued) {
		item->queued = true;
		g_queue.push_back(item);
	}
}

void px4::harness_timer(px4::ScheduledWorkItem *item, hrt_abstime deadline)
{
	item->deadline = deadline;

	for (auto *t : g_timers) { if (t == item) { return; } }

	g_timers.push_back(item);
}

static void fire_timers()
{
	for (auto *t : g_timers) {
		if (t->deadline != 0 && t->deadline <= g_now) {
			t->deadline = 0;
			t->ScheduleNow();
		}
	}
}

static void drain()
{
	while (!g_queue.empty()) {
		size_t best = 0;

		for (size_t i = 1; i < g_queue.size(); i++) {
			if (g_queue[i]->priority() > g_queue[best]->priority()) { best = i; }
		}

		px4::WorkItem *item = g_queue[best];
		g_queue.erase(g_queue.begin() + best);
		item->queued = false;
		item->Run();
	}
}

static void out(const char *f, ...)
{
	va_list a;
	va_start(a, f);
	vfprintf(g_out, f, a);
	va_end(a);
	fputc('\n', g_out);
}

static std::string fl(float v)
{
	char b[32];

	if (std::isnan(v)) { return "nan"; }

	snprintf(b, sizeof(b), "%.9g", (double)v);
	return b;
}

static std::string fv(const float *v, int n)
{
	std::string s;

	for (int i = 0; i < n; i++) { s += (i ? " " : "") + fl(v[i]); }

	return s;
}

static void hook(const orb_metadata *meta, uint8_t inst, const void *data)
{
	if (!g_out) { return; }

	const std::string name = meta->o_name;

	if (name == "sensor_accel" && inst == 0) {
		auto *m = (const sensor_accel_s *)data;
		out("osa %" PRIu64 " %.9g %.9g %.9g %d %d %d", m->timestamp_sample, (double)m->x, (double)m->y, (double)m->z,
		    m->clip_counter[0], m->clip_counter[1], m->clip_counter[2]);

	} else if (name == "sensor_gyro" && inst == 0) {
		auto *m = (const sensor_gyro_s *)data;
		out("osg %" PRIu64 " %.9g %.9g %.9g %d %d %d", m->timestamp_sample, (double)m->x, (double)m->y, (double)m->z,
		    m->clip_counter[0], m->clip_counter[1], m->clip_counter[2]);

	} else if (name == "sensor_gyro_fifo" && inst == 0) {
		auto *m = (const sensor_gyro_fifo_s *)data;
		out("ofg %" PRIu64 " %.9g %d %d %d", m->timestamp_sample, (double)m->dt, m->x[0], m->y[0], m->z[0]);

	} else 	if (name == "vehicle_angular_velocity") {
		auto *m = (const vehicle_angular_velocity_s *)data;
		out("oav %" PRIu64 " %s %s", m->timestamp_sample, fv(m->xyz, 3).c_str(), fv(m->xyz_derivative, 3).c_str());

	} else if (name == "vehicle_acceleration") {
		auto *m = (const vehicle_acceleration_s *)data;
		out("oac %" PRIu64 " %s", m->timestamp_sample, fv(m->xyz, 3).c_str());

	} else if (name == "vehicle_imu" && inst == 0) {
		auto *m = (const vehicle_imu_s *)data;
		out("oimu %" PRIu64 " %s %" PRIu32 " %s %" PRIu32 " %d %d", m->timestamp_sample, fv(m->delta_angle, 3).c_str(),
		    m->delta_angle_dt, fv(m->delta_velocity, 3).c_str(), m->delta_velocity_dt, m->delta_angle_clipping,
		    m->delta_velocity_clipping);

	} else if (name == "vehicle_imu_status" && inst == 0) {
		auto *m = (const vehicle_imu_status_s *)data;
		out("ois %s %s %s %s %s %s %s %s %s %s %s %s %s", fl(m->accel_rate_hz).c_str(), fl(m->gyro_rate_hz).c_str(),
		    fl(m->accel_raw_rate_hz).c_str(), fl(m->gyro_raw_rate_hz).c_str(), fl(m->accel_vibration_metric).c_str(),
		    fl(m->gyro_vibration_metric).c_str(), fl(m->delta_angle_coning_metric).c_str(), fv(m->mean_accel, 3).c_str(),
		    fv(m->mean_gyro, 3).c_str(), fv(m->var_accel, 3).c_str(), fv(m->var_gyro, 3).c_str(),
		    fl(m->temperature_accel).c_str(), fl(m->temperature_gyro).c_str());

	} else if (name == "sensor_combined") {
		auto *m = (const sensor_combined_s *)data;
		out("osc %" PRIu64 " %s %" PRIu32 " %s %" PRIu32 " %" PRId32 " %d %d", m->timestamp, fv(m->gyro_rad, 3).c_str(),
		    m->gyro_integral_dt, fv(m->accelerometer_m_s2, 3).c_str(), m->accelerometer_integral_dt,
		    m->accelerometer_timestamp_relative, m->accelerometer_clipping, m->gyro_clipping);

	} else if (name == "sensor_selection") {
		auto *m = (const sensor_selection_s *)data;
		out("osel %" PRIu32 " %" PRIu32, m->accel_device_id, m->gyro_device_id);

	} else if (name == "sensors_status_imu") {
		auto *m = (const sensors_status_imu_s *)data;
		out("ossi %s %s %d %d %d %d", fl(m->accel_inconsistency_m_s_s[0]).c_str(), fl(m->gyro_inconsistency_rad_s[0]).c_str(),
		    m->accel_healthy[0], m->gyro_healthy[0], m->accel_priority[0], m->gyro_priority[0]);

	} else if (name == "vehicle_air_data") {
		auto *m = (const vehicle_air_data_s *)data;
		out("oad %" PRIu64 " %s %s %s %s %d %d", m->timestamp_sample, fl(m->baro_alt_meter).c_str(),
		    fl(m->baro_pressure_pa).c_str(), fl(m->ambient_temperature).c_str(), fl(m->rho).c_str(), m->temperature_source,
		    m->calibration_count);

	} else if (name == "vehicle_magnetometer" && inst == 0) {
		auto *m = (const vehicle_magnetometer_s *)data;
		out("omag %" PRIu64 " %s %d", m->timestamp_sample, fv(m->magnetometer_ga, 3).c_str(), m->calibration_count);

	} else if (name == "vehicle_gnss") {
		auto *m = (const vehicle_gnss_s *)data;
		const sensor_gnss_s &r = m->receiver;
		out("ognss %" PRIu64 " %.17g %.17g %.17g %s %s %s %s %s %s %d %d %d %d %" PRIu32 " %" PRIu32 " %d", m->timestamp_sample,
		    r.latitude, r.longitude, r.altitude_msl, fl(r.vel_north).c_str(), fl(r.vel_east).c_str(),
		    fl(r.vel_down).c_str(), fl(r.eph).c_str(), fl(r.epv).c_str(), fl(r.speed_accuracy).c_str(), r.fix_type,
		    r.satellites_used, m->usable, m->strict, m->failed_strict_checks, m->failed_relaxed_checks, m->selection_count);

	} else if (name == "sensors_status_baro") {
		auto *m = (const sensors_status_s *)data;
		out("osb %s %d", fl(m->inconsistency[0]).c_str(), m->healthy[0]);

	} else if (name == "sensor_preflight_mag") {
		auto *m = (const sensor_preflight_mag_s *)data;
		out("opm %s", fl(m->mag_inconsistency_angle).c_str());
	}
}

// simulator_mavlink's sensor instances and update_sensors / handle_message_hil_gps (SimulatorMavlink.cpp)
struct Sim {
	PX4Accelerometer accel[3] {{1310988, ROTATION_NONE}, {1310996, ROTATION_NONE}, {1311004, ROTATION_NONE}};
	PX4Gyroscope gyro[3] {{1310988, ROTATION_NONE}, {1310996, ROTATION_NONE}, {1311004, ROTATION_NONE}};
	PX4Magnetometer mag[2] {{197388, ROTATION_NONE}, {197644, ROTATION_NONE}};
	PX4Barometer baro[2] {{6620172}, {6620428}};
	float temperature{0};
	hrt_abstime last_accel_fifo{0};
	hrt_abstime last_gyro_fifo{0};
	uORB::PublicationMulti<sensor_gnss_s> *gnss_pub{nullptr};

	void update_sensors(hrt_abstime time, uint32_t fields, const float a[3], const float g[3], const float m[3],
			    float abs_pressure, float temp)
	{
		if ((fields & 0x1A00) == 0x1A00) {
			if (PX4_ISFINITE(temp)) {
				temperature = temp;
			}
		}

		if ((fields & 0x7) == 0x7) {
			static constexpr float ACCEL_FIFO_SCALE = CONSTANTS_ONE_G / 2048.f;
			static constexpr float ACCEL_FIFO_RANGE = 16.f * CONSTANTS_ONE_G;
			accel[0].set_scale(ACCEL_FIFO_SCALE);
			accel[0].set_range(ACCEL_FIFO_RANGE);
			accel[0].set_temperature(temperature);
			sensor_accel_fifo_s fifo{};
			fifo.samples = 1;
			fifo.dt = time - last_accel_fifo;
			fifo.timestamp_sample = time;
			fifo.x[0] = a[0] / ACCEL_FIFO_SCALE;
			fifo.y[0] = a[1] / ACCEL_FIFO_SCALE;
			fifo.z[0] = a[2] / ACCEL_FIFO_SCALE;
			last_accel_fifo = time;
			accel[0].updateFIFO(fifo);
		}

		if ((fields & 0x38) == 0x38) {
			static constexpr float GYRO_FIFO_SCALE = math::radians(2000.f / 32768.f);
			static constexpr float GYRO_FIFO_RANGE = math::radians(2000.f);
			gyro[0].set_scale(GYRO_FIFO_SCALE);
			gyro[0].set_range(GYRO_FIFO_RANGE);
			gyro[0].set_temperature(temperature);
			sensor_gyro_fifo_s fifo{};
			fifo.samples = 1;
			fifo.dt = time - last_gyro_fifo;
			fifo.timestamp_sample = time;
			fifo.x[0] = g[0] / GYRO_FIFO_SCALE;
			fifo.y[0] = g[1] / GYRO_FIFO_SCALE;
			fifo.z[0] = g[2] / GYRO_FIFO_SCALE;
			last_gyro_fifo = time;
			gyro[0].updateFIFO(fifo);
		}

		if ((fields & 0x1C0) == 0x1C0) {
			mag[0].set_temperature(temperature);
			mag[0].update(time, m[0], m[1], m[2]);
		}

		if ((fields & 0x1A00) == 0x1A00) {
			baro[0].set_temperature(temp);
			baro[0].update(time, abs_pressure * 100.f);
		}
	}

	void hil_gps(int32_t lat, int32_t lon, int32_t alt, uint16_t eph, uint16_t epv, int16_t vn, int16_t ve, int16_t vd,
		     uint8_t fix_type, uint8_t sats)
	{
		sensor_gnss_s gnss{};
		device::Device::DeviceId device_id;
		device_id.devid_s.bus_type = device::Device::DeviceBusType::DeviceBusType_SIMULATION;
		device_id.devid_s.bus = 0;
		device_id.devid_s.address = 0;
		device_id.devid_s.devtype = DRV_GPS_DEVTYPE_SIM;
		gnss.device_id = device_id.devid;
		gnss.latitude = lat / 1e7;
		gnss.longitude = lon / 1e7;
		gnss.altitude_msl = alt / 1e3;
		gnss.altitude_ellipsoid = alt / 1e3;
		gnss.speed_accuracy = 0.25f;
		gnss.course_accuracy = 0.5f;
		gnss.fix_type = fix_type;
		gnss.eph = (float)eph * 1e-2f;
		gnss.epv = (float)epv * 1e-2f;
		gnss.vel_north = (float)(vn) / 100.0f;
		gnss.vel_east = (float)(ve) / 100.0f;
		gnss.vel_down = (float)(vd) / 100.0f;
		gnss.ground_speed = matrix::Vector2f(gnss.vel_north, gnss.vel_east).norm();
		gnss.course = NAN;
		gnss.vel_ned_valid = true;
		gnss.satellites_used = sats;
		gnss.timestamp = hrt_absolute_time();

		if (!gnss_pub) { gnss_pub = new uORB::PublicationMulti<sensor_gnss_s> {ORB_ID(sensor_gnss)}; }

		gnss_pub->publish(gnss);
	}
};

static std::vector<std::string> split(const std::string &s)
{
	std::vector<std::string> w;
	std::istringstream is(s);
	std::string t;

	while (is >> t) { w.push_back(t); }

	return w;
}

static float F(const std::string &s) { return strtof(s.c_str(), nullptr); }

static void set_clock(hrt_abstime t)
{
	if (t > g_now) { g_now = t; }

	fire_timers();
}

// Replays `lines` (inputs only) and writes inputs and PX4's outputs to `f`.
static void run_events(const std::vector<std::string> &lines, FILE *f)
{
	uORB::harness_nodes().clear();
	g_queue.clear();
	g_timers.clear();
	g_now = 0;
	reset_params();
	g_out = nullptr;

	for (const std::string &l : lines) {
		auto w = split(l);

		if (!w.empty() && w[0] == "P") { set_param(w[1], atof(w[2].c_str())); }
	}

	g_now = 1;
	Sim *sim = new Sim();
	uORB::Publication<estimator_sensor_bias_s> bias_pub{ORB_ID(estimator_sensor_bias)};
	uORB::Publication<estimator_status_flags_s> flags_pub{ORB_ID(estimator_status_flags)};
	uORB::Publication<vehicle_control_mode_s> mode_pub{ORB_ID(vehicle_control_mode)};
	uORB::Publication<vehicle_status_s> status_pub{ORB_ID(vehicle_status)};
	uORB::Publication<vehicle_land_detected_s> land_pub{ORB_ID(vehicle_land_detected)};
	Sensors *sensors = new Sensors(false);
	sensors->init();
	g_out = f;
	drain();

	for (const std::string &l : lines) {
		auto w = split(l);

		if (w.empty() || w[0][0] == 'o') { continue; }

		fprintf(f, "%s\n", l.c_str());
		const std::string &tag = w[0];

		if (tag == "P") { continue; }

		set_clock(strtoull(w[1].c_str(), nullptr, 10));

		if (tag == "S") {
			const float a[3] {F(w[3]), F(w[4]), F(w[5])};
			const float g[3] {F(w[6]), F(w[7]), F(w[8])};
			const float m[3] {F(w[9]), F(w[10]), F(w[11])};
			sim->update_sensors(g_now, (uint32_t)atol(w[2].c_str()), a, g, m, F(w[12]), F(w[13]));

		} else if (tag == "G") {
			sim->hil_gps(atol(w[2].c_str()), atol(w[3].c_str()), atol(w[4].c_str()), atoi(w[5].c_str()), atoi(w[6].c_str()),
				     atoi(w[7].c_str()), atoi(w[8].c_str()), atoi(w[9].c_str()), atoi(w[10].c_str()), atoi(w[11].c_str()));

		} else if (tag == "B") {
			estimator_sensor_bias_s b{};
			b.timestamp_sample = strtoull(w[2].c_str(), nullptr, 10);
			b.gyro_device_id = atol(w[3].c_str());
			b.accel_device_id = atol(w[4].c_str());

			for (int k = 0; k < 3; k++) {
				b.gyro_bias[k] = F(w[5 + k]);
				b.accel_bias[k] = F(w[8 + k]);
			}

			b.gyro_bias_valid = w[11] == "1";
			b.accel_bias_valid = w[12] == "1";
			b.timestamp = g_now;
			bias_pub.publish(b);

		} else if (tag == "F") {
			estimator_status_flags_s s{};
			s.cs_in_air = w[2] == "1";
			s.cs_gps_hgt = w[3] == "1";
			s.cs_baro_fault = w[4] == "1";
			s.timestamp = g_now;
			flags_pub.publish(s);

		} else if (tag == "A") {
			vehicle_control_mode_s c{};
			c.flag_armed = w[2] == "1";
			c.timestamp = g_now;
			mode_pub.publish(c);
			vehicle_status_s s{};
			s.arming_state = c.flag_armed ? vehicle_status_s::ARMING_STATE_ARMED : vehicle_status_s::ARMING_STATE_DISARMED;
			s.timestamp = g_now;
			status_pub.publish(s);

		} else if (tag == "L") {
			vehicle_land_detected_s d{};
			d.landed = w[2] == "1";
			d.at_rest = w[3] == "1";
			d.timestamp = g_now;
			land_pub.publish(d);
		}

		drain();
	}

	g_out = nullptr;
}

static std::vector<std::string> read_lines(const char *path)
{
	std::vector<std::string> lines;
	std::ifstream in(path);
	std::string l;

	while (std::getline(in, l)) { if (!l.empty()) { lines.push_back(l); } }

	return lines;
}

// Randomized frames: rates, jitter, dropped frames and fields, clipping, estimator inputs, arming.
static std::vector<std::string> random_scenario(const std::vector<std::string> &base, unsigned seed, int frames)
{
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> u(-1.f, 1.f);
	auto chance = [&](float p) { return std::uniform_real_distribution<float>(0.f, 1.f)(rng) < p; };
	std::vector<std::string> l;

	for (const std::string &b : base) { if (b[0] == 'P') { l.push_back(b); } }

	const int mode = seed % 4;
	hrt_abstime t = 4000 + (rng() % 3) * 1000;
	float ax = 0.f, ay = 0.f, az = -9.8f, gx = 0.f, gy = 0.f, gz = 0.f, p = 1013.25f, temp = 15.f;
	int lat = 473977420, lon = 85455940, alt = 488000;
	hrt_abstime next_gps = 100000;
	bool armed = false;
	char buf[512];

	for (int i = 0; i < frames; i++) {
		const float spread = (mode == 1) ? 200.f : 3.f;
		ax = (mode == 1 && chance(0.1f)) ? 180.f * u(rng) : ax + 0.3f * u(rng);
		ay = ay + 0.3f * u(rng);
		az = -9.8f + spread * 0.1f * u(rng);
		gx = (mode == 1 && chance(0.1f)) ? 40.f * u(rng) : 0.98f * gx + 0.05f * u(rng);
		gy = 0.98f * gy + 0.05f * u(rng);
		gz = 0.98f * gz + 0.05f * u(rng);
		p += 0.02f * u(rng);
		uint32_t fields = 0x7 | 0x38;

		if (chance(0.25f)) { fields |= 0x1C0; }

		if (chance(0.4f)) { fields |= 0x1A00; }

		if (mode == 2 && chance(0.05f)) { fields &= ~(chance(0.5f) ? 0x7u : 0x38u); }

		if (mode == 3 && chance(0.01f)) { temp = NAN; }

		else if (mode == 3 && chance(0.02f)) { temp = 15.f + 5.f * u(rng); }

		const float mx = 0.21f + 0.01f * u(rng), my = 0.01f * u(rng), mz = 0.43f + 0.01f * u(rng);
		snprintf(buf, sizeof(buf), "S %" PRIu64 " %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g", t, fields,
			 (double)ax, (double)ay, (double)az, (double)gx, (double)gy, (double)gz, (double)mx, (double)my, (double)mz,
			 (double)p, (double)temp);
		l.push_back(buf);

		if (t >= next_gps) {
			lat += (int)(20 * u(rng));
			lon += (int)(20 * u(rng));
			alt += (int)(50 * u(rng));
			const int fix = (mode == 2 && chance(0.1f)) ? 2 : 3;
			snprintf(buf, sizeof(buf), "G %" PRIu64 " %d %d %d %d %d %d %d %d %d %d", t, lat, lon, alt, 30 + (int)(rng() % 200),
				 40 + (int)(rng() % 300), (int)(50 * u(rng)), (int)(50 * u(rng)), (int)(20 * u(rng)), fix, 8 + (int)(rng() % 8));
			l.push_back(buf);
			next_gps = t + 32000 + (rng() % 3) * 4000 + (chance(0.05f) ? 400000 : 0);
		}

		if (chance(0.01f)) {
			snprintf(buf, sizeof(buf), "B %" PRIu64 " %" PRIu64 " %d %d %.9g %.9g %.9g %.9g %.9g %.9g %d %d", t, t > 100000 ? t - 100000 : 0,
				 chance(0.9f) ? 1310988 : 1310996, 1310988, (double)(0.01f * u(rng)), (double)(0.01f * u(rng)),
				 (double)(0.01f * u(rng)), (double)(0.1f * u(rng)), (double)(0.1f * u(rng)), (double)(0.1f * u(rng)),
				 chance(0.8f), chance(0.8f));
			l.push_back(buf);
		}

		if (chance(0.01f)) {
			snprintf(buf, sizeof(buf), "F %" PRIu64 " %d %d %d", t, armed && chance(0.5f), chance(0.8f), chance(0.05f));
			l.push_back(buf);
		}

		if (chance(0.003f)) {
			armed = !armed;
			snprintf(buf, sizeof(buf), "A %" PRIu64 " %d", t, armed);
			l.push_back(buf);
			snprintf(buf, sizeof(buf), "L %" PRIu64 " %d %d", t, !armed, !armed && chance(0.5f));
			l.push_back(buf);
		}

		hrt_abstime step = 4000;

		if (mode >= 2) { step += (hrt_abstime)((int)(rng() % 401) - 200); }

		if (chance(mode >= 2 ? 0.03f : 0.002f)) { step += 4000 * (1 + rng() % (chance(0.1f) ? 60 : 4)); }

		t += step;
	}

	return l;
}

int main(int argc, char **argv)
{
	uORB::harness_hook() = hook;

	if (argc == 4 && strcmp(argv[1], "run") == 0) {
		FILE *f = fopen(argv[3], "w");
		run_events(read_lines(argv[2]), f);
		fclose(f);
		return 0;
	}

	if (argc >= 4 && strcmp(argv[1], "gen") == 0) {
		const auto base = read_lines(argv[3]);
		const int frames = argc >= 5 ? atoi(argv[4]) : 5000;
		const int count = argc >= 6 ? atoi(argv[5]) : 8;

		for (int s = 0; s < count; s++) {
			char path[512];
			snprintf(path, sizeof(path), "%s/random_%d.txt", argv[2], s);
			FILE *f = fopen(path, "w");
			run_events(random_scenario(base, 1000 + s, frames), f);
			fclose(f);
		}

		return 0;
	}

	fprintf(stderr, "usage: sensref run <events> <out> | sensref gen <dir> <base> [frames] [count]\n");
	return 1;
}
const px4::wq_config_t &px4::ins_instance_to_wq(uint8_t instance) { return px4::wq_configurations::INS0; }
pthread_mutex_t px4_modules_mutex = PTHREAD_MUTEX_INITIALIZER;
