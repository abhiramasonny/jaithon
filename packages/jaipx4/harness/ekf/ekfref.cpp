// PX4's EKF2 as a reference: runs scenarios through PX4's own sensor simulator into a tape of
// every Ekf input call, replays tapes through a fresh Ekf, prints outputs, and times replays.
#define private public
#define protected public
#include "tap.h"
#undef private
#undef protected

#define Ekf EkfTap
#include "sensor_simulator/sensor_simulator.h"
#undef Ekf

#include <chrono>
#include <unistd.h>
#include <cstring>
#include <string>
#include <vector>

static FILE *g_tape = nullptr;
static FILE *g_out = nullptr;

static void f32(FILE *f, float v) { fprintf(f, " %.9g", (double)v); }
static void f64(FILE *f, double v) { fprintf(f, " %.17g", v); }

void tape_imu(const imuSample &s)
{
	if (!g_tape) { return; }
	fprintf(g_tape, "I %llu", (unsigned long long)s.time_us);
	for (int i = 0; i < 3; i++) { f32(g_tape, s.delta_ang(i)); }
	for (int i = 0; i < 3; i++) { f32(g_tape, s.delta_vel(i)); }
	f32(g_tape, s.delta_ang_dt);
	f32(g_tape, s.delta_vel_dt);
	fprintf(g_tape, " %d %d %d\n", s.delta_vel_clipping[0], s.delta_vel_clipping[1], s.delta_vel_clipping[2]);
}

void tape_mag(const magSample &s)
{
	if (!g_tape) { return; }
	fprintf(g_tape, "M %llu", (unsigned long long)s.time_us);
	for (int i = 0; i < 3; i++) { f32(g_tape, s.mag(i)); }
	fprintf(g_tape, " %d\n", s.reset);
}

void tape_baro(const baroSample &s)
{
	if (!g_tape) { return; }
	fprintf(g_tape, "B %llu", (unsigned long long)s.time_us);
	f32(g_tape, s.hgt);
	fprintf(g_tape, " %d\n", s.reset);
}

void tape_gps(const gnssSample &s, bool armed, bool in_air, bool at_rest)
{
	if (!g_tape) { return; }
	fprintf(g_tape, "G %llu", (unsigned long long)s.time_us);
	f64(g_tape, s.lat);
	f64(g_tape, s.lon);
	f32(g_tape, s.alt);
	for (int i = 0; i < 3; i++) { f32(g_tape, s.vel(i)); }
	f32(g_tape, s.hacc);
	f32(g_tape, s.vacc);
	f32(g_tape, s.sacc);
	fprintf(g_tape, " %d %d", s.fix_type, s.nsats);
	f32(g_tape, s.pdop);
	fprintf(g_tape, " %d %d", s.spoofed, s.jammed);
	for (int i = 0; i < 3; i++) { f32(g_tape, s.pos_body(i)); }
	fprintf(g_tape, " %d %d %d %d %d %d\n", s.usable, s.sacc_passes_strict, s.selection_count, armed, in_air, at_rest);
}

void tape_airspeed(const airspeedSample &s)
{
	if (!g_tape) { return; }
	fprintf(g_tape, "A %llu", (unsigned long long)s.time_us);
	f32(g_tape, s.true_airspeed);
	f32(g_tape, s.eas2tas);
	fprintf(g_tape, "\n");
}

void tape_flag(const char *name, bool value)
{
	if (g_tape) { fprintf(g_tape, "F %s %d\n", name, value); }
}

void tape_unsupported(const char *what)
{
	if (g_tape) { fprintf(g_tape, "X %s\n", what); }
}

static void write_outputs(Ekf &e, bool ok)
{
	if (!g_out) { return; }
	fprintf(g_out, "O %d %llu", ok, (unsigned long long)e._time_delayed_us);
	const auto s = e._state.vector();
	for (int i = 0; i < 25; i++) { f32(g_out, s(i)); }
	f64(g_out, e._gpos.latitude_deg());
	f64(g_out, e._gpos.longitude_deg());
	f32(g_out, e._gpos.altitude());
	for (int i = 0; i < State::size; i++) { f32(g_out, e.P(i, i)); }
	const auto &r = e._state_reset_status.reset_count;
	fprintf(g_out, " %llu %u %u %u %u %u %u %u %u", (unsigned long long)e._control_status.value, e._fault_status.value,
		e._information_events.value, r.velNE, r.velD, r.posNE, r.posD, r.quat, r.hagl);
	for (const auto *a : {&e._aid_src_airspeed, &e._aid_src_sideslip}) {
		f32(g_out, a->innovation);
		f32(g_out, a->innovation_variance);
		f32(g_out, a->test_ratio);
		fprintf(g_out, " %d %d", a->innovation_rejected, a->fused);
	}
	f32(g_out, e._yawEstimator._true_airspeed);
	f32(g_out, e._yawEstimator.getYaw());
	f32(g_out, e._yawEstimator.getYawVar());
	fprintf(g_out, "\n");
}

void tape_update(Ekf &e, bool ok)
{
	if (g_tape) { fprintf(g_tape, "U\n"); }
	write_outputs(e, ok);
}

void tape_after_imu(Ekf &e)
{
	if (!g_out) { return; }
	const auto &op = e._output_predictor;
	fprintf(g_out, "Y");
	const Quatf q = op.getQuaternion();
	for (int i = 0; i < 4; i++) { f32(g_out, q(i)); }
	const Vector3f v = op.getVelocity();
	for (int i = 0; i < 3; i++) { f32(g_out, v(i)); }
	const LatLonAlt lla = op.getLatLonAlt();
	f64(g_out, lla.latitude_deg());
	f64(g_out, lla.longitude_deg());
	f32(g_out, lla.altitude());
	fprintf(g_out, "\n");
}

struct Param {
	const char *name;
	double value;
};

// EKF2 parameter defaults (src/modules/ekf2/*.yaml) as EKF2.cpp copies them into the estimator,
// plus SITL's EKF2_GPS_YAW_RST 0.5 (ROMFS init.d-posix/rcS). The x500 airframe sets only drag terms.
static const Param kParams[] = {
	{"EKF2_PREDICT_US", 10000}, {"EKF2_DELAY_MAX", 200}, {"EKF2_IMU_CTRL", 7}, {"EKF2_VEL_LIM", 100},
	{"EKF2_SENS_EN", 8191}, {"EKF2_HGT_REF", 1}, {"EKF2_GYR_NOISE", 0.015}, {"EKF2_ACC_NOISE", 0.35},
	{"EKF2_GYR_B_NOISE", 0.001}, {"EKF2_ACC_B_NOISE", 0.003}, {"EKF2_WIND_NSD", 0.05}, {"EKF2_GBIAS_INIT", 0.1},
	{"EKF2_ABIAS_INIT", 0.2}, {"EKF2_ANGERR_INIT", 0.1}, {"EKF2_BARO_CTRL", 1}, {"EKF2_BARO_DELAY", 0},
	{"EKF2_BARO_NOISE", 3.5}, {"EKF2_BARO_GATE", 5.0}, {"EKF2_GND_EFF_DZ", 4.0}, {"EKF2_GND_MAX_HGT", 0.5},
	{"EKF2_GPS_CTRL", 7}, {"EKF2_GPS_MODE", 0}, {"EKF2_GPS_V_NOISE", 0.3}, {"EKF2_GPS_P_NOISE", 0.5},
	{"EKF2_GPS_P_GATE", 5.0}, {"EKF2_GPS_V_GATE", 5.0}, {"EKF2_GSF_TAS", 15.0}, {"EKF2_NOAID_NOISE", 10.0},
	{"EKF2_HDG_GATE", 2.6}, {"EKF2_HEAD_NOISE", 0.3}, {"EKF2_MAG_DELAY", 0}, {"EKF2_MAG_E_NOISE", 0.001},
	{"EKF2_MAG_B_NOISE", 0.0001}, {"EKF2_MAG_NOISE", 0.05}, {"EKF2_MAG_DECL", 0}, {"EKF2_MAG_GATE", 3.0},
	{"EKF2_DECL_TYPE", 3}, {"EKF2_MAG_TYPE", 0}, {"EKF2_MAG_ACCLIM", 0.5}, {"EKF2_SYNT_MAG_Z", 0},
	{"EKF2_MAG_CHECK", 1}, {"EKF2_MAG_CHK_STR", 0.2}, {"EKF2_MAG_CHK_INC", 20.0}, {"EKF2_NOAID_TOUT", 5000000},
	{"EKF2_ABL_LIM", 0.4}, {"EKF2_ABL_ACCLIM", 25.0}, {"EKF2_ABL_GYRLIM", 3.0}, {"EKF2_ABL_TAU", 0.5},
	{"EKF2_GYR_B_LIM", 0.15}, {"EKF2_MIN_RNG", 0.01}, {"EKF2_TERR_NOISE", 5.0}, {"EKF2_TERR_GRAD", 0.5},
	{"EKF2_RNG_CTRL", 1}, {"EKF2_RNG_FOG", 1.0}, {"EKF2_RNG_SFE", 0.05}, {"EKF2_ARSP_THR", 0.0},
	{"EKF2_DRAG_CTRL", 0}, {"EKF2_MCOEF", 0.12}, {"EKF2_BCOEF_X", 0.0}, {"EKF2_BCOEF_Y", 0.0},
	{"EKF2_GPS_YAW_RST", 0.5}, {"EKF2_ASP_DELAY", 100}, {"EKF2_TAS_GATE", 5.0}, {"EKF2_EAS_NOISE", 1.4},
	{"EKF2_FUSE_BETA", 0}, {"EKF2_BETA_GATE", 5.0}, {"EKF2_BETA_NOISE", 0.3}, {"EKF2_ASPD_MAX", 20.0},
};

static void apply_param(Ekf &e, const char *name, double v)
{
	parameters &p = *e.getParamHandle();
	FusionControl &fc = *e.getFusionControlHandle();
#define F(N, field) if (!strcmp(name, N)) { p.field = (float)v; return; }
#define I(N, field) if (!strcmp(name, N)) { p.field = (int32_t)v; return; }
	I("EKF2_PREDICT_US", ekf2_predict_us) F("EKF2_DELAY_MAX", ekf2_delay_max) I("EKF2_IMU_CTRL", ekf2_imu_ctrl)
	F("EKF2_VEL_LIM", ekf2_vel_lim) I("EKF2_HGT_REF", ekf2_hgt_ref) F("EKF2_GYR_NOISE", ekf2_gyr_noise)
	F("EKF2_ACC_NOISE", ekf2_acc_noise) F("EKF2_GYR_B_NOISE", ekf2_gyr_b_noise) F("EKF2_ACC_B_NOISE", ekf2_acc_b_noise)
	F("EKF2_WIND_NSD", ekf2_wind_nsd) F("EKF2_GBIAS_INIT", ekf2_gbias_init) F("EKF2_ABIAS_INIT", ekf2_abias_init)
	F("EKF2_ANGERR_INIT", ekf2_angerr_init) I("EKF2_BARO_CTRL", ekf2_baro_ctrl) F("EKF2_BARO_DELAY", ekf2_baro_delay)
	F("EKF2_BARO_NOISE", ekf2_baro_noise) F("EKF2_BARO_GATE", ekf2_baro_gate) F("EKF2_GND_EFF_DZ", ekf2_gnd_eff_dz)
	F("EKF2_GND_MAX_HGT", ekf2_gnd_max_hgt) I("EKF2_GPS_CTRL", ekf2_gps_ctrl) I("EKF2_GPS_MODE", ekf2_gps_mode)
	F("EKF2_GPS_V_NOISE", ekf2_gps_v_noise) F("EKF2_GPS_P_NOISE", ekf2_gps_p_noise) F("EKF2_GPS_P_GATE", ekf2_gps_p_gate)
	F("EKF2_GPS_V_GATE", ekf2_gps_v_gate) F("EKF2_GSF_TAS", ekf2_gsf_tas) F("EKF2_NOAID_NOISE", ekf2_noaid_noise)
	F("EKF2_HDG_GATE", ekf2_hdg_gate) F("EKF2_HEAD_NOISE", ekf2_head_noise) F("EKF2_MAG_DELAY", ekf2_mag_delay)
	F("EKF2_MAG_E_NOISE", ekf2_mag_e_noise) F("EKF2_MAG_B_NOISE", ekf2_mag_b_noise) F("EKF2_MAG_NOISE", ekf2_mag_noise)
	F("EKF2_MAG_DECL", ekf2_mag_decl) F("EKF2_MAG_GATE", ekf2_mag_gate) I("EKF2_DECL_TYPE", ekf2_decl_type)
	I("EKF2_MAG_TYPE", ekf2_mag_type) F("EKF2_MAG_ACCLIM", ekf2_mag_acclim) I("EKF2_SYNT_MAG_Z", ekf2_synt_mag_z)
	I("EKF2_MAG_CHECK", ekf2_mag_check) F("EKF2_MAG_CHK_STR", ekf2_mag_chk_str) F("EKF2_MAG_CHK_INC", ekf2_mag_chk_inc)
	I("EKF2_NOAID_TOUT", ekf2_noaid_tout) F("EKF2_ABL_LIM", ekf2_abl_lim) F("EKF2_ABL_ACCLIM", ekf2_abl_acclim)
	F("EKF2_ABL_GYRLIM", ekf2_abl_gyrlim) F("EKF2_ABL_TAU", ekf2_abl_tau) F("EKF2_GYR_B_LIM", ekf2_gyr_b_lim)
	F("EKF2_MIN_RNG", ekf2_min_rng) F("EKF2_TERR_NOISE", ekf2_terr_noise) F("EKF2_TERR_GRAD", ekf2_terr_grad)
	I("EKF2_RNG_CTRL", ekf2_rng_ctrl) F("EKF2_RNG_FOG", ekf2_rng_fog) F("EKF2_RNG_SFE", ekf2_rng_sfe)
	F("EKF2_ARSP_THR", ekf2_arsp_thr) I("EKF2_DRAG_CTRL", ekf2_drag_ctrl) F("EKF2_MCOEF", ekf2_mcoef)
	F("EKF2_BCOEF_X", ekf2_bcoef_x) F("EKF2_BCOEF_Y", ekf2_bcoef_y)
	F("EKF2_ASP_DELAY", ekf2_asp_delay) F("EKF2_TAS_GATE", ekf2_tas_gate) F("EKF2_EAS_NOISE", ekf2_eas_noise)
	I("EKF2_FUSE_BETA", ekf2_fuse_beta) F("EKF2_BETA_GATE", ekf2_beta_gate) F("EKF2_BETA_NOISE", ekf2_beta_noise)
	F("EKF2_ASPD_MAX", ekf2_aspd_max)
#undef F
#undef I
	if (!strcmp(name, "EKF2_SENS_EN")) {
		const int32_t m = (int32_t)v;
		fc.gps.enabled = m & (1 << 0);
		fc.of.enabled = m & (1 << 2);
		fc.ev.enabled = m & (1 << 3);
		for (int i = 0; i < MAX_AGP_INSTANCES; i++) { fc.agp[i].enabled = m & (1 << (4 + i)); }
		fc.baro.enabled = m & (1 << 8);
		fc.rng.enabled = m & (1 << 9);
		fc.mag.enabled = m & (1 << 10);
		fc.aspd.enabled = m & (1 << 11);
		fc.rngbcn.enabled = m & (1 << 12);
		return;
	}
	if (!strcmp(name, "EKF2_GPS_YAW_RST")) { e.set_gnss_yaw_reset_wait((uint32_t)(v * 1e6)); return; }
	fprintf(stderr, "unknown parameter %s\n", name);
	exit(2);
}

static void set_param(Ekf &e, const char *name, double value)
{
	if (g_tape) { fprintf(g_tape, "P %s %.17g\n", name, value); }
	apply_param(e, name, value);
}

// Fixed-wing scenarios enable airspeed fusion above 2 m/s and synthetic sideslip fusion.
static void configure(Ekf &e, const std::string &scenario)
{
	for (const auto &p : kParams) { set_param(e, p.name, p.value); }
	if (scenario.rfind("sim_fw", 0) == 0) {
		set_param(e, "EKF2_ARSP_THR", 2.0);
		set_param(e, "EKF2_FUSE_BETA", 1);
	}
	e.updateParameters();
}

// Fixed-wing-like flight heading 45 degrees at 6 m/s ground speed, airspeed 100 Hz (5 m/s true, so the wind is a
// 1 m/s tailwind): wind start from airspeed, gate rejections, airspeed loss and 10 s fusion failure, sideslip with
// and without airspeed, dead reckoning on air data after GNSS loss, fixed-wing and transition flag changes.
static void scenario_fw(SensorSimulator &sim, EkfTap &ekf, const std::string &name)
{
	const Vector3f cruise(4.2426407f, 4.2426407f, 0.f);
	sim.simulateOrientation(Quatf(Eulerf(0.f, 0.f, math::radians(45.f))));
	ekf.set_is_fixed_wing(true);

	if (name == "sim_fw_short") {
		sim._gps.setMinRequiredGnssHealthTime(1000000);
		sim.startGps();
		sim.startAirspeedSensor();
		sim.runSeconds(2.5f);
		ekf.set_vehicle_at_rest(false);
		sim.setTrajectoryTargetVelocity(cruise);
		sim.runTrajectorySeconds(1.f);
		ekf.set_in_air_status(true);
		sim._airspeed.setData(5.f, 4.8f);
		sim.runTrajectorySeconds(2.5f);
		sim._airspeed.setData(25.f, 24.f);
		sim.runTrajectorySeconds(0.5f);
		sim._airspeed.setData(5.f, 4.8f);
		sim.runTrajectorySeconds(0.5f);
		sim.stopGps();
		sim.runTrajectorySeconds(2.f);
		sim.startGps();
		sim.runTrajectorySeconds(0.5f);

	} else if (name == "sim_fw") {
		sim.startAirspeedSensor();
		sim.runSeconds(2);
		sim.startGps();
		sim.runSeconds(10);
		ekf.set_in_air_status(true);
		ekf.set_vehicle_at_rest(false);
		sim.setTrajectoryTargetVelocity(cruise);
		sim.runTrajectorySeconds(1.5f);
		sim._airspeed.setData(5.f, 4.8f);
		sim.runTrajectorySeconds(12);
		sim._airspeed.setData(25.f, 24.f);
		sim.runTrajectorySeconds(2);
		sim._airspeed.setData(5.f, 4.8f);
		sim.runTrajectorySeconds(4);
		sim.stopAirspeedSensor();
		sim.runTrajectorySeconds(3);
		sim.startAirspeedSensor();
		sim.runTrajectorySeconds(5);
		sim.stopGps();
		sim.runTrajectorySeconds(20);
		sim.startGps();
		sim.runTrajectorySeconds(10);
		ekf.set_is_fixed_wing(false);
		sim.runTrajectorySeconds(3);
		ekf.set_is_fixed_wing(true);
		sim.runTrajectorySeconds(5);
		sim._airspeed.setData(25.f, 24.f);
		sim.runTrajectorySeconds(12);
		sim._airspeed.setData(5.f, 4.8f);
		sim.runTrajectorySeconds(6);
		sim.setTrajectoryTargetVelocity(Vector3f(0.f, 0.f, 0.f));
		sim._airspeed.setData(0.f, 0.f);
		sim.runTrajectorySeconds(4);
		ekf.set_in_air_status(false);
		ekf.set_vehicle_at_rest(true);
		sim.runTrajectorySeconds(4);

	} else if (name == "sim_fw_beta") {
		sim.runSeconds(2);
		sim.startGps();
		sim.runSeconds(10);
		ekf.set_in_air_status(true);
		ekf.set_vehicle_at_rest(false);
		sim.setTrajectoryTargetVelocity(cruise);
		sim.runTrajectorySeconds(10);
		sim.stopGps();
		sim.runTrajectorySeconds(9);
		sim._airspeed.setData(5.f, 4.8f);
		sim.startAirspeedSensor();
		sim.runTrajectorySeconds(10);
		sim.startGps();
		sim.runTrajectorySeconds(8);
		ekf.set_is_fixed_wing(false);
		sim.runTrajectorySeconds(3);
		ekf.set_in_transition(true);
		sim.runTrajectorySeconds(4);
		ekf.set_in_transition(false);
		ekf.set_is_fixed_wing(true);
		sim.runTrajectorySeconds(3);
		sim.stopAirspeedSensor();
		sim.runTrajectorySeconds(12);

	} else {
		fprintf(stderr, "unknown scenario %s\n", name.c_str());
		exit(2);
	}
}

// Scenarios on PX4's sensor simulator: IMU 200 Hz, mag and baro 80 Hz, GNSS 5 Hz.
static void scenario_sim(SensorSimulator &sim, EkfTap &ekf, const std::string &name)
{
	sim.runMicroseconds(10000);
	ekf.set_in_air_status(false);
	ekf.set_vehicle_at_rest(true);

	if (name == "sim_ground") {
		sim.runSeconds(12);
		sim.startGps();
		sim.runSeconds(28);
		sim._mag.setBias(Vector3f(0.05f, -0.02f, 0.01f));
		sim.runSeconds(10);
		sim._gps.setFixType(1);
		sim.runSeconds(8);
		sim._gps.setFixType(3);
		sim.runSeconds(20);

	} else if (name == "sim_flight") {
		sim.setImuBias(Vector3f(0.05f, -0.03f, 0.08f), Vector3f(0.002f, -0.001f, 0.003f));
		sim.runSeconds(10);
		sim.startGps();
		sim.runSeconds(25);
		ekf.set_in_air_status(true);
		ekf.set_vehicle_at_rest(false);
		sim.setTrajectoryTargetVelocity(Vector3f(2.f, -1.f, -1.5f));
		sim.runTrajectorySeconds(8);
		sim.setTrajectoryTargetVelocity(Vector3f(-1.f, 3.f, 0.5f));
		sim.runTrajectorySeconds(8);
		sim.stopGps();
		sim.runTrajectorySeconds(12);
		sim.startGps();
		sim.runTrajectorySeconds(10);
		sim.stopBaro();
		sim.runTrajectorySeconds(6);
		sim.startBaro();
		sim.setTrajectoryTargetVelocity(Vector3f(0.f, 0.f, 0.f));
		sim.runTrajectorySeconds(10);

	} else if (name == "sim_short") {
		sim._gps.setMinRequiredGnssHealthTime(1000000);
		sim.startGps();
		sim.runSeconds(3);
		ekf.set_in_air_status(true);
		ekf.set_vehicle_at_rest(false);
		sim.setTrajectoryTargetVelocity(Vector3f(1.5f, -1.f, -1.f));
		sim.runTrajectorySeconds(3);
		sim.stopGps();
		sim.runTrajectorySeconds(1.5f);
		sim.startGps();
		sim.runTrajectorySeconds(1.5f);

	} else if (name == "sim_nogps") {
		sim.runSeconds(15);
		ekf.set_vehicle_at_rest(false);
		sim.runSeconds(3);
		ekf.set_in_air_status(true);
		ekf.set_vehicle_at_rest(false);
		sim._imu.setData(Vector3f(0.3f, -0.2f, -CONSTANTS_ONE_G), Vector3f(0.02f, -0.01f, 0.2f));
		sim.runSeconds(10);
		sim._imu.setData(Vector3f(0.f, 0.f, -CONSTANTS_ONE_G), Vector3f(0.f, 0.f, 0.f));
		sim.runSeconds(10);

	} else if (name.rfind("sim_fw", 0) == 0) {
		scenario_fw(sim, ekf, name);

	} else {
		fprintf(stderr, "unknown scenario %s\n", name.c_str());
		exit(2);
	}
}

static void gen(const std::string &scenario, const std::string &dir, double seconds)
{
	g_tape = fopen((dir + "/" + scenario + ".tape").c_str(), "w");
	g_out = fopen((dir + "/" + scenario + ".out").c_str(), "w");

	auto ekf = std::make_shared<EkfTap>();
	configure(ekf->e, scenario);
	SensorSimulator sim(ekf);

	if (scenario.rfind("sim_", 0) == 0) {
		scenario_sim(sim, *ekf, scenario);

	} else {
		sim.loadSensorDataFromFile(scenario);
		sim.startGps();
		sim.runReplaySeconds((float)seconds);
	}

	fclose(g_tape);
	fclose(g_out);
	g_tape = nullptr;
	g_out = nullptr;
}

struct Call {
	char kind;
	imuSample imu;
	magSample mag;
	baroSample baro;
	gnssSample gps;
	airspeedSample asp;
	char name[16];
	bool value;
	std::string pname;
	double pvalue;
};

static std::vector<Call> load_tape(const char *path)
{
	std::vector<Call> calls;
	FILE *f = fopen(path, "r");
	if (!f) { perror(path); exit(1); }
	char line[1024];
	while (fgets(line, sizeof(line), f)) {
		Call c{};
		c.kind = line[0];
		unsigned long long t = 0;
		int a, b, d, x, y, z, w, u;
		char pname[64];
		switch (c.kind) {
		case 'P':
			sscanf(line + 2, "%63s %lf", pname, &c.pvalue);
			c.pname = pname;
			break;
		case 'I':
			sscanf(line + 2, "%llu %f %f %f %f %f %f %f %f %d %d %d", &t, &c.imu.delta_ang(0), &c.imu.delta_ang(1),
			       &c.imu.delta_ang(2), &c.imu.delta_vel(0), &c.imu.delta_vel(1), &c.imu.delta_vel(2), &c.imu.delta_ang_dt,
			       &c.imu.delta_vel_dt, &a, &b, &d);
			c.imu.time_us = t;
			c.imu.delta_vel_clipping[0] = a;
			c.imu.delta_vel_clipping[1] = b;
			c.imu.delta_vel_clipping[2] = d;
			break;
		case 'M':
			sscanf(line + 2, "%llu %f %f %f %d", &t, &c.mag.mag(0), &c.mag.mag(1), &c.mag.mag(2), &a);
			c.mag.time_us = t;
			c.mag.reset = a;
			break;
		case 'B':
			sscanf(line + 2, "%llu %f %d", &t, &c.baro.hgt, &a);
			c.baro.time_us = t;
			c.baro.reset = a;
			break;
		case 'G':
			sscanf(line + 2, "%llu %lf %lf %f %f %f %f %f %f %f %d %d %f %d %d %f %f %f %d %d %d %d %d %d", &t, &c.gps.lat,
			       &c.gps.lon, &c.gps.alt, &c.gps.vel(0), &c.gps.vel(1), &c.gps.vel(2), &c.gps.hacc, &c.gps.vacc,
			       &c.gps.sacc, &a, &b, &c.gps.pdop, &d, &x, &c.gps.pos_body(0), &c.gps.pos_body(1), &c.gps.pos_body(2),
			       &y, &z, &w, &u, &u, &u);
			c.gps.time_us = t;
			c.gps.fix_type = a;
			c.gps.nsats = b;
			c.gps.spoofed = d;
			c.gps.jammed = x;
			c.gps.usable = y;
			c.gps.sacc_passes_strict = z;
			c.gps.selection_count = w;
			break;
		case 'A':
			sscanf(line + 2, "%llu %f %f", &t, &c.asp.true_airspeed, &c.asp.eas2tas);
			c.asp.time_us = t;
			break;
		case 'F':
			sscanf(line + 2, "%15s %d", c.name, &a);
			c.value = a;
			break;
		default:
			break;
		}
		calls.push_back(c);
	}
	fclose(f);
	return calls;
}

static void replay(Ekf &e, const std::vector<Call> &calls)
{
	for (const Call &c : calls) {
		switch (c.kind) {
		case 'P': apply_param(e, c.pname.c_str(), c.pvalue); break;
		case 'I': e.setIMUData(c.imu); tape_after_imu(e); break;
		case 'M': e.setMagData(c.mag); break;
		case 'B': e.setBaroData(c.baro); break;
		case 'A': e.setAirspeedData(c.asp); break;
		case 'G': e.setGpsData(c.gps); break;
		case 'F':
			if (!strcmp(c.name, "in_air")) { e.set_in_air_status(c.value); }
			else if (!strcmp(c.name, "at_rest")) { e.set_vehicle_at_rest(c.value); }
			else if (!strcmp(c.name, "fixed_wing")) { e.set_is_fixed_wing(c.value); }
			else if (!strcmp(c.name, "in_transition")) { e.set_in_transition(c.value); }
			break;
		case 'U': {
				bool ok = e.update();
				write_outputs(e, ok);
				break;
			}
		default: break;
		}
	}
}

static bool g_params_done = false;

static void replay_timed(Ekf &e, const std::vector<Call> &calls)
{
	for (const Call &c : calls) {
		switch (c.kind) {
		case 'P':
			if (!g_params_done) { apply_param(e, c.pname.c_str(), c.pvalue); }
			break;
		case 'I':
			if (!g_params_done) { e.updateParameters(); g_params_done = true; }
			e.setIMUData(c.imu);
			break;
		case 'M': e.setMagData(c.mag); break;
		case 'B': e.setBaroData(c.baro); break;
		case 'A': e.setAirspeedData(c.asp); break;
		case 'G': e.setGpsData(c.gps); break;
		case 'F':
			if (!strcmp(c.name, "in_air")) { e.set_in_air_status(c.value); }
			else if (!strcmp(c.name, "at_rest")) { e.set_vehicle_at_rest(c.value); }
			else if (!strcmp(c.name, "fixed_wing")) { e.set_is_fixed_wing(c.value); }
			else if (!strcmp(c.name, "in_transition")) { e.set_in_transition(c.value); }
			break;
		case 'U': e.update(); break;
		default: break;
		}
	}
}

int main(int argc, char **argv)
{
	if (argc >= 4 && !strcmp(argv[1], "gen")) {
		gen(argv[2], argv[3], argc >= 5 ? atof(argv[4]) : 30.0);
		return 0;
	}

	if (argc >= 4 && !strcmp(argv[1], "replay")) {
		const auto calls = load_tape(argv[2]);
		g_out = fopen(argv[3], "w");
		auto e = std::make_unique<Ekf>();
		replay(*e, calls);
		bool first_params = true;
		(void)first_params;
		fclose(g_out);
		return 0;
	}

	if (argc >= 4 && !strcmp(argv[1], "bench")) {
		const auto calls = load_tape(argv[2]);
		const int reps = atoi(argv[3]);
		fflush(stdout);
		FILE *saved = fdopen(dup(fileno(stdout)), "w");
		freopen("/dev/null", "w", stdout);
		size_t imu = 0;
		for (const Call &c : calls) { imu += c.kind == 'I'; }
		double best = 1e30;
		double check = 0;
		for (int r = 0; r < reps; r++) {
			auto e = std::make_unique<Ekf>();
			g_params_done = false;
			const auto t0 = std::chrono::steady_clock::now();
			replay_timed(*e, calls);
			const auto t1 = std::chrono::steady_clock::now();
			best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count());
			check += e->_state.vector()(4) + e->P(5, 5);
		}
		fprintf(saved, "imu_samples %zu best_ns_per_imu %.1f check %.9g\n", imu, best / imu, check);
		return 0;
	}

	fprintf(stderr, "usage: ekfref gen <sim_ground|sim_flight|sim_nogps|sim_short|sim_fw|sim_fw_beta|sim_fw_short|replay.csv> <dir> [seconds]\n"
		"       ekfref replay <tape> <out>\n       ekfref bench <tape> <reps>\n");
	return 2;
}
