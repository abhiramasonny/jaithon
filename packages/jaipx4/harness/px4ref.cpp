// PX4's own controllers driven by synthetic sequences: reference outputs and timings for JaiPX4.
// Usage: px4ref gen <dir> <rows> | px4ref bench <dir> <iterations>

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <chrono>

#include <lib/rate_control/rate_control.hpp>
#include <AttitudeControl.hpp>
#include <PositionControl.hpp>
#include <ControlMath.hpp>
#include <ControlAllocationSequentialDesaturation.hpp>
#include <VehicleActuatorEffectiveness/ActuatorEffectivenessRotors.hpp>
#include <lib/mathlib/math/filter/LowPassFilter2p.hpp>
#include <lib/mathlib/math/filter/NotchFilter.hpp>
#include <lib/mathlib/math/filter/AlphaFilter.hpp>
#include <lib/mathlib/math/Functions.hpp>
#include <lib/mixer_module/functions/FunctionMotors.hpp>

using namespace matrix;

extern int px4ref_airmode;

#if defined(PX4REF_CRLIBM)
extern "C" {
float sinf(float x) { return (float)sin((double)x); }
float cosf(float x) { return (float)cos((double)x); }
float tanf(float x) { return (float)tan((double)x); }
float expf(float x) { return (float)exp((double)x); }
float acosf(float x) { return (float)acos((double)x); }
float asinf(float x) { return (float)asin((double)x); }
float atan2f(float y, float x) { return (float)atan2((double)y, (double)x); }
#if defined(__APPLE__)
struct __float2 __sincosf_stret(float x) { return {(float)sin((double)x), (float)cos((double)x)}; }
#endif
}
#endif

struct Params {
	std::map<std::string, float> v;

	Params()
	{
		const char *names[] = {"IMU_GYRO_CUTOFF", "IMU_DGYRO_CUTOFF", "IMU_GYRO_NF0_FRQ", "IMU_GYRO_NF0_BW", "IMU_GYRO_NF1_FRQ", "IMU_GYRO_NF1_BW",
				       "MC_ROLLRATE_P", "MC_ROLLRATE_I", "MC_ROLLRATE_D", "MC_ROLLRATE_FF", "MC_ROLLRATE_K", "MC_RR_INT_LIM",
				       "MC_PITCHRATE_P", "MC_PITCHRATE_I", "MC_PITCHRATE_D", "MC_PITCHRATE_FF", "MC_PITCHRATE_K", "MC_PR_INT_LIM",
				       "MC_YAWRATE_P", "MC_YAWRATE_I", "MC_YAWRATE_D", "MC_YAWRATE_FF", "MC_YAWRATE_K", "MC_YR_INT_LIM",
				       "MC_YAW_TQ_CUTOFF", "MC_ROLL_P", "MC_PITCH_P", "MC_YAW_P", "MC_YAW_WEIGHT", "MC_ROLLRATE_MAX", "MC_PITCHRATE_MAX",
				       "MC_YAWRATE_MAX", "MC_REF_W_N", "MC_REF_FF", "MC_REF_FF_MAX", "MPC_XY_P", "MPC_Z_P", "MPC_XY_VEL_P_ACC",
				       "MPC_XY_VEL_I_ACC", "MPC_XY_VEL_D_ACC", "MPC_Z_VEL_P_ACC", "MPC_Z_VEL_I_ACC", "MPC_Z_VEL_D_ACC", "MPC_XY_VEL_MAX",
				       "MPC_Z_VEL_MAX_UP", "MPC_Z_VEL_MAX_DN", "MPC_TILTMAX_AIR", "MPC_THR_MIN", "MPC_THR_MAX", "MPC_THR_HOVER",
				       "MPC_THR_XY_MARG", "MPC_ACC_DECOUPLE", "MC_AIRMODE", "THR_MDL_FAC", "CA_R_REV"
				      };
		const float values[] = {40.f, 20.f, 0.f, 20.f, 0.f, 20.f,
					0.15f, 0.2f, 0.003f, 0.f, 1.f, 0.3f,
					0.15f, 0.2f, 0.003f, 0.f, 1.f, 0.3f,
					0.2f, 0.1f, 0.f, 0.f, 1.f, 0.3f,
					2.f, 4.f, 4.f, 2.8f, 0.4f, 220.f, 220.f,
					200.f, 50.f, 0.f, 100.f, 0.95f, 1.f, 1.8f,
					0.4f, 0.2f, 4.f, 2.f, 0.f, 12.f,
					3.f, 1.5f, 45.f, 0.12f, 1.f, 0.6f,
					0.3f, 1.f, 0.f, 0.f, 0.f
				       };
		static_assert(sizeof(names) / sizeof(names[0]) == sizeof(values) / sizeof(values[0]), "table");

		for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) { v[names[i]] = values[i]; }
	}

	float get(const char *name) const
	{
		auto it = v.find(name);

		if (it == v.end()) { fprintf(stderr, "unknown parameter %s\n", name); exit(2); }

		return it->second;
	}
};

static const float kRotorPx[4] = {0.174f, -0.174f, 0.174f, -0.174f};
static const float kRotorPy[4] = {0.174f, -0.174f, -0.174f, 0.174f};
static const float kRotorKm[4] = {0.05f, 0.05f, -0.05f, -0.05f};

struct Rng {
	uint64_t s;
	explicit Rng(uint64_t seed) : s(seed * 2654435761u + 1) {}
	uint64_t next()
	{
		s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
		return s * 2685821657736338717ull;
	}
	float uniform(float lo, float hi) { return lo + (hi - lo) * (float)((next() >> 40) * (1.0 / 16777216.0)); }
	bool chance(float p) { return uniform(0.f, 1.f) < p; }
};

static void put(FILE *f, float x)
{
	if (std::isnan(x)) { fputs(" nan", f); }

	else if (std::isinf(x)) { fputs(x > 0 ? " inf" : " -inf", f); }

	else { fprintf(f, " %.9g", (double)x); }
}

static void puti(FILE *f, long long x) { fprintf(f, " %lld", x); }

struct Inner {
	float fs{250.f};
	math::LowPassFilter2p<float> lpf[3];
	math::NotchFilter<float> nf[2][3];
	AlphaFilter<float> dterm[3];
	Vector3f raw_prev{};
	uint64_t ts_last{0};

	RateControl rate;
	AlphaFilter<float> yaw_lpf;
	uint64_t last_run{0};
	Vector3f rates_sp{};
	Vector3f thrust_sp{};
	Vector<bool, 3> sat_pos;
	Vector<bool, 3> sat_neg;

	ControlAllocationSequentialDesaturation alloc;
	int n{4};
	int32_t reversible{0};
	float thr_fac{0.f};
	float esc_min[16], esc_max[16], esc_dis[16];

	Vector3f rates{}, accel{}, torque{};
	float motors[16];
	float esc[16];
	Vector<float, 6> unalloc;
	bool achieved{true};

	void setup(const Params &p, float sample_rate)
	{
		fs = sample_rate;

		for (int axis = 0; axis < 3; axis++) {
			lpf[axis].set_cutoff_frequency(fs, p.get("IMU_GYRO_CUTOFF"));
			lpf[axis].reset(0.f);
			nf[0][axis].setParameters(fs, p.get("IMU_GYRO_NF0_FRQ"), p.get("IMU_GYRO_NF0_BW"));
			nf[0][axis].reset();
			nf[1][axis].setParameters(fs, p.get("IMU_GYRO_NF1_FRQ"), p.get("IMU_GYRO_NF1_BW"));
			nf[1][axis].reset();

			if ((p.get("IMU_DGYRO_CUTOFF") > 0.f) && dterm[axis].setCutoffFreq(fs, p.get("IMU_DGYRO_CUTOFF"))) {
				dterm[axis].reset(0.f);

			} else {
				dterm[axis].setAlpha(1.f);
			}
		}

		const Vector3f rate_k(p.get("MC_ROLLRATE_K"), p.get("MC_PITCHRATE_K"), p.get("MC_YAWRATE_K"));
		rate.setPidGains(rate_k.emult(Vector3f(p.get("MC_ROLLRATE_P"), p.get("MC_PITCHRATE_P"), p.get("MC_YAWRATE_P"))),
				 rate_k.emult(Vector3f(p.get("MC_ROLLRATE_I"), p.get("MC_PITCHRATE_I"), p.get("MC_YAWRATE_I"))),
				 rate_k.emult(Vector3f(p.get("MC_ROLLRATE_D"), p.get("MC_PITCHRATE_D"), p.get("MC_YAWRATE_D"))));
		rate.setIntegratorLimit(Vector3f(p.get("MC_RR_INT_LIM"), p.get("MC_PR_INT_LIM"), p.get("MC_YR_INT_LIM")));
		rate.setFeedForwardGain(Vector3f(p.get("MC_ROLLRATE_FF"), p.get("MC_PITCHRATE_FF"), p.get("MC_YAWRATE_FF")));
		yaw_lpf.setCutoffFreq(p.get("MC_YAW_TQ_CUTOFF"));

		px4ref_airmode = (int)p.get("MC_AIRMODE");
		alloc.updateParameters();
		thr_fac = p.get("THR_MDL_FAC");
		reversible = (int32_t)p.get("CA_R_REV");

		ActuatorEffectivenessRotors::Geometry geometry{};
		geometry.num_rotors = n;

		for (int i = 0; i < n; i++) {
			geometry.rotors[i].position = Vector3f(kRotorPx[i], kRotorPy[i], 0.f);
			geometry.rotors[i].axis = Vector3f(0.f, 0.f, -1.f);
			geometry.rotors[i].thrust_coef = 6.5f;
			geometry.rotors[i].moment_ratio = kRotorKm[i];
			geometry.rotors[i].tilt_index = -1;
		}

		ActuatorEffectiveness::EffectivenessMatrix effectiveness{};
		ActuatorEffectivenessRotors::computeEffectivenessMatrix(geometry, effectiveness, 0);

		for (int row = 0; row < 6; row++) {
			bool all_entries_small = true;

			for (int m = 0; m < n; m++) {
				if (fabsf(effectiveness(row, m)) > 0.05f) { all_entries_small = false; }
			}

			if (all_entries_small) { effectiveness.row(row) = 0.f; }
		}

		ControlAllocation::ActuatorVector minimum, maximum, zero;

		for (int i = 0; i < ControlAllocation::NUM_ACTUATORS; i++) {
			minimum(i) = (i < n && (reversible & (1 << i))) ? -1.f : 0.f;
			maximum(i) = 1.f;
			esc_min[i] = (i < 4) ? 150.f : 0.f;
			esc_max[i] = 1000.f;
			esc_dis[i] = 0.f;
		}

		alloc.setNormalizeRPY(true);
		alloc.setActuatorMin(minimum);
		alloc.setActuatorMax(maximum);
		alloc.setEffectivenessMatrix(effectiveness, zero, zero, n, true);
		alloc.setActuatorSetpoint(zero);
	}

	void gyro(uint64_t ts, const float raw[3])
	{
		if (ts_last == 0 || (ts <= ts_last)) {
			ts_last = ts - 1e6f / fs;
		}

		const float inverse_dt_s = 1.f / math::constrain(((ts - ts_last) * 1e-6f), 0.00002f, 0.02f);
		ts_last = ts;

		for (int axis = 0; axis < 3; axis++) {
			float data[1] {raw[axis]};

			for (auto &notch : nf) {
				if (notch[axis].getNotchFreq() > 0.f) { notch[axis].applyArray(data, 1); }
			}

			lpf[axis].applyArray(data, 1);
			rates(axis) = data[0];

			const float angular_acceleration = (data[0] - raw_prev(axis)) * inverse_dt_s;
			accel(axis) = dterm[axis].update(angular_acceleration);
			raw_prev(axis) = data[0];
		}
	}

	void rateControl(uint64_t now, const float sp[3], bool armed, bool landed)
	{
		const float dt = math::constrain(((now - last_run) * 1e-6f), 0.000125f, 0.02f);
		last_run = now;
		rates_sp(0) = PX4_ISFINITE(sp[0]) ? sp[0] : rates(0);
		rates_sp(1) = PX4_ISFINITE(sp[1]) ? sp[1] : rates(1);
		rates_sp(2) = PX4_ISFINITE(sp[2]) ? sp[2] : rates(2);

		if (!armed) { rate.resetIntegral(); }

		rate.setSaturationStatus(sat_pos, sat_neg);
		Vector3f torque_setpoint = rate.update(rates, rates_sp, accel, dt, landed);
		torque_setpoint(2) = yaw_lpf.update(torque_setpoint(2), dt);
		torque(0) = PX4_ISFINITE(torque_setpoint(0)) ? torque_setpoint(0) : 0.f;
		torque(1) = PX4_ISFINITE(torque_setpoint(1)) ? torque_setpoint(1) : 0.f;
		torque(2) = PX4_ISFINITE(torque_setpoint(2)) ? torque_setpoint(2) : 0.f;
	}

	void allocate(const Vector<float, 6> &c)
	{
		alloc.setControlSetpoint(c);
		alloc.allocate();
		alloc.clipActuatorSetpoint();

		unalloc = alloc.getControlSetpoint() - alloc.getAllocatedControl();
		achieved = Vector3f(unalloc(0), unalloc(1), unalloc(2)).norm_squared() < 1e-6f;
		sat_pos = Vector<bool, 3>();
		sat_neg = Vector<bool, 3>();

		if (!achieved) {
			for (int i = 0; i < 3; i++) {
				if (unalloc(i) > FLT_EPSILON) { sat_pos(i) = true; }

				else if (unalloc(i) < -FLT_EPSILON) { sat_neg(i) = true; }
			}
		}

		const ControlAllocation::ActuatorVector &sp = alloc.getActuatorSetpoint();

		for (int i = 0; i < actuator_motors_s::NUM_CONTROLS; i++) {
			motors[i] = (i < n && PX4_ISFINITE(sp(i))) ? sp(i) : NAN;
			esc[i] = motors[i];
		}

		FunctionMotors::updateValues(reversible, thr_fac, esc, actuator_motors_s::NUM_CONTROLS);

		for (int i = 0; i < actuator_motors_s::NUM_CONTROLS; i++) {
			esc[i] = PX4_ISFINITE(esc[i]) ? math::interpolate(esc[i], -1.f, 1.f, esc_min[i], esc_max[i]) : esc_dis[i];
		}
	}

	void step(uint64_t ts, const float in[9], bool armed, bool landed)
	{
		gyro(ts, in);
		rateControl(ts, in + 3, armed, landed);
		Vector<float, 6> c;
		c(0) = torque(0);
		c(1) = torque(1);
		c(2) = torque(2);
		thrust_sp = Vector3f(in[6], in[7], in[8]);
		thrust_sp.nanToZero();
		c(3) = thrust_sp(0);
		c(4) = thrust_sp(1);
		c(5) = thrust_sp(2);
		allocate(c);
	}
};

struct Outer {
	PositionControl pos;
	AttitudeControl att;
	bool valid{false};
	bool sp_ok{false};
	vehicle_local_position_setpoint_s lps{};
	vehicle_attitude_setpoint_s att_sp{};
	Vector3f rate_sp{};

	void setup(const Params &p)
	{
		pos.setPositionGains(Vector3f(p.get("MPC_XY_P"), p.get("MPC_XY_P"), p.get("MPC_Z_P")));
		pos.setVelocityGains(Vector3f(p.get("MPC_XY_VEL_P_ACC"), p.get("MPC_XY_VEL_P_ACC"), p.get("MPC_Z_VEL_P_ACC")),
				     Vector3f(p.get("MPC_XY_VEL_I_ACC"), p.get("MPC_XY_VEL_I_ACC"), p.get("MPC_Z_VEL_I_ACC")),
				     Vector3f(p.get("MPC_XY_VEL_D_ACC"), p.get("MPC_XY_VEL_D_ACC"), p.get("MPC_Z_VEL_D_ACC")));
		pos.setHorizontalThrustMargin(p.get("MPC_THR_XY_MARG"));
		pos.setHoverThrust(p.get("MPC_THR_HOVER"));
		pos.decoupleHorizontalAndVecticalAcceleration(p.get("MPC_ACC_DECOUPLE") != 0.f);
		pos.setTiltLimit(math::radians(p.get("MPC_TILTMAX_AIR")));
		pos.setThrustLimits(p.get("MPC_THR_MIN"), p.get("MPC_THR_MAX"));
		pos.setVelocityLimits(p.get("MPC_XY_VEL_MAX"), p.get("MPC_Z_VEL_MAX_UP"), p.get("MPC_Z_VEL_MAX_DN"));

		att.setProportionalGain(Vector3f(p.get("MC_ROLL_P"), p.get("MC_PITCH_P"), p.get("MC_YAW_P")), p.get("MC_YAW_WEIGHT"));
		att.setRateLimit(Vector3f(math::radians(p.get("MC_ROLLRATE_MAX")), math::radians(p.get("MC_PITCHRATE_MAX")),
					  math::radians(p.get("MC_YAWRATE_MAX"))));
		att.setRefModelFrequency(p.get("MC_REF_W_N"));
		att.setFeedForwardGain(p.get("MC_REF_FF"));
		att.setFeedForwardLimit(math::radians(p.get("MC_REF_FF_MAX")));
	}

	void position(const float in[25], float dt, float hover)
	{
		PositionControlStates states{Vector3f(in), Vector3f(in + 3), Vector3f(in + 6), in[9]};
		pos.setState(states);
		trajectory_setpoint_s sp{};
		Vector3f(in + 10).copyTo(sp.position);
		Vector3f(in + 13).copyTo(sp.velocity);
		Vector3f(in + 16).copyTo(sp.acceleration);
		sp.yaw = in[19];
		sp.yawspeed = in[20];
		pos.setInputSetpoint(sp);

		if (PX4_ISFINITE(hover)) { pos.updateHoverThrust(hover); }

		valid = pos.update(dt);
		pos.getLocalPositionSetpoint(lps);
		att_sp = vehicle_attitude_setpoint_s{};
		pos.getAttitudeSetpoint(att_sp);
	}

	void attitude(const Quatf &qd, float yawspeed, float sp_dt, const Quatf &q)
	{
		sp_ok = att.setAttitudeSetpoint(qd, yawspeed, sp_dt);
		rate_sp = att.update(q);
	}

	void step(const float in[27], float hover = NAN)
	{
		position(in, in[25], hover);
		attitude(Quatf(att_sp.q_d), att_sp.yaw_sp_move_rate, in[26], Quatf(in + 21));
	}
};

static FILE *open_out(const char *dir, const char *name)
{
	std::string path = std::string(dir) + "/" + name;
	FILE *f = fopen(path.c_str(), "w");

	if (!f) { perror(path.c_str()); exit(1); }

	return f;
}

static void random_quat(Rng &r, float q[4])
{
	float n = 0.f;

	for (int i = 0; i < 4; i++) { q[i] = r.uniform(-1.f, 1.f); n += q[i] * q[i]; }

	n = sqrtf(n);

	for (int i = 0; i < 4; i++) { q[i] /= n; }
}

static void gen_filters(const char *dir, int rows)
{
	FILE *f = open_out(dir, "filters.txt");
	Rng r(11);
	const float lpf_cfg[][2] = {{250.f, 40.f}, {1000.f, 30.f}, {800.f, 80.f}, {250.f, 130.f}, {8000.f, 1.f}};

	for (auto &cfg : lpf_cfg) {
		math::LowPassFilter2p<float> lp(cfg[0], cfg[1]);
		fprintf(f, "S lpf fs=%.9g fc=%.9g\n", (double)cfg[0], (double)cfg[1]);

		for (int k = 0; k < rows; k++) {
			const bool reset = (k == 0) || r.chance(0.01f);
			const float x = r.chance(0.01f) ? NAN : r.uniform(-5.f, 5.f);
			const float y = reset ? lp.reset(x) : lp.apply(x);
			fputs("R", f); puti(f, reset); put(f, x); fputs(" ;", f); put(f, y); fputs("\n", f);
		}
	}

	const float notch_cfg[][3] = {{250.f, 60.f, 20.f}, {1000.f, 120.f, 30.f}, {800.f, 75.f, 10.f}, {250.f, 200.f, 20.f}};

	for (auto &cfg : notch_cfg) {
		math::NotchFilter<float> nf;
		nf.setParameters(cfg[0], cfg[1], cfg[2]);
		fprintf(f, "S notch fs=%.9g freq=%.9g bw=%.9g\n", (double)cfg[0], (double)cfg[1], (double)cfg[2]);

		for (int k = 0; k < rows; k++) {
			const float x = r.uniform(-5.f, 5.f) + 3.f * sinf(0.3f * k);
			const float y = nf.getNotchFreq() > 0.f ? nf.apply(x) : x;
			fputs("R", f); put(f, x); fputs(" ;", f); put(f, y); fputs("\n", f);
		}
	}

	const float alpha_cfg[] = {2.f, 20.f, 0.5f, 0.f};

	for (float fc : alpha_cfg) {
		AlphaFilter<float> af;
		af.setCutoffFreq(fc);
		fprintf(f, "S alpha fc=%.9g\n", (double)fc);

		for (int k = 0; k < rows; k++) {
			const float x = r.uniform(-5.f, 5.f);
			const float dt = r.uniform(0.0001f, 0.02f);
			const float y = af.update(x, dt);
			fputs("R", f); put(f, x); put(f, dt); fputs(" ;", f); put(f, y); fputs("\n", f);
		}
	}

	fprintf(f, "S wrap\n");

	for (int k = 0; k < rows; k++) {
		const float edges[] = {M_PI_F, -M_PI_F, 3.f * M_PI_F, 0.f, -0.f, NAN};
		const float x = (k < 6) ? edges[k] : r.uniform(-60.f, 60.f);
		fputs("R", f); put(f, x); fputs(" ;", f); put(f, matrix::wrap_pi(x)); fputs("\n", f);
	}

	fclose(f);
}

static void write_mix(FILE *f, Inner &in)
{
	Vector<float, 6> c;
	c.setAll(0.f);
	fputs("K", f);

	for (int axis = 0; axis < 6; axis++) {
		c.setAll(0.f);
		c(axis) = 1.f;
		in.alloc.setControlSetpoint(c);
		ControlAllocationPseudoInverse &pinv = in.alloc;
		pinv.ControlAllocationPseudoInverse::allocate();

		for (int i = 0; i < in.n; i++) { put(f, in.alloc.getActuatorSetpoint()(i)); }
	}

	fputs("\n", f);
}

static void gen_alloc(const char *dir, int rows)
{
	FILE *f = open_out(dir, "alloc.txt");
	Rng r(23);
	const int modes[] = {0, 1, 2, 0, 1, 2};
	const float fac[] = {0.f, 0.f, 0.f, 0.3f, 1.f, 0.6f};

	for (int s = 0; s < 6; s++) {
		Params p;
		p.v["MC_AIRMODE"] = (float)modes[s];
		p.v["THR_MDL_FAC"] = fac[s];
		Inner mix;
		mix.setup(p, 250.f);
		fprintf(f, "S alloc MC_AIRMODE=%d THR_MDL_FAC=%.9g\n", modes[s], (double)fac[s]);
		write_mix(f, mix);
		Inner in;
		in.setup(p, 250.f);

		for (int k = 0; k < rows; k++) {
			Vector<float, 6> c;
			const float span = r.chance(0.3f) ? 1.5f : 0.3f;
			c(0) = r.uniform(-span, span);
			c(1) = r.uniform(-span, span);
			c(2) = r.uniform(-span, span);
			c(3) = 0.f;
			c(4) = 0.f;
			c(5) = r.uniform(-1.1f, 0.05f);
			in.allocate(c);
			fputs("R", f);

			for (int j = 0; j < 6; j++) { put(f, c(j)); }

			fputs(" ;", f);

			for (int i = 0; i < 4; i++) { put(f, in.alloc.getActuatorSetpoint()(i)); }

			for (int j = 0; j < 6; j++) { put(f, in.unalloc(j)); }

			puti(f, in.achieved);

			for (int i = 0; i < 4; i++) { put(f, in.motors[i]); }

			for (int i = 0; i < 4; i++) { put(f, in.esc[i]); }

			fputs("\n", f);
		}
	}

	fclose(f);
}

static void inner_inputs(Rng &r, int rows, std::vector<uint64_t> &stamps, std::vector<float> &values, std::vector<int> &flags)
{
	uint64_t ts = 1000000;
	float g[3] = {0.f, 0.f, 0.f};
	float sp[3] = {0.f, 0.f, 0.f};
	float thrust = -0.6f;

	for (int k = 0; k < rows; k++) {
		if (r.chance(0.01f)) { ts -= 1000; }

		else if (r.chance(0.01f)) { ts += 30000; }

		else { ts += 4000 + (int)r.uniform(-300.f, 300.f); }

		for (int i = 0; i < 3; i++) {
			g[i] = 0.98f * g[i] + r.uniform(-0.2f, 0.2f);

			if (r.chance(0.02f)) { sp[i] = r.uniform(-3.f, 3.f); }
		}

		if (r.chance(0.02f)) { thrust = r.uniform(-1.f, 0.f); }

		const bool nan_sp = r.chance(0.02f);
		const bool nan_thr = r.chance(0.01f);
		stamps.push_back(ts);

		for (int i = 0; i < 3; i++) { values.push_back(g[i] + r.uniform(-0.05f, 0.05f)); }

		for (int i = 0; i < 3; i++) { values.push_back(nan_sp && i == 1 ? NAN : sp[i]); }

		values.push_back(r.uniform(-0.05f, 0.05f));
		values.push_back(r.uniform(-0.05f, 0.05f));
		values.push_back(nan_thr ? NAN : thrust);
		flags.push_back(r.chance(0.01f) ? 0 : 1);
		flags.push_back(r.chance(0.05f) ? 1 : 0);
	}
}

static void gen_inner(const char *dir, int rows)
{
	FILE *f = open_out(dir, "inner.txt");
	Rng r(37);
	const char *cfgs[] = {"fs=250", "fs=1000 IMU_GYRO_NF0_FRQ=120 IMU_GYRO_NF1_FRQ=60 MC_AIRMODE=1", "fs=800 MC_AIRMODE=2 THR_MDL_FAC=0.3 IMU_DGYRO_CUTOFF=0"};
	const float rates[] = {250.f, 1000.f, 800.f};

	for (int s = 0; s < 3; s++) {
		Params p;

		if (s == 1) { p.v["IMU_GYRO_NF0_FRQ"] = 120.f; p.v["IMU_GYRO_NF1_FRQ"] = 60.f; p.v["MC_AIRMODE"] = 1.f; }

		if (s == 2) { p.v["MC_AIRMODE"] = 2.f; p.v["THR_MDL_FAC"] = 0.3f; p.v["IMU_DGYRO_CUTOFF"] = 0.f; }

		Inner in;
		in.setup(p, rates[s]);
		fprintf(f, "S inner %s\n", cfgs[s]);
		std::vector<uint64_t> stamps;
		std::vector<float> values;
		std::vector<int> flags;
		inner_inputs(r, rows, stamps, values, flags);

		for (int k = 0; k < rows; k++) {
			const float *v = &values[k * 9];
			in.step(stamps[k], v, flags[k * 2], flags[k * 2 + 1]);
			rate_ctrl_status_s status{};
			in.rate.getRateControlStatus(status);
			fputs("R", f); puti(f, (long long)stamps[k]); puti(f, flags[k * 2]); puti(f, flags[k * 2 + 1]);

			for (int j = 0; j < 9; j++) { put(f, v[j]); }

			fputs(" ;", f);

			for (int j = 0; j < 3; j++) { put(f, in.rates(j)); }

			for (int j = 0; j < 3; j++) { put(f, in.accel(j)); }

			for (int j = 0; j < 3; j++) { put(f, in.torque(j)); }

			put(f, status.rollspeed_integ); put(f, status.pitchspeed_integ); put(f, status.yawspeed_integ);

			for (int i = 0; i < 4; i++) { put(f, in.motors[i]); }

			for (int i = 0; i < 4; i++) { put(f, in.esc[i]); }

			for (int j = 0; j < 6; j++) { put(f, in.unalloc(j)); }

			fputs("\n", f);
		}
	}

	fclose(f);
}

static void outer_inputs(Rng &r, int rows, std::vector<float> &values)
{
	float pos[3] = {0.f, 0.f, -2.f}, vel[3] = {0.f, 0.f, 0.f}, yaw = 0.3f;
	float psp[3] = {1.f, 0.5f, -3.f}, vsp[3] = {0.f, 0.f, 0.f}, asp[3] = {0.f, 0.f, 0.f};
	int mode = 0;
	float q[4] = {1.f, 0.f, 0.f, 0.f};

	for (int k = 0; k < rows; k++) {
		if (r.chance(0.03f)) { mode = (int)r.uniform(0.f, 6.f); }

		if (r.chance(0.05f)) { for (int i = 0; i < 3; i++) { psp[i] = r.uniform(-30.f, 30.f); vsp[i] = r.uniform(-8.f, 8.f); asp[i] = r.uniform(-6.f, 6.f); } }

		for (int i = 0; i < 3; i++) { vel[i] = 0.95f * vel[i] + r.uniform(-0.5f, 0.5f); pos[i] += 0.02f * vel[i]; }

		yaw += r.uniform(-0.05f, 0.05f);

		if (r.chance(0.2f)) { random_quat(r, q); }

		else { float n = 0.f; for (int i = 0; i < 4; i++) { q[i] += r.uniform(-0.05f, 0.05f); n += q[i] * q[i]; } n = sqrtf(n); for (int i = 0; i < 4; i++) { q[i] /= n; } }

		float sp_p[3], sp_v[3], sp_a[3];

		for (int i = 0; i < 3; i++) { sp_p[i] = psp[i]; sp_v[i] = vsp[i]; sp_a[i] = asp[i]; }

		const float N = NAN;

		switch (mode) {
		case 0: for (int i = 0; i < 3; i++) { sp_v[i] = N; sp_a[i] = N; } break;

		case 1: for (int i = 0; i < 3; i++) { sp_p[i] = N; sp_a[i] = N; } break;

		case 2: sp_p[2] = N; sp_a[0] = sp_a[1] = sp_a[2] = N; break;

		case 3: for (int i = 0; i < 3; i++) { sp_p[i] = N; sp_v[i] = N; } break;

		case 4: sp_v[0] = sp_v[1] = sp_v[2] = N; break;

		default: sp_p[0] = N; break;
		}

		for (int i = 0; i < 3; i++) { values.push_back(pos[i]); }

		for (int i = 0; i < 3; i++) { values.push_back(vel[i]); }

		for (int i = 0; i < 3; i++) { values.push_back(r.uniform(-1.f, 1.f)); }

		values.push_back(yaw);

		for (int i = 0; i < 3; i++) { values.push_back(sp_p[i]); }

		for (int i = 0; i < 3; i++) { values.push_back(sp_v[i]); }

		for (int i = 0; i < 3; i++) { values.push_back(sp_a[i]); }

		values.push_back(r.chance(0.1f) ? NAN : yaw + r.uniform(-1.f, 1.f));
		values.push_back(r.chance(0.5f) ? NAN : r.uniform(-1.f, 1.f));

		for (int i = 0; i < 4; i++) { values.push_back(q[i]); }

		const float dt = r.chance(0.02f) ? -1.f : r.uniform(0.003f, 0.025f);
		values.push_back(dt);
		values.push_back(dt);
		values.push_back(r.chance(0.05f) ? r.uniform(0.05f, 0.95f) : NAN);
	}
}

static void gen_outer(const char *dir, int rows)
{
	FILE *f = open_out(dir, "outer.txt");
	Rng r(41);
	const char *cfgs[] = {"", "MPC_ACC_DECOUPLE=0 MC_REF_FF=0.5 MC_REF_FF_MAX=30", "MC_YAW_WEIGHT=1 MPC_THR_XY_MARG=0.6 MPC_TILTMAX_AIR=70"};

	for (int s = 0; s < 3; s++) {
		Params p;

		if (s == 1) { p.v["MPC_ACC_DECOUPLE"] = 0.f; p.v["MC_REF_FF"] = 0.5f; p.v["MC_REF_FF_MAX"] = 30.f; }

		if (s == 2) { p.v["MC_YAW_WEIGHT"] = 1.f; p.v["MPC_THR_XY_MARG"] = 0.6f; p.v["MPC_TILTMAX_AIR"] = 70.f; }

		Outer o;
		o.setup(p);
		fprintf(f, "S outer %s\n", cfgs[s]);
		std::vector<float> values;
		outer_inputs(r, rows, values);

		for (int k = 0; k < rows; k++) {
			const float *v = &values[k * 28];
			o.step(v, v[27]);
			fputs("R", f);

			for (int j = 0; j < 28; j++) { put(f, v[j]); }

			fputs(" ;", f);
			puti(f, o.valid);
			put(f, o.lps.vx); put(f, o.lps.vy); put(f, o.lps.vz);

			for (int j = 0; j < 3; j++) { put(f, o.lps.acceleration[j]); }

			for (int j = 0; j < 3; j++) { put(f, o.lps.thrust[j]); }

			for (int j = 0; j < 4; j++) { put(f, o.att_sp.q_d[j]); }

			put(f, o.att_sp.thrust_body[2]);
			put(f, o.lps.yaw);
			put(f, o.lps.yawspeed);
			puti(f, o.sp_ok);

			for (int j = 0; j < 3; j++) { put(f, o.rate_sp(j)); }

			const Quatf &qr = o.att.getReferenceAttitude();

			for (int j = 0; j < 4; j++) { put(f, qr(j)); }

			fputs("\n", f);
		}
	}

	fclose(f);
}

static void gen_attitude(const char *dir, int rows)
{
	FILE *f = open_out(dir, "attitude.txt");
	Rng r(53);
	Params p;
	Outer o;
	o.setup(p);
	fprintf(f, "S attitude\n");
	float qd[4], q[4];
	random_quat(r, qd);
	random_quat(r, q);

	for (int k = 0; k < rows; k++) {
		if (r.chance(0.1f)) { random_quat(r, qd); }

		if (r.chance(0.3f)) { random_quat(r, q); }

		float qin[4];

		for (int i = 0; i < 4; i++) { qin[i] = qd[i] * (r.chance(0.02f) ? 0.f : r.uniform(0.5f, 2.f)); }

		if (r.chance(0.01f)) { qin[2] = NAN; }

		const float yawspeed = r.chance(0.3f) ? NAN : (r.chance(0.2f) ? 0.f : r.uniform(-2.f, 2.f));
		const float dt = r.chance(0.03f) ? -1.f : r.uniform(0.001f, 0.03f);
		o.attitude(Quatf(qin), yawspeed, dt, Quatf(q));
		fputs("R", f);

		for (int j = 0; j < 4; j++) { put(f, qin[j]); }

		put(f, yawspeed); put(f, dt);

		for (int j = 0; j < 4; j++) { put(f, q[j]); }

		fputs(" ;", f);
		puti(f, o.sp_ok);

		for (int j = 0; j < 3; j++) { put(f, o.rate_sp(j)); }

		const Quatf &qr = o.att.getReferenceAttitude();

		for (int j = 0; j < 4; j++) { put(f, qr(j)); }

		fputs("\n", f);
	}

	fclose(f);
}

static std::vector<std::vector<double>> read_rows(const char *dir, const char *name, int inputs)
{
	std::string path = std::string(dir) + "/" + name;
	FILE *f = fopen(path.c_str(), "r");

	if (!f) { perror(path.c_str()); exit(1); }

	std::vector<std::vector<double>> rows;
	char line[16384];

	while (fgets(line, sizeof line, f)) {
		if (line[0] != 'R') { if (line[0] == 'S' && !rows.empty()) { break; } continue; }

		std::vector<double> row;
		char *p = line + 1;

		for (int i = 0; i < inputs; i++) { row.push_back(strtod(p, &p)); }

		rows.push_back(row);
	}

	fclose(f);
	return rows;
}

template<typename F>
static double best_ns(int iterations, F &&body)
{
	double best = 1e30;

	for (int run = 0; run < 7; run++) {
		auto t0 = std::chrono::steady_clock::now();
		body();
		auto t1 = std::chrono::steady_clock::now();
		const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / iterations;

		if (ns < best) { best = ns; }
	}

	return best;
}

static void bench(const char *dir, int iterations)
{
	auto inner_rows = read_rows(dir, "inner.txt", 12);
	auto outer_rows = read_rows(dir, "outer.txt", 27);
	std::vector<uint64_t> stamps;
	std::vector<float> in_values;
	std::vector<int> flags;

	for (auto &row : inner_rows) {
		stamps.push_back((uint64_t)row[0]);

		for (int j = 3; j < 12; j++) { in_values.push_back((float)row[j]); }
	}

	std::vector<float> out_values;

	for (auto &row : outer_rows) { for (int j = 0; j < 27; j++) { out_values.push_back((float)row[j]); } }

	Params p;
	Inner in;
	in.setup(p, 250.f);
	const size_t nin = stamps.size();
	float inner_sum = 0.f;
	float outer_sum = 0.f;
	const double inner_ns = best_ns(iterations, [&]() {
		float total = 0.f;

		for (int k = 0; k < iterations; k++) {
			const size_t r = k % nin;
			in.step(stamps[r], &in_values[r * 9], true, false);
			total += in.motors[0];
		}

		inner_sum = total;
	});
	Outer o;
	o.setup(p);
	const size_t nout = outer_rows.size();
	const double outer_ns = best_ns(iterations, [&]() {
		float total = 0.f;

		for (int k = 0; k < iterations; k++) {
			o.step(&out_values[(k % nout) * 27]);
			total += o.rate_sp(0);
		}

		outer_sum = total;
	});
	printf("inner_ns %.2f sum %.9g\nouter_ns %.2f sum %.9g\n", inner_ns, (double)inner_sum, outer_ns, (double)outer_sum);
}

int main(int argc, char **argv)
{
	if (argc == 4 && strcmp(argv[1], "gen") == 0) {
		const int rows = atoi(argv[3]);
		gen_filters(argv[2], rows);
		gen_alloc(argv[2], rows);
		gen_inner(argv[2], rows);
		gen_attitude(argv[2], rows);
		gen_outer(argv[2], rows);
		return 0;
	}

	if (argc == 4 && strcmp(argv[1], "bench") == 0) {
		bench(argv[2], atoi(argv[3]));
		return 0;
	}

	fprintf(stderr, "usage: px4ref gen <dir> <rows> | px4ref bench <dir> <iterations>\n");
	return 2;
}
