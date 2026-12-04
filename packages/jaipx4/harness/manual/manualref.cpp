// manualref: drives PX4's own FlightModeManager task choice with FlightTaskAuto, FlightTaskDescend and the manual
// tasks (ManualAltitude, ManualAltitudeSmoothVel, ManualPosition, ManualAcceleration) over scripted stick flights
// and records inputs and outputs in autoref's row format: `manualref gen <dir> <scale>` or `manualref fixture <dir>`.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <random>
#include <string>
#include <vector>

#include <FlightTaskAuto.hpp>
#include <FlightTaskDescend.hpp>
#include <FlightTaskManualAltitude.hpp>
#include <FlightTaskManualAltitudeSmoothVel.hpp>
#include <FlightTaskManualPosition.hpp>
#include <FlightTaskManualAcceleration.hpp>
#include <Takeoff.hpp>
#include <lib/geo/geo.h>
#include <uORB/topics/failsafe_flags.h>
#include <uORB/topics/home_position.h>
#include <uORB/topics/manual_control_setpoint.h>
#include <uORB/topics/position_setpoint_triplet.h>
#include <uORB/topics/takeoff_status.h>
#include <uORB/topics/vehicle_land_detected.h>
#include <uORB/topics/vehicle_local_position.h>
#include <uORB/topics/vehicle_local_position_setpoint.h>
#include <uORB/topics/vehicle_status.h>

extern uint64_t autoref_now;
extern std::map<std::string, float> autoref_params;
void autoref_publish(const orb_metadata *meta, const void *data);
void autoref_clear_topics();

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

static void putd(FILE *f, double x)
{
	if (std::isnan(x)) { fputs(" nan", f); }

	else if (std::isinf(x)) { fputs(x > 0 ? " inf" : " -inf", f); }

	else { fprintf(f, " %.17g", x); }
}

static void puti(FILE *f, long long x) { fprintf(f, " %lld", x); }

struct Row {
	struct Item { std::string name; char kind; double d; long long i; };
	std::vector<Item> in, out;
	static std::vector<Item> prev;
	void f(const char *n, float v) { in.push_back({n, 'f', v, 0}); }
	void d(const char *n, double v) { in.push_back({n, 'd', v, 0}); }
	void i(const char *n, long long v) { in.push_back({n, 'i', 0, v}); }
	void of(const char *n, float v) { out.push_back({n, 'f', v, 0}); }
	void oi(const char *n, long long v) { out.push_back({n, 'i', 0, v}); }

	static bool same(const Item &a, const Item &b)
	{
		if (a.kind != b.kind) { return false; }

		if (a.kind == 'i') { return a.i == b.i; }

		if (a.kind == 'f') { const float x = (float)a.d, y = (float)b.d; return memcmp(&x, &y, sizeof(x)) == 0; }

		return memcmp(&a.d, &b.d, sizeof(a.d)) == 0;
	}

	void write(FILE *fp, bool header)
	{
		if (header) {
			fputs("H", fp);

			for (auto &x : in) { fprintf(fp, " %s:%c", x.name.c_str(), x.kind); }

			fputs(" ;", fp);

			for (auto &x : out) { fprintf(fp, " %s:%c", x.name.c_str(), x.kind); }

			fputc('\n', fp);
		}

		std::vector<Item> all = in;
		all.insert(all.end(), out.begin(), out.end());

		if (header) { prev.clear(); }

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
			x.kind == 'f' ? put(fp, (float)x.d) : x.kind == 'd' ? putd(fp, x.d) : puti(fp, x.i);
		}

		fputc('\n', fp);
		prev = all;
		in.clear();
		out.clear();
	}
};

std::vector<Row::Item> Row::prev;

template<class A, class B> constexpr size_t maxsz() { return sizeof(A) > sizeof(B) ? sizeof(A) : sizeof(B); }
static constexpr size_t TASK_MEM = maxsz<FlightTaskAuto, FlightTaskManualAcceleration>() > maxsz<FlightTaskManualPosition, FlightTaskDescend>() ?
				   maxsz<FlightTaskAuto, FlightTaskManualAcceleration>() : maxsz<FlightTaskManualPosition, FlightTaskDescend>();

// FlightModeManager::start_flight_task and generateTrajectorySetpoint for the multicopter auto, descend and manual
// tasks; indices: -1 none, 0 Auto, 1 Descend, 2 ManualAltitude, 3 ManualAltitudeSmoothVel, 4 ManualPosition,
// 5 ManualAcceleration. A task that cannot run after Descend leaves none (FlightTaskFailsafe is not ported).
struct Manager {
	alignas(16) unsigned char mem[TASK_MEM];
	FlightTask *task{nullptr};
	int index{-1};
	uint8_t takeoff_state{takeoff_status_s::TAKEOFF_STATE_UNINITIALIZED};
	trajectory_setpoint_s setpoint{FlightTask::empty_trajectory_setpoint};
	vehicle_constraints_s constraints{FlightTask::empty_constraints};
	int gear{0};

	void destroy()
	{
		if (task) { task->~FlightTask(); }

		task = nullptr;
		index = -1;
	}

	int switchTask(int idx)
	{
		if (idx == index) { return 0; }

		trajectory_setpoint_s last = FlightTask::empty_trajectory_setpoint;

		if (task) { last = task->getTrajectorySetpoint(); }

		destroy();

		switch (idx) {
		case 0: task = new (mem) FlightTaskAuto(); break;

		case 1: task = new (mem) FlightTaskDescend(); break;

		case 2: task = new (mem) FlightTaskManualAltitude(); break;

		case 3: task = new (mem) FlightTaskManualAltitudeSmoothVel(); break;

		case 4: task = new (mem) FlightTaskManualPosition(); break;

		case 5: task = new (mem) FlightTaskManualAcceleration(); break;

		default: break;
		}

		index = task ? idx : -1;

		if (!task) { return 0; }

		if (!task->updateInitialize() || !task->activate(last)) {
			destroy();
			return 1;
		}

		return 0;
	}

	static bool autoEnabled(uint8_t nav)
	{
		return nav == vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION || nav == vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER
		       || nav == vehicle_status_s::NAVIGATION_STATE_AUTO_RTL || nav == vehicle_status_s::NAVIGATION_STATE_AUTO_TAKEOFF
		       || nav == vehicle_status_s::NAVIGATION_STATE_AUTO_LAND || nav == vehicle_status_s::NAVIGATION_STATE_AUTO_PRECLAND
		       || nav == vehicle_status_s::NAVIGATION_STATE_GUIDED_COURSE || nav == vehicle_status_s::NAVIGATION_STATE_AUTO_VTOL_TAKEOFF
		       || nav == vehicle_status_s::NAVIGATION_STATE_DESCEND;
	}

	void run(uint8_t nav, int pos_mode)
	{
		const bool descend = nav == vehicle_status_s::NAVIGATION_STATE_DESCEND;
		bool found = false, failure = false;

		if (autoEnabled(nav) && !descend) {
			found = true;
			failure = switchTask(0) != 0;
		}

		if (nav == vehicle_status_s::NAVIGATION_STATE_POSCTL || failure) {
			found = true;
			failure = switchTask(pos_mode == 0 ? 4 : 5) != 0;
		}

		if (nav == vehicle_status_s::NAVIGATION_STATE_ALTCTL || failure) {
			found = true;
			failure = switchTask(pos_mode == 0 ? 2 : 3) != 0;
		}

		if (descend || failure) {
			found = true;
			failure = switchTask(1) != 0;
		}

		if (failure || !found) { switchTask(-1); }

		setpoint = FlightTask::empty_trajectory_setpoint;
		constraints = FlightTask::empty_constraints;
		gear = 0;

		if (!task) { return; }

		if (task->updateInitialize() && task->update()) {
			setpoint = task->getTrajectorySetpoint();
			constraints = task->getConstraints();
		}

		if (takeoff_state < takeoff_status_s::TAKEOFF_STATE_RAMPUP) { task->reActivate(); }

		gear = task->getGear().landing_gear;
	}
};

struct Vehicle {
	Vector3f p{0.f, 0.f, 0.f}, v{0.f, 0.f, 0.f}, a{0.f, 0.f, 0.f};
	float yaw{0.3f};
	bool landed{true};
};

struct ManualSim {
	FILE *fp;
	Manager m;
	TakeoffHandling tk;
	Vehicle veh;
	MapProjection proj;
	vehicle_local_position_s lpos{};
	position_setpoint_triplet_s trip{};
	home_position_s home{};
	manual_control_setpoint_s sticks{}, published{};
	vehicle_local_position_setpoint_s lpsp{};
	uint64_t now{1000000}, last_pos_ctl{0};
	uint8_t nav{vehicle_status_s::NAVIGATION_STATE_POSCTL};
	bool armed{false}, skip_takeoff{false}, header{true};
	bool publish_sticks{true}, publish_lpsp{true};
	long long stick_gen{0}, fs_gen{0}, tko_gen{0};
	bool fs_lost{false};
	long long lpsp_ts{-1};
	uint8_t published_takeoff{0};
	float published_tilt{0.f};
	float tilt{0.f};
	int pos_mode{4};
	double ref_lat{47.397742}, ref_lon{8.545594};
	float ref_alt{488.f};
	bool range{false};
	int stale{0};
	float unaided_offset{0.f};
	bool unaided_valid{true};

	ManualSim(FILE *f) : fp(f)
	{
		autoref_clear_topics();
		proj.initReference(ref_lat, ref_lon, 0);
		tk.setSpoolupTime(param("COM_SPOOLUP_TIME", 1.f));
		tk.setTakeoffRampTime(param("MPC_TKO_RAMP_T", 3.f));
		tk.generateInitialRampValue(param("MPC_Z_VEL_P_ACC", 4.f));
		pos_mode = (int)param("MPC_POS_MODE", 4.f);
		lpos.xy_valid = lpos.z_valid = lpos.v_xy_valid = lpos.v_z_valid = true;
		lpos.heading_good_for_control = true;
		lpos.xy_global = lpos.z_global = true;
		lpos.ref_timestamp = 500000;
		lpos.ref_lat = ref_lat;
		lpos.ref_lon = ref_lon;
		lpos.ref_alt = ref_alt;
		lpos.dist_bottom = NAN;
		lpos.hagl_min = INFINITY;
		lpos.hagl_max_z = INFINITY;
		lpos.hagl_max_xy = INFINITY;
		lpos.vxy_max = INFINITY;
		home.valid_alt = home.valid_lpos = true;
		home.lat = ref_lat;
		home.lon = ref_lon;
		home.alt = ref_alt;
		sticks.valid = true;
		sticks.throttle = -1.f;
		trip.current = position_setpoint_s{};
		trip.current.timestamp = 1;
		trip.current.valid = true;
		trip.current.type = position_setpoint_s::SETPOINT_TYPE_LOITER;
		proj.reproject(3.f, -2.f, trip.current.lat, trip.current.lon);
		trip.current.alt = ref_alt + 6.f;
		trip.current.yaw = NAN;
		trip.current.acceptance_radius = 1.f;
		trip.current.cruising_speed = NAN;
		trip.current.cruising_throttle = NAN;
		trip.current.vx = trip.current.vy = trip.current.vz = NAN;
	}

	float param(const char *n, float d) { return autoref_params.count(n) ? autoref_params[n] : d; }

	void set_sticks(float roll, float pitch, float yaw, float thr)
	{
		sticks.roll = roll; sticks.pitch = pitch; sticks.yaw = yaw; sticks.throttle = thr;
	}

	void publish_failsafe(bool lost)
	{
		failsafe_flags_s ff{};
		ff.manual_control_signal_lost = lost;
		autoref_publish(ORB_ID(failsafe_flags), &ff);
		fs_gen++;
		fs_lost = lost;
	}

	void cycle(uint64_t step_us)
	{
		now += step_us;
		autoref_now = now;
		lpos.timestamp = stale > 0 ? now - 600000 : now;
		lpos.timestamp_sample = lpos.timestamp;

		if (stale > 0) { stale--; }

		lpos.x = veh.p(0); lpos.y = veh.p(1); lpos.z = veh.p(2);
		lpos.vx = veh.v(0); lpos.vy = veh.v(1); lpos.vz = veh.v(2);
		lpos.ax = veh.a(0); lpos.ay = veh.a(1); lpos.az = veh.a(2);
		lpos.heading = veh.yaw;
		lpos.unaided_heading = unaided_valid ? matrix::wrap_pi(veh.yaw + unaided_offset) : NAN;
		lpos.dist_bottom_valid = range && -veh.p(2) < 20.f;
		lpos.dist_bottom = range ? -veh.p(2) + 0.1f : NAN;
		vehicle_status_s status{};
		status.nav_state = nav;
		status.vehicle_type = vehicle_status_s::VEHICLE_TYPE_ROTARY_WING;
		vehicle_land_detected_s land{};
		land.landed = veh.landed;
		trip.timestamp = now;
		autoref_publish(ORB_ID(vehicle_local_position), &lpos);
		autoref_publish(ORB_ID(vehicle_status), &status);
		autoref_publish(ORB_ID(vehicle_land_detected), &land);
		autoref_publish(ORB_ID(home_position), &home);
		autoref_publish(ORB_ID(position_setpoint_triplet), &trip);

		if (publish_sticks) {
			sticks.timestamp = sticks.timestamp_sample = now;
			autoref_publish(ORB_ID(manual_control_setpoint), &sticks);
			published = sticks;
			stick_gen++;
		}

		Row row;
		row.i("now", (long long)now); row.i("nav_state", nav); row.i("takeoff_state", m.takeoff_state);
		row.i("timestamp", (long long)lpos.timestamp); row.i("xy_valid", lpos.xy_valid); row.i("z_valid", lpos.z_valid);
		row.i("v_xy_valid", lpos.v_xy_valid); row.i("v_z_valid", lpos.v_z_valid);
		row.f("x", lpos.x); row.f("y", lpos.y); row.f("z", lpos.z); row.f("vx", lpos.vx); row.f("vy", lpos.vy);
		row.f("vz", lpos.vz); row.f("ax", lpos.ax); row.f("ay", lpos.ay); row.f("az", lpos.az);
		row.f("heading", lpos.heading); row.i("heading_good_for_control", lpos.heading_good_for_control);
		row.f("delta_xy0", lpos.delta_xy[0]); row.f("delta_xy1", lpos.delta_xy[1]); row.i("xy_reset_counter", lpos.xy_reset_counter);
		row.f("delta_z", lpos.delta_z); row.i("z_reset_counter", lpos.z_reset_counter);
		row.f("delta_vxy0", lpos.delta_vxy[0]); row.f("delta_vxy1", lpos.delta_vxy[1]);
		row.i("vxy_reset_counter", lpos.vxy_reset_counter); row.f("delta_vz", lpos.delta_vz);
		row.i("vz_reset_counter", lpos.vz_reset_counter); row.f("delta_heading", lpos.delta_heading);
		row.i("heading_reset_counter", lpos.heading_reset_counter); row.f("delta_dist_bottom", lpos.delta_dist_bottom);
		row.i("dist_bottom_reset_counter", lpos.dist_bottom_reset_counter);
		row.i("xy_global", lpos.xy_global); row.i("z_global", lpos.z_global); row.i("ref_timestamp", (long long)lpos.ref_timestamp);
		row.d("ref_lat", lpos.ref_lat); row.d("ref_lon", lpos.ref_lon); row.f("ref_alt", lpos.ref_alt);
		row.i("dist_bottom_valid", lpos.dist_bottom_valid); row.f("dist_bottom", lpos.dist_bottom);
		row.f("home_x", home.x); row.f("home_y", home.y); row.f("home_z", home.z);
		row.i("home_valid_alt", home.valid_alt); row.i("home_valid_lpos", home.valid_lpos);
		const position_setpoint_s *sps[3] = {&trip.previous, &trip.current, &trip.next};
		const char *pre[3] = {"previous.", "current.", "next."};

		for (int k = 0; k < 3; k++) {
			const position_setpoint_s &sp = *sps[k];
			std::string p = pre[k];
			row.i((p + "valid").c_str(), sp.valid); row.i((p + "type").c_str(), sp.type);
			row.d((p + "lat").c_str(), sp.lat); row.d((p + "lon").c_str(), sp.lon); row.f((p + "alt").c_str(), sp.alt);
			row.f((p + "yaw").c_str(), sp.yaw); row.f((p + "acceptance_radius").c_str(), sp.acceptance_radius);
			row.f((p + "cruising_speed").c_str(), sp.cruising_speed); row.i((p + "timestamp").c_str(), (long long)sp.timestamp);
		}

		row.f("unaided_heading", lpos.unaided_heading); row.f("hagl_min", lpos.hagl_min);
		row.f("hagl_max_z", lpos.hagl_max_z); row.f("hagl_max_xy", lpos.hagl_max_xy); row.f("vxy_max", lpos.vxy_max);
		row.i("stick_gen", stick_gen); row.f("roll", published.roll); row.f("pitch", published.pitch); row.f("yaw_stick", published.yaw);
		row.f("throttle", published.throttle); row.i("stick_valid", published.valid);
		row.i("fs_gen", fs_gen); row.i("fs_lost", fs_lost);
		row.i("tko_gen", tko_gen); row.f("tilt_limit", published_tilt);
		row.i("lpsp_ts", lpsp_ts); row.f("lpsp_vx", lpsp.vx); row.f("lpsp_vy", lpsp.vy); row.f("lpsp_vz", lpsp.vz);

		m.run(nav, pos_mode);
		const trajectory_setpoint_s &sp = m.setpoint;

		for (int i = 0; i < 3; i++) { row.of("position", sp.position[i]); }

		for (int i = 0; i < 3; i++) { row.of("velocity", sp.velocity[i]); }

		for (int i = 0; i < 3; i++) { row.of("acceleration", sp.acceleration[i]); }

		for (int i = 0; i < 3; i++) { row.of("jerk", sp.jerk[i]); }

		row.of("yaw", sp.yaw); row.of("yawspeed", sp.yawspeed);
		row.of("speed_up", m.constraints.speed_up); row.of("speed_down", m.constraints.speed_down);
		row.oi("want_takeoff", m.constraints.want_takeoff); row.oi("landing_gear", m.gear); row.oi("task", m.index);
		row.write(fp, header);
		header = false;

		const float max_up = param("MPC_Z_VEL_MAX_UP", 3.f);
		float speed_up = m.constraints.speed_up;

		if (!std::isfinite(speed_up) || speed_up > max_up) { speed_up = max_up; }

		const float dt = math::constrain(((now - last_pos_ctl) * 1e-6f), 0.002f, 0.04f);
		last_pos_ctl = now;
		tk.updateTakeoffState(armed, veh.landed, m.constraints.want_takeoff, speed_up, skip_takeoff, now);
		const float up_limit = tk.updateRamp(dt, math::min(speed_up, max_up));
		const uint8_t state = (uint8_t)tk.getTakeoffState();
		const float target = math::radians(state < (uint8_t)TakeoffState::flight ? 12.f : 45.f);
		tilt = math::constrain(target, tilt - 0.2f * dt, tilt + 0.2f * dt);

		if (state != published_takeoff || tilt != published_tilt) {
			takeoff_status_s ts{};
			ts.takeoff_state = state;
			ts.tilt_limit = tilt;
			autoref_publish(ORB_ID(takeoff_status), &ts);
			tko_gen++;
			published_takeoff = state;
			published_tilt = tilt;
			m.takeoff_state = state;
		}

		fly(sp, up_limit, step_us * 1e-6f);
	}

	void fly(const trajectory_setpoint_s &sp, float up_limit, float dt)
	{
		const int state = (int)tk.getTakeoffState();

		if (!armed || state < (int)TakeoffState::rampup) {
			if (veh.landed) { veh.v.zero(); veh.a.zero(); }
		}

		Vector3f vdes;

		for (int i = 0; i < 3; i++) {
			if (std::isfinite(sp.position[i])) {
				vdes(i) = 1.2f * (sp.position[i] - veh.p(i)) + (std::isfinite(sp.velocity[i]) ? sp.velocity[i] : 0.f);

			} else if (std::isfinite(sp.velocity[i])) {
				vdes(i) = sp.velocity[i];

			} else if (std::isfinite(sp.acceleration[i])) {
				vdes(i) = veh.v(i) + math::constrain(sp.acceleration[i], -5.f, 5.f) * 0.5f;

			} else {
				vdes(i) = veh.v(i);
			}
		}

		vdes(2) = math::max(vdes(2), -up_limit);

		if (publish_lpsp) {
			lpsp.timestamp = now;
			lpsp.vx = vdes(0); lpsp.vy = vdes(1); lpsp.vz = vdes(2);
			lpsp.x = lpsp.y = lpsp.z = NAN;
			autoref_publish(ORB_ID(vehicle_local_position_setpoint), &lpsp);
			lpsp_ts = (long long)now;
		}

		if (!(armed && (state >= (int)TakeoffState::rampup || !veh.landed))) { return; }

		for (int i = 0; i < 3; i++) {
			veh.a(i) = math::constrain((vdes(i) - veh.v(i)) * 3.f, -6.f, 6.f) + uni(-0.05f, 0.05f);
		}

		veh.v += veh.a * dt;
		veh.p += veh.v * dt;

		if (veh.p(2) > 0.f) {
			veh.p(2) = 0.f;

			if (veh.v(2) > 0.f) { veh.v(2) = 0.f; }
		}

		const float rate = std::isfinite(sp.yawspeed) ? sp.yawspeed : 0.f;

		if (std::isfinite(sp.yaw)) {
			veh.yaw = matrix::wrap_pi(veh.yaw + math::constrain(matrix::wrap_pi(sp.yaw - veh.yaw), -1.5f * dt, 1.5f * dt));

		} else {
			veh.yaw = matrix::wrap_pi(veh.yaw + rate * dt);
		}

		if (veh.landed && veh.p(2) < -0.3f) { veh.landed = false; }

		if (!veh.landed && veh.p(2) > -0.02f && fabsf(veh.v(2)) < 0.1f && sticks.throttle < -0.5f) { veh.landed = true; }
	}

	void reset_xy(float dx, float dy)
	{
		veh.p(0) += dx; veh.p(1) += dy;
		lpos.delta_xy[0] = dx; lpos.delta_xy[1] = dy; lpos.xy_reset_counter++;
	}

	void reset_z(float dz) { veh.p(2) += dz; lpos.delta_z = dz; lpos.z_reset_counter++; }
	void reset_vxy(float dx, float dy) { veh.v(0) += dx; veh.v(1) += dy; lpos.delta_vxy[0] = dx; lpos.delta_vxy[1] = dy; lpos.vxy_reset_counter++; }
	void reset_vz(float dz) { veh.v(2) += dz; lpos.delta_vz = dz; lpos.vz_reset_counter++; }
	void reset_heading(float d) { veh.yaw = matrix::wrap_pi(veh.yaw + d); lpos.delta_heading = d; lpos.heading_reset_counter++; }
	void reset_hagl(float d) { lpos.delta_dist_bottom = d; lpos.dist_bottom_reset_counter++; }
};

static int g_div = 1;

static uint64_t jitter() { return (uint64_t)(20000 + pick(2001) - 1000) * g_div; }

static void header_line(FILE *fp, const char *name)
{
	fprintf(fp, "S manual %s", name);

	for (auto &kv : autoref_params) { fprintf(fp, " %s=%.9g", kv.first.c_str(), (double)kv.second); }

	fputc('\n', fp);
}

// A stick flight in one mode: arm, climb by throttle, forward, sideways, yaw and climb steps, centred sticks,
// a descent to the ground and disarm.
static void scenario_flight(FILE *fp, uint8_t nav, int pos_mode, unsigned seed)
{
	rng.seed(seed);
	autoref_params.clear();
	autoref_params["MPC_POS_MODE"] = pos_mode;
	char name[64];
	snprintf(name, sizeof(name), "flight_nav%d_mode%d", nav, pos_mode);
	header_line(fp, name);
	ManualSim sim(fp);
	sim.nav = nav;
	struct Step { int at; float r, p, y, t; };
	const Step steps[] = {
		{25, 0.f, 0.f, 0.f, 0.f}, {100, 0.f, 0.f, 0.f, 0.6f}, {300, 0.f, 0.f, 0.f, 0.f}, {450, 0.f, 0.7f, 0.f, 0.f},
		{650, 0.f, 0.f, 0.f, 0.f}, {800, -0.5f, 0.f, 0.f, 0.f}, {950, 0.f, 0.f, 0.f, 0.f}, {1050, 0.f, 0.f, 0.8f, 0.f},
		{1150, 0.f, 0.f, 0.f, 0.f}, {1250, 0.f, 0.f, 0.f, 0.5f}, {1350, 0.05f, -0.07f, 0.03f, 0.08f},
		{1450, 0.3f, -1.f, -0.4f, -0.3f}, {1600, 0.f, 0.f, 0.f, 0.f}, {1700, 0.f, 0.f, 0.f, -0.8f}, {2400, 0.f, 0.f, 0.f, -1.f},
	};
	size_t si = 0;

	for (int k = 0; k < 2600 / g_div; k++) {
		if (k == 25 / g_div) { sim.armed = true; }

		while (si < sizeof(steps) / sizeof(steps[0]) && steps[si].at / g_div <= k) {
			sim.set_sticks(steps[si].r, steps[si].p, steps[si].y, steps[si].t);
			si++;
		}

		if (k == 500 / g_div) { sim.reset_xy(0.4f, -0.2f); }

		if (k == 700 / g_div) { sim.reset_z(0.15f); }

		if (k == 760 / g_div) { sim.reset_vxy(0.1f, -0.05f); }

		if (k == 900 / g_div) { sim.reset_vz(0.05f); }

		if (k == 1100 / g_div) { sim.reset_heading(0.2f); }

		if (k == 1500 / g_div) { sim.reset_heading(-0.05f); }

		if (k == 2500 / g_div) { sim.armed = false; }

		sim.cycle(jitter());
	}
}

// Random mode changes (Position, Altitude, Hold, Descend, Stabilized), stick values, input loss, estimator resets,
// validity changes, distance sensor limits and parameter variants.
static void scenario_changes(FILE *fp, unsigned seed, int cycles = 3000)
{
	rng.seed(seed);
	autoref_params.clear();
	autoref_params["MPC_POS_MODE"] = seed % 3 == 0 ? 0.f : 4.f;
	autoref_params["MPC_ALT_MODE"] = (float)(seed % 3);

	if (seed % 2) {
		autoref_params["MPC_VEL_MAN_SIDE"] = 4.f;
		autoref_params["MPC_VEL_MAN_BACK"] = 3.f;
		autoref_params["MC_MAN_TILT_TAU"] = 0.2f;
		autoref_params["MAN_DEADZONE"] = 0.05f;
		autoref_params["MPC_HOLD_MAX_Z"] = 0.f;
		autoref_params["MPC_HOLD_MAX_XY"] = 0.f;
		autoref_params["MPC_LAND_ALT1"] = 3.f;
	}

	char name[64];
	snprintf(name, sizeof(name), "changes%u", seed);
	header_line(fp, name);
	ManualSim sim(fp);
	sim.range = seed % 3 != 0;
	sim.armed = true;
	sim.set_sticks(0.f, 0.f, 0.f, 0.7f);
	const uint8_t navs[5] = {vehicle_status_s::NAVIGATION_STATE_POSCTL, vehicle_status_s::NAVIGATION_STATE_ALTCTL,
				 vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER, vehicle_status_s::NAVIGATION_STATE_DESCEND,
				 vehicle_status_s::NAVIGATION_STATE_STAB
				};

	for (int k = 0; k < cycles / g_div; k++) {
		uint64_t step = jitter();

		if (k > 150 / g_div && k % (40 / g_div) == 0) {
			const int what = pick(26);
			const float v = coin(0.3f) ? 0.f : uni(-1.1f, 1.1f);

			switch (what) {
			case 0: case 1: case 2: sim.sticks.roll = v; break;

			case 3: case 4: case 5: sim.sticks.pitch = v; break;

			case 6: case 7: sim.sticks.yaw = v; break;

			case 8: case 9: sim.sticks.throttle = coin(0.5f) ? 0.f : uni(-1.f, 1.f); break;

			case 10: sim.nav = navs[pick(coin(0.8f) ? 2 : 5)]; break;

			case 11: sim.sticks.valid = coin(0.6f); break;

			case 12: sim.publish_sticks = coin(0.5f); break;

			case 13: sim.publish_failsafe(coin(0.5f)); break;

			case 14: sim.sticks.roll = NAN; break;

			case 15: sim.reset_xy(uni(-1.f, 1.f), uni(-1.f, 1.f)); sim.reset_vxy(uni(-.2f, .2f), uni(-.2f, .2f)); break;

			case 16: sim.reset_z(uni(-.5f, .5f)); sim.reset_vz(uni(-.1f, .1f)); sim.reset_hagl(0.2f); break;

			case 17: sim.reset_heading(uni(-1.f, 1.f)); break;

			case 18: sim.lpos.xy_valid = coin(0.7f); sim.lpos.v_xy_valid = coin(0.8f); break;

			case 19: sim.lpos.z_valid = coin(0.8f); sim.lpos.v_z_valid = coin(0.9f); break;

			case 20: sim.stale = 2; break;

			case 21: sim.publish_lpsp = coin(0.6f); break;

			case 22:
				sim.lpos.hagl_max_xy = coin(0.5f) ? INFINITY : uni(3.f, 12.f);
				sim.lpos.hagl_max_z = coin(0.5f) ? INFINITY : uni(3.f, 12.f);
				sim.lpos.hagl_min = coin(0.5f) ? INFINITY : uni(0.3f, 2.f);
				break;

			case 23: sim.lpos.vxy_max = coin(0.5f) ? INFINITY : uni(0.5f, 6.f); break;

			case 24: sim.unaided_valid = coin(0.7f); sim.unaided_offset = coin(0.5f) ? 0.f : uni(-0.3f, 0.3f); break;

			case 25: step = 300000; break;
			}

			if (!sim.sticks.valid && coin(0.3f)) { sim.sticks.valid = true; }

			if (!std::isfinite(sim.sticks.roll) && coin(0.5f)) { sim.sticks.roll = 0.f; }
		}

		if (k == (cycles - 200) / g_div) {
			sim.nav = vehicle_status_s::NAVIGATION_STATE_POSCTL;
			sim.sticks = manual_control_setpoint_s{};
			sim.sticks.valid = true;
			sim.sticks.throttle = -1.f;
			sim.publish_sticks = true;
			sim.lpos.xy_valid = sim.lpos.z_valid = sim.lpos.v_xy_valid = sim.lpos.v_z_valid = true;
		}

		if (k == (cycles - 30) / g_div) { sim.armed = false; }

		sim.cycle(step);
	}
}

static FILE *open_out(const std::string &dir, const char *name)
{
	FILE *f = fopen((dir + "/" + name + ".txt").c_str(), "w");

	if (!f) { perror(name); exit(1); }

	return f;
}

int main(int argc, char *argv[])
{
	if (argc == 3 && strcmp(argv[1], "fixture") == 0) {
		g_div = 10;
		FILE *f = open_out(argv[2], "manual");
		scenario_flight(f, vehicle_status_s::NAVIGATION_STATE_POSCTL, 4, 1);
		scenario_flight(f, vehicle_status_s::NAVIGATION_STATE_ALTCTL, 4, 2);
		scenario_flight(f, vehicle_status_s::NAVIGATION_STATE_POSCTL, 0, 3);
		scenario_changes(f, 101, 3000);
		scenario_changes(f, 102, 3000);
		scenario_changes(f, 103, 3000);
		fclose(f);
		return 0;
	}

	if (argc < 4 || strcmp(argv[1], "gen") != 0) {
		fprintf(stderr, "usage: manualref gen <dir> <scale> | manualref fixture <dir>\n");
		return 2;
	}

	const int scale = atoi(argv[3]);
	FILE *f = open_out(argv[2], "manual");
	scenario_flight(f, vehicle_status_s::NAVIGATION_STATE_POSCTL, 4, 1);
	scenario_flight(f, vehicle_status_s::NAVIGATION_STATE_ALTCTL, 4, 2);
	scenario_flight(f, vehicle_status_s::NAVIGATION_STATE_POSCTL, 0, 3);
	scenario_flight(f, vehicle_status_s::NAVIGATION_STATE_ALTCTL, 0, 4);

	for (int i = 0; i < scale; i++) { scenario_changes(f, 100 + i); }

	fclose(f);
	return 0;
}
