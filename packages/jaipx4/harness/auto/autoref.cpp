// autoref: drives PX4's own motion planning, takeoff, geo and multicopter auto flight task classes and
// records their inputs and outputs (`=` repeats the previous row's value): `autoref gen <dir> <scale>` writes vs, hs,
// ps, takeoff, geo and auto; `autoref fixture <dir>` writes the small set the tests use (auto at 10 Hz).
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
#include <Takeoff.hpp>
#include <lib/geo/geo.h>
#include <motion_planning/HeadingSmoothing.hpp>
#include <motion_planning/PositionSmoothing.hpp>
#include <motion_planning/VelocitySmoothing.hpp>
#include <uORB/topics/home_position.h>
#include <uORB/topics/position_setpoint_triplet.h>
#include <uORB/topics/takeoff_status.h>
#include <uORB/topics/vehicle_land_detected.h>
#include <uORB/topics/vehicle_local_position.h>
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

// A recorded row: named inputs and outputs; the first row of a scenario also writes the names.
struct Row {
	struct Item { std::string name; char kind; double d; long long i; };
	std::vector<Item> in, out;
	static std::vector<Item> prev;
	void f(const char *n, float v) { in.push_back({n, 'f', v, 0}); }
	void d(const char *n, double v) { in.push_back({n, 'd', v, 0}); }
	void i(const char *n, long long v) { in.push_back({n, 'i', 0, v}); }
	void of(const char *n, float v) { out.push_back({n, 'f', v, 0}); }
	void od(const char *n, double v) { out.push_back({n, 'd', v, 0}); }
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

static float maybe_nan(float v, float p) { return coin(p) ? NAN : v; }

static void gen_vs(FILE *fp, int scenarios, int rows)
{
	for (int s = 0; s < scenarios; s++) {
		fprintf(fp, "S vs %d\n", s);
		VelocitySmoothing t[3];
		float vsp[3] = {0.f, 0.f, 0.f};
		float jxy = uni(0.5f, 10.f), axy = uni(0.5f, 8.f), vxy = uni(1.f, 15.f);
		float jz = uni(0.5f, 10.f), az = uni(0.5f, 8.f), vz = uni(1.f, 15.f);

		for (int r = 0; r < rows; r++) {
			Row row;
			const bool reset = r == 0 || coin(0.02f);
			float ra[3], rv[3], rx[3];

			for (int i = 0; i < 3; i++) { ra[i] = uni(-3.f, 3.f); rv[i] = uni(-6.f, 6.f); rx[i] = uni(-20.f, 20.f); }

			if (coin(0.05f)) { jxy = coin(0.1f) ? 0.f : uni(0.5f, 10.f); axy = uni(0.5f, 8.f); vxy = uni(1.f, 15.f); }

			if (coin(0.05f)) { jz = uni(0.5f, 10.f); az = uni(0.5f, 8.f); vz = uni(1.f, 15.f); }

			for (int i = 0; i < 3; i++) {
				if (coin(0.08f)) { vsp[i] = coin(0.2f) ? 0.f : uni(-18.f, 18.f); }

				if (coin(0.01f)) { vsp[i] = NAN; }

				else if (std::isnan(vsp[i])) { vsp[i] = 1.f; }
			}

			const float dt = coin(0.05f) ? 0.f : (coin(0.3f) ? uni(0.f, 0.1f) : 0.02f);
			const float stretch = coin(0.7f) ? 1.f : uni(0.f, 1.f);
			const bool sync = !coin(0.2f);
			row.i("reset", reset);

			for (int i = 0; i < 3; i++) { row.f("ra", ra[i]); row.f("rv", rv[i]); row.f("rx", rx[i]); }

			row.f("jxy", jxy); row.f("axy", axy); row.f("vxy", vxy); row.f("jz", jz); row.f("az", az); row.f("vz", vz);

			for (int i = 0; i < 3; i++) { row.f("vsp", vsp[i]); }

			row.f("dt", dt); row.f("stretch", stretch); row.i("sync", sync);

			if (reset) { for (int i = 0; i < 3; i++) { t[i].reset(ra[i], rv[i], rx[i]); } }

			for (int i = 0; i < 3; i++) {
				t[i].setMaxJerk(i < 2 ? jxy : jz);
				t[i].setMaxAccel(i < 2 ? axy : az);
				t[i].setMaxVel(i < 2 ? vxy : vz);
				t[i].updateDurations(vsp[i]);
			}

			if (sync) { VelocitySmoothing::timeSynchronization(t, 3); }

			for (int i = 0; i < 3; i++) {
				t[i].updateTraj(dt, stretch);
				row.of("j", t[i].getCurrentJerk()); row.of("a", t[i].getCurrentAcceleration());
				row.of("v", t[i].getCurrentVelocity()); row.of("x", t[i].getCurrentPosition());
				row.of("T1", t[i].getT1()); row.of("T2", t[i].getT2()); row.of("T3", t[i].getT3());
			}

			row.write(fp, r == 0);
		}
	}
}

static void gen_hs(FILE *fp, int scenarios, int rows)
{
	for (int s = 0; s < scenarios; s++) {
		fprintf(fp, "S hs %d\n", s);
		HeadingSmoothing h;
		float sp = 0.f;

		for (int r = 0; r < rows; r++) {
			Row row;
			const bool reset = r == 0 || coin(0.03f);
			const float rh = uni(-10.f, 10.f), rr = maybe_nan(uni(-2.f, 2.f), 0.5f);
			const float rate_max = coin(0.9f) ? 1.0471976f : uni(0.1f, 3.f);
			const float acc_max = coin(0.9f) ? 0.34906584f : uni(0.05f, 2.f);

			if (coin(0.05f)) { sp = uni(-12.f, 12.f); }

			const float dt = coin(0.2f) ? uni(0.f, 0.1f) : 0.02f;
			row.i("reset", reset); row.f("rh", rh); row.f("rr", rr); row.f("rate_max", rate_max); row.f("acc_max", acc_max);
			row.f("sp", sp); row.f("dt", dt);

			if (reset) { h.reset(rh, rr); }

			h.setMaxHeadingRate(rate_max);
			h.setMaxHeadingAccel(acc_max);
			h.update(sp, dt);
			row.of("heading", h.getSmoothedHeading());
			row.of("rate", h.getSmoothedHeadingRate());
			row.write(fp, r == 0);
		}
	}
}

static void gen_ps(FILE *fp, int scenarios, int rows)
{
	for (int s = 0; s < scenarios; s++) {
		fprintf(fp, "S ps %d\n", s);
		PositionSmoothing ps;
		Vector3f wp[3] = {{0.f, 0.f, -5.f}, {20.f, 0.f, -5.f}, {20.f, 20.f, -8.f}};
		Vector3f ff{NAN, NAN, NAN};
		Vector3f pos{0.f, 0.f, -5.f};
		const float settings[6] = {uni(0.f, 3.f), uni(0.f, 2.f), uni(0.3f, 2.f), uni(1.f, 12.f), uni(0.2f, 1.f), uni(0.5f, 5.f)};

		for (int r = 0; r < rows; r++) {
			Row row;
			const bool reset = r == 0 || coin(0.01f);
			Vector3f ra{uni(-1.f, 1.f), uni(-1.f, 1.f), uni(-1.f, 1.f)};
			Vector3f rv{uni(-3.f, 3.f), uni(-3.f, 3.f), uni(-1.f, 1.f)};
			Vector3f rx{pos(0) + uni(-2.f, 2.f), pos(1) + uni(-2.f, 2.f), pos(2) + uni(-1.f, 1.f)};
			const Vector3f traj = ps.getCurrentPosition();

			if ((traj - wp[1]).norm() < uni(0.5f, 3.f) || coin(0.01f)) {
				wp[0] = coin(0.8f) ? wp[1] : Vector3f(uni(-40.f, 40.f), uni(-40.f, 40.f), uni(-20.f, 0.f));
				wp[1] = wp[2];
				wp[2] = coin(0.2f) ? wp[1] : Vector3f(uni(-40.f, 40.f), uni(-40.f, 40.f), uni(-20.f, 0.f));
			}

			Vector3f target = wp[1];

			if (coin(0.03f)) { target(0) = NAN; target(1) = NAN; }

			if (coin(0.03f)) { target(2) = NAN; }

			if (coin(0.05f)) { ff = Vector3f(maybe_nan(uni(-2.f, 2.f), 0.5f), maybe_nan(uni(-2.f, 2.f), 0.5f), maybe_nan(uni(-1.f, 1.f), 0.5f)); }

			const int force = coin(0.04f) ? 1 + pick(3) : 0;
			Vector3f fv{maybe_nan(uni(-5.f, 5.f), 0.3f), maybe_nan(uni(-5.f, 5.f), 0.3f), maybe_nan(uni(-5.f, 5.f), 0.3f)};
			const float jerk = coin(0.9f) ? 4.f : uni(0.5f, 10.f);
			const float acc_xy = coin(0.9f) ? 3.f : uni(0.5f, 9.8f);
			const float acc_z = coin(0.9f) ? 4.f : uni(0.5f, 9.8f);
			const float vel_xy = coin(0.9f) ? 12.f : uni(1.f, 15.f);
			const float vel_z = coin(0.9f) ? 3.f : uni(0.5f, 5.f);
			const float dt = coin(0.05f) ? 0.f : (coin(0.2f) ? uni(0.f, 0.1f) : 0.02f);
			const bool single = coin(0.15f), force_zero = coin(0.05f);
			row.i("reset", reset);

			for (int i = 0; i < 3; i++) { row.f("ra", ra(i)); row.f("rv", rv(i)); row.f("rx", rx(i)); }

			for (int i = 0; i < 6; i++) { row.f("set", settings[i]); }

			row.f("jerk", jerk); row.f("acc_xy", acc_xy); row.f("acc_z", acc_z); row.f("vel_xy", vel_xy); row.f("vel_z", vel_z);
			row.i("force", force);

			for (int i = 0; i < 3; i++) { row.f("fv", fv(i)); }

			for (int i = 0; i < 3; i++) { row.f("pos", pos(i)); }

			for (int k = 0; k < 3; k++) {
				const Vector3f w = k == 1 ? target : wp[k];

				for (int i = 0; i < 3; i++) { row.f("wp", w(i)); }
			}

			for (int i = 0; i < 3; i++) { row.f("ff", ff(i)); }

			row.f("dt", dt); row.i("single", single); row.i("force_zero", force_zero);

			if (reset) { ps.reset(ra, rv, rx); }

			ps.setMaxAllowedHorizontalError(settings[0]);
			ps.setMaxAllowedVerticalError(settings[1]);
			ps.setVerticalAcceptanceRadius(settings[2]);
			ps.setCruiseSpeed(settings[3]);
			ps.setHorizontalTrajectoryGain(settings[4]);
			ps.setTargetAcceptanceRadius(settings[5]);
			ps.setMaxAccelerationXY(acc_xy);
			ps.setMaxVelocityXY(vel_xy);
			ps.setMaxJerk(jerk);
			ps.setMaxAccelerationZ(acc_z);
			ps.setMaxVelocityZ(vel_z);

			if (force == 1) { ps.forceSetPosition(fv); }

			else if (force == 2) { ps.forceSetVelocity(fv); }

			else if (force == 3) { ps.forceSetAcceleration(fv); }

			PositionSmoothing::PositionSmoothingSetpoints out;
			Vector3f wps[3] = {wp[0], target, wp[2]};

			if (single) { ps.generateSetpoints(pos, target, ff, dt, force_zero, out); }

			else { ps.generateSetpoints(pos, wps, ff, dt, force_zero, out); }

			for (int i = 0; i < 3; i++) { row.of("jerk", out.jerk(i)); }

			for (int i = 0; i < 3; i++) { row.of("acc", out.acceleration(i)); }

			for (int i = 0; i < 3; i++) { row.of("vel", out.velocity(i)); }

			for (int i = 0; i < 3; i++) { row.of("pos", out.position(i)); }

			for (int i = 0; i < 3; i++) { row.of("unsmoothed", out.unsmoothed_velocity(i)); }

			row.write(fp, r == 0);
			const Vector3f now_traj = ps.getCurrentPosition();

			for (int i = 0; i < 3; i++) {
				if (std::isfinite(now_traj(i))) { pos(i) = now_traj(i) + uni(-0.8f, 0.8f); }
			}
		}
	}
}

static void gen_takeoff(FILE *fp, int scenarios, int rows)
{
	for (int s = 0; s < scenarios; s++) {
		fprintf(fp, "S takeoff %d\n", s);
		TakeoffHandling tk;
		const float spool = coin(0.5f) ? 1.f : uni(0.f, 3.f), ramp = coin(0.5f) ? 3.f : uni(0.f, 5.f);
		const float gain = coin(0.5f) ? 4.f : uni(0.f, 8.f);
		tk.setSpoolupTime(spool);
		tk.setTakeoffRampTime(ramp);
		tk.generateInitialRampValue(gain);
		uint64_t now = 1000000;
		bool armed = false, landed = true, want = false;

		for (int r = 0; r < rows; r++) {
			Row row;
			now += coin(0.05f) ? (uint64_t)pick(300000) : 20000;

			if (coin(0.03f)) { armed = !armed; }

			if (coin(0.03f)) { landed = !landed; }

			if (coin(0.08f)) { want = !want; }

			const float vz = coin(0.8f) ? 1.5f : uni(0.f, 4.f);
			const bool skip = coin(0.02f);
			const float dt = coin(0.8f) ? 0.02f : uni(0.f, 0.05f);
			row.f("spool", spool); row.f("ramp", ramp); row.f("gain", gain);
			row.i("armed", armed); row.i("landed", landed); row.i("want", want); row.f("vz", vz); row.i("skip", skip);
			row.i("now", (long long)now); row.f("dt", dt);
			tk.updateTakeoffState(armed, landed, want, vz, skip, now);
			const float limit = tk.updateRamp(dt, vz);
			row.oi("state", (int)tk.getTakeoffState());
			row.of("limit", limit);
			row.write(fp, r == 0);
		}
	}
}

static void gen_geo(FILE *fp, int rows)
{
	fprintf(fp, "S geo\n");

	for (int r = 0; r < rows; r++) {
		Row row;
		const double ref_lat = r % 7 == 0 ? 0.0 : uni(-80.f, 80.f) + uni(0.f, 1.f) * 1e-4;
		const double ref_lon = uni(-179.f, 179.f) + uni(0.f, 1.f) * 1e-4;
		double lat = ref_lat + uni(-0.01f, 0.01f) * (r % 5 == 0 ? 100.f : 1.f);
		double lon = ref_lon + uni(-0.01f, 0.01f) * (r % 5 == 0 ? 100.f : 1.f);

		if (r % 11 == 0) { lat = ref_lat; lon = ref_lon; }

		const float x = r % 13 == 0 ? 0.f : uni(-2000.f, 2000.f), y = r % 13 == 0 ? 0.f : uni(-2000.f, 2000.f);
		const float bearing = uni(-10.f, 10.f), dist = r % 9 == 0 ? 0.f : uni(-500.f, 5000.f);
		row.d("ref_lat", ref_lat); row.d("ref_lon", ref_lon); row.d("lat", lat); row.d("lon", lon);
		row.f("x", x); row.f("y", y); row.f("bearing", bearing); row.f("dist", dist);
		MapProjection proj(ref_lat, ref_lon, 0);
		float px, py;
		proj.project(lat, lon, px, py);
		double rlat, rlon;
		proj.reproject(x, y, rlat, rlon);
		double wlat, wlon;
		waypoint_from_heading_and_distance(lat, lon, bearing, dist, &wlat, &wlon);
		row.of("px", px); row.of("py", py); row.od("rlat", rlat); row.od("rlon", rlon); row.od("wlat", wlat); row.od("wlon", wlon);
		row.of("bearing", get_bearing_to_next_waypoint(ref_lat, ref_lon, lat, lon));
		row.of("distance", get_distance_to_next_waypoint(ref_lat, ref_lon, lat, lon));
		row.write(fp, r == 0);
	}
}

// FlightModeManager's task selection and setpoint generation for the multicopter auto and descend
// nav states, with the same simplification on the JaiPX4 side: a failing auto task falls to Descend.
struct Manager {
	alignas(FlightTaskAuto) unsigned char mem[sizeof(FlightTaskAuto) > sizeof(FlightTaskDescend) ? sizeof(FlightTaskAuto) :
						      sizeof(FlightTaskDescend)];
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

		if (idx == 0) { task = new (mem) FlightTaskAuto(); }

		else if (idx == 1) { task = new (mem) FlightTaskDescend(); }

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

	void run(uint8_t nav)
	{
		const bool descend = nav == vehicle_status_s::NAVIGATION_STATE_DESCEND;
		bool found = false, failure = false;

		if (autoEnabled(nav) && !descend) {
			found = true;
			failure = switchTask(0) != 0;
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

static position_setpoint_s make_sp(const MapProjection &proj, bool valid, uint8_t type, float n, float e, float alt,
				   float yaw, float accept, float cruise, uint64_t ts)
{
	position_setpoint_s sp{};
	sp.timestamp = ts;
	sp.valid = valid;
	sp.type = type;
	proj.reproject(n, e, sp.lat, sp.lon);
	sp.alt = alt;
	sp.yaw = yaw;
	sp.acceptance_radius = accept;
	sp.cruising_speed = cruise;
	sp.loiter_radius = 80.f;
	sp.cruising_throttle = NAN;
	sp.vx = sp.vy = sp.vz = NAN;
	return sp;
}

struct AutoSim {
	FILE *fp;
	Manager m;
	TakeoffHandling tk;
	Vehicle veh;
	MapProjection proj;
	vehicle_local_position_s lpos{};
	position_setpoint_triplet_s trip{};
	home_position_s home{};
	uint64_t now{1000000}, last_pos_ctl{0};
	uint8_t nav{vehicle_status_s::NAVIGATION_STATE_AUTO_TAKEOFF};
	bool armed{false}, skip_takeoff{false}, header{true};
	uint8_t published_takeoff{0};
	double ref_lat{47.397742}, ref_lon{8.545594};
	float ref_alt{488.f};
	bool range{false};
	int stale{0};

	AutoSim(FILE *f) : fp(f)
	{
		autoref_clear_topics();
		proj.initReference(ref_lat, ref_lon, 0);
		tk.setSpoolupTime(autoref_params.count("COM_SPOOLUP_TIME") ? autoref_params["COM_SPOOLUP_TIME"] : 1.f);
		tk.setTakeoffRampTime(autoref_params.count("MPC_TKO_RAMP_T") ? autoref_params["MPC_TKO_RAMP_T"] : 3.f);
		tk.generateInitialRampValue(autoref_params.count("MPC_Z_VEL_P_ACC") ? autoref_params["MPC_Z_VEL_P_ACC"] : 4.f);
		lpos.xy_valid = lpos.z_valid = lpos.v_xy_valid = lpos.v_z_valid = true;
		lpos.heading_good_for_control = true;
		lpos.xy_global = lpos.z_global = true;
		lpos.ref_timestamp = 500000;
		lpos.ref_lat = ref_lat;
		lpos.ref_lon = ref_lon;
		lpos.ref_alt = ref_alt;
		lpos.dist_bottom = NAN;
		lpos.hagl_min = NAN;
		home.valid_alt = home.valid_lpos = true;
		home.lat = ref_lat;
		home.lon = ref_lon;
		home.alt = ref_alt;
	}

	float param(const char *n, float d) { return autoref_params.count(n) ? autoref_params[n] : d; }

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
		lpos.unaided_heading = veh.yaw;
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

		m.run(nav);
		const trajectory_setpoint_s &sp = m.setpoint;

		for (int i = 0; i < 3; i++) { row.of("position", sp.position[i]); }

		for (int i = 0; i < 3; i++) { row.of("velocity", sp.velocity[i]); }

		for (int i = 0; i < 3; i++) { row.of("acceleration", sp.acceleration[i]); }

		for (int i = 0; i < 3; i++) { row.of("jerk", sp.jerk[i]); }

		row.of("yaw", sp.yaw); row.of("yawspeed", sp.yawspeed);
		row.of("speed_up", m.constraints.speed_up); row.of("speed_down", m.constraints.speed_down);
		row.oi("want_takeoff", m.constraints.want_takeoff); row.oi("landing_gear", m.gear); row.oi("task", m.index);

		const float max_up = param("MPC_Z_VEL_MAX_UP", 3.f);
		float speed_up = m.constraints.speed_up;

		if (!std::isfinite(speed_up) || speed_up > max_up) { speed_up = max_up; }

		const float dt = math::constrain(((now - last_pos_ctl) * 1e-6f), 0.002f, 0.04f);
		last_pos_ctl = now;
		tk.updateTakeoffState(armed, veh.landed, m.constraints.want_takeoff, speed_up, skip_takeoff, now);
		const float ramp_in = math::min(speed_up, max_up);
		const float up_limit = tk.updateRamp(dt, ramp_in);
		row.i("tk_armed", armed); row.i("tk_landed", veh.landed); row.i("tk_want", m.constraints.want_takeoff);
		row.f("tk_speed_up", speed_up); row.i("tk_skip", skip_takeoff); row.f("tk_dt", dt); row.f("tk_ramp_in", ramp_in);
		row.oi("tk_state", (int)tk.getTakeoffState()); row.of("tk_limit", up_limit);
		row.write(fp, header);
		header = false;
		const uint8_t state = (uint8_t)tk.getTakeoffState();

		if (state != published_takeoff) {
			takeoff_status_s ts{};
			ts.takeoff_state = state;
			autoref_publish(ORB_ID(takeoff_status), &ts);
			published_takeoff = state;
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

		if (!(armed && (state >= (int)TakeoffState::rampup || !veh.landed))) { return; }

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

		for (int i = 0; i < 3; i++) {
			veh.a(i) = math::constrain((vdes(i) - veh.v(i)) * 3.f, -6.f, 6.f) + uni(-0.05f, 0.05f);
		}

		veh.v += veh.a * dt;
		veh.p += veh.v * dt;

		if (veh.p(2) > 0.f) {
			veh.p(2) = 0.f;

			if (veh.v(2) > 0.f) { veh.v(2) = 0.f; }
		}

		if (std::isfinite(sp.yaw)) {
			veh.yaw = matrix::wrap_pi(veh.yaw + math::constrain(matrix::wrap_pi(sp.yaw - veh.yaw), -1.5f * dt, 1.5f * dt));
		}

		if (veh.landed && veh.p(2) < -0.3f) { veh.landed = false; }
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

	float horizontal_to(float n, float e) const { return Vector2f(veh.p(0) - n, veh.p(1) - e).norm(); }
};

static int g_div = 1;

static uint64_t jitter() { return (uint64_t)(20000 + pick(2001) - 1000) * g_div; }

static void scenario_mission(FILE *fp, int yaw_mode, bool range)
{
	autoref_params.clear();
	autoref_params["MPC_YAW_MODE"] = yaw_mode;
	fprintf(fp, "S auto mission MPC_YAW_MODE=%d\n", yaw_mode);
	AutoSim sim(fp);
	sim.range = range;
	const float alt = 5.f, home_alt = 488.f, acc = 1.f;
	const float legs[5][3] = {{10.f, 0.f, NAN}, {10.f, 10.f, 1.f}, {0.f, 10.f, NAN}, {0.f, 0.f, -2.5f}, {0.f, 0.f, NAN}};
	sim.trip.current = make_sp(sim.proj, true, position_setpoint_s::SETPOINT_TYPE_TAKEOFF, 0.f, 0.f, home_alt + alt, NAN, acc, NAN, 1);
	sim.trip.previous.valid = false;
	sim.trip.next.valid = false;
	int leg = -1, landed_cycles = 0;
	uint64_t t0 = sim.now;

	for (int k = 0; k < 6000 / g_div; k++) {
		if (k == 25 / g_div) { sim.armed = true; }

		const float t = (sim.now - t0) * 1e-6f;

		if (k == 900 / g_div) { sim.reset_xy(0.5f, -0.3f); }

		if (k == 1100 / g_div) { sim.reset_z(0.2f); }

		if (k == 1250 / g_div) { sim.reset_vxy(0.1f, -0.1f); }

		if (k == 1400 / g_div) { sim.reset_vz(0.05f); }

		if (k == 1600 / g_div) { sim.reset_heading(0.1f); }

		if (k == 1700 / g_div) { sim.reset_hagl(0.3f); }

		if (leg == -1 && -sim.veh.p(2) > alt - 0.8f) {
			leg = 0;
			sim.nav = vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION;
			sim.trip.previous = sim.trip.current;
			sim.trip.previous.type = position_setpoint_s::SETPOINT_TYPE_POSITION;
			sim.trip.current = make_sp(sim.proj, true, 0, legs[0][0], legs[0][1], home_alt + alt, legs[0][2], acc, NAN, sim.now);
			sim.trip.next = make_sp(sim.proj, true, 0, legs[1][0], legs[1][1], home_alt + alt, legs[1][2], acc, NAN, sim.now);

		} else if (leg >= 0 && leg < 4 && sim.horizontal_to(legs[leg][0], legs[leg][1]) < acc
			   && fabsf(-sim.veh.p(2) - alt) < 0.8f) {
			leg++;
			sim.trip.previous = sim.trip.current;

			if (leg < 4) {
				sim.trip.current = make_sp(sim.proj, true, 0, legs[leg][0], legs[leg][1], home_alt + alt, legs[leg][2], acc, NAN,
							   sim.now);
				sim.trip.next = leg < 3 ? make_sp(sim.proj, true, 0, legs[leg + 1][0], legs[leg + 1][1], home_alt + alt, legs[leg + 1][2],
								  acc, NAN, sim.now) : make_sp(sim.proj, true, position_setpoint_s::SETPOINT_TYPE_LAND, 0.f, 0.f, home_alt + alt,
										  NAN, acc, NAN, sim.now);

			} else {
				sim.nav = vehicle_status_s::NAVIGATION_STATE_AUTO_LAND;
				sim.trip.current = make_sp(sim.proj, true, position_setpoint_s::SETPOINT_TYPE_LAND, 0.f, 0.f, home_alt + alt, NAN, acc,
							   NAN, sim.now);
				sim.trip.next.valid = false;
			}
		}

		if (leg == 4 && sim.veh.p(2) > -0.05f && fabsf(sim.veh.v(2)) < 0.2f) {
			landed_cycles++;

			if (landed_cycles == 50 / g_div) {
				sim.veh.landed = true;
			}

			if (landed_cycles == 100 / g_div) {
				sim.trip.current.type = position_setpoint_s::SETPOINT_TYPE_IDLE;
			}

			if (landed_cycles == 150 / g_div) { sim.armed = false; }

			if (landed_cycles == 200 / g_div) { break; }
		}

		(void)t;
		sim.cycle(jitter());
	}
}

static void scenario_changes(FILE *fp, int yaw_mode, unsigned seed, int cycles = 3000)
{
	rng.seed(seed);
	autoref_params.clear();
	autoref_params["MPC_YAW_MODE"] = yaw_mode;

	if (seed % 2) {
		autoref_params["MPC_XY_CRUISE"] = 8.f;
		autoref_params["MPC_ACC_HOR"] = 4.f;
		autoref_params["MPC_JERK_AUTO"] = 6.f;
	}

	fprintf(fp, "S auto changes%u MPC_YAW_MODE=%d", seed, yaw_mode);

	for (auto &kv : autoref_params) { if (kv.first != "MPC_YAW_MODE") { fprintf(fp, " %s=%.9g", kv.first.c_str(), (double)kv.second); } }

	fputc('\n', fp);
	AutoSim sim(fp);
	const float home_alt = 488.f;
	const float takeoff_alt = 6.f + (seed % 3) * 5.f;
	sim.trip.current = make_sp(sim.proj, true, position_setpoint_s::SETPOINT_TYPE_TAKEOFF, 0.f, 0.f, home_alt + takeoff_alt, NAN, 2.f,
				   NAN, 1);
	sim.armed = true;
	bool flying = false;
	int descend_left = 0;

	for (int k = 0; k < cycles / g_div; k++) {
		uint64_t step = jitter();

		if (!flying && -sim.veh.p(2) > takeoff_alt - 0.8f) { flying = true; }

		if (flying && k % (100 / g_div) == 0) {
			const int what = pick(17);
			position_setpoint_s cur = make_sp(sim.proj, true, coin(0.7f) ? 0 : 2, uni(-30.f, 30.f), uni(-30.f, 30.f),
							  home_alt + uni(3.f, 15.f), coin(0.5f) ? NAN : uni(-3.f, 3.f), uni(0.5f, 5.f),
							  coin(0.3f) ? NAN : (coin(0.2f) ? 0.f : uni(1.f, 15.f)), sim.now - pick(30000));
			sim.nav = coin(0.5f) ? vehicle_status_s::NAVIGATION_STATE_AUTO_MISSION : vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER;

			if (what == 0) { cur.valid = false; }

			if (what == 1) { cur.alt = NAN; }

			if (what == 2) { cur.lat = NAN; }

			if (what == 3) { cur.type = position_setpoint_s::SETPOINT_TYPE_VELOCITY; }

			if (what == 4) { descend_left = 120 / g_div; sim.nav = vehicle_status_s::NAVIGATION_STATE_DESCEND; }

			if (what == 5) { sim.stale = 3; }

			if (what == 6) { sim.lpos.heading_good_for_control = false; }

			if (what == 7) { sim.lpos.heading_good_for_control = true; sim.reset_xy(uni(-2.f, 2.f), uni(-2.f, 2.f)); }

			if (what == 8) { sim.home.valid_lpos = !sim.home.valid_lpos; sim.home.x = uni(-5.f, 5.f); sim.home.y = uni(-5.f, 5.f); }

			if (what == 9) { step = 300000; }

			if (what == 10) { sim.now -= 30000; }

			if (what == 11) { sim.lpos.xy_valid = false; }

			if (what == 12) { sim.lpos.xy_valid = true; sim.reset_heading(uni(-1.f, 1.f)); sim.reset_z(uni(-0.5f, 0.5f)); }

			if (what == 13) { sim.lpos.ref_timestamp += 1000; sim.lpos.ref_alt += 1.f; sim.lpos.ref_lat += 1e-5; }

			if (what == 14) { sim.lpos.xy_global = coin(0.5f); sim.lpos.z_global = coin(0.5f); sim.lpos.ref_timestamp = coin(0.5f) ? 0 : 500000; }

			if (what == 15) { sim.home.valid_alt = !sim.home.valid_alt; sim.home.z = uni(-3.f, 3.f); }

			if (what == 16) { sim.lpos.xy_global = sim.lpos.z_global = true; sim.lpos.ref_timestamp = 600000; }

			sim.trip.previous = coin(0.7f) ? sim.trip.current : make_sp(sim.proj, coin(0.5f), 0, uni(-30.f, 30.f), uni(-30.f, 30.f),
					    home_alt + 5.f, NAN, 1.f, NAN, sim.now);
			sim.trip.current = cur;
			sim.trip.next = coin(0.5f) ? make_sp(sim.proj, true, 0, uni(-30.f, 30.f), uni(-30.f, 30.f), home_alt + uni(3.f, 15.f), NAN,
							     1.f, NAN, sim.now) : position_setpoint_s{};
		}

		if (descend_left > 0) {
			descend_left--;

			if (descend_left == 0) { sim.nav = vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER; }
		}

		sim.cycle(step);
	}
}

static void scenario_braking(FILE *fp, unsigned seed)
{
	rng.seed(seed);
	autoref_params.clear();
	fprintf(fp, "S auto braking%u\n", seed);
	AutoSim sim(fp);
	sim.armed = true;
	sim.skip_takeoff = true;
	sim.veh.landed = false;
	sim.veh.p = Vector3f(0.f, 0.f, -20.f);
	sim.veh.v = Vector3f(uni(-20.f, 20.f), uni(-20.f, 20.f), uni(-6.f, 6.f));
	sim.nav = vehicle_status_s::NAVIGATION_STATE_AUTO_LOITER;
	sim.trip.current = make_sp(sim.proj, true, 2, 0.f, 0.f, 488.f + 20.f, NAN, 2.f, NAN, 1);

	for (int k = 0; k < 800 / g_div; k++) {
		if (k == 400 / g_div) {
			sim.veh.v = Vector3f(uni(-20.f, 20.f), uni(-20.f, 20.f), uni(-6.f, 6.f));
		}

		sim.cycle(jitter());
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
		const std::string dir = argv[2];
		FILE *f = open_out(dir, "vs");
		gen_vs(f, 2, 60);
		fclose(f);
		f = open_out(dir, "hs");
		gen_hs(f, 1, 100);
		fclose(f);
		f = open_out(dir, "ps");
		gen_ps(f, 1, 150);
		fclose(f);
		f = open_out(dir, "takeoff");
		gen_takeoff(f, 2, 100);
		fclose(f);
		f = open_out(dir, "geo");
		gen_geo(f, 50);
		fclose(f);
		g_div = 5;
		f = open_out(dir, "auto");
		scenario_mission(f, 0, true);
		scenario_changes(f, 3, 103, 2000);
		scenario_changes(f, 5, 114, 1500);
		scenario_braking(f, 200);
		fclose(f);
		return 0;
	}

	if (argc < 4 || strcmp(argv[1], "gen") != 0) {
		fprintf(stderr, "usage: autoref gen <dir> <scale> | autoref fixture <dir>\n");
		return 2;
	}

	const std::string dir = argv[2];
	const int scale = atoi(argv[3]);
	FILE *f = open_out(dir, "vs");
	gen_vs(f, 4 * scale, 200);
	fclose(f);
	f = open_out(dir, "hs");
	gen_hs(f, 2 * scale, 200);
	fclose(f);
	f = open_out(dir, "ps");
	gen_ps(f, 2 * scale, 400);
	fclose(f);
	f = open_out(dir, "takeoff");
	gen_takeoff(f, 2 * scale, 200);
	fclose(f);
	f = open_out(dir, "geo");
	gen_geo(f, 100 * scale);
	fclose(f);
	f = open_out(dir, "auto");
	scenario_mission(f, 0, true);

	for (int i = 0; i < scale; i++) {
		scenario_changes(f, i % 6, 100 + i);
		scenario_braking(f, 200 + i);
	}

	fclose(f);
	return 0;
}
