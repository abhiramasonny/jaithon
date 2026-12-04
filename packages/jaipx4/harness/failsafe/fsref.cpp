// Runs PX4's commander failsafe state machine (failsafe.cpp, framework.cpp, mode_requirements.cpp) on a
// tape and writes the tape back with PX4's output after every step. `fsref run < in > out` fills in a
// scripted tape, `fsref gen <seed> <scenarios> <steps>` writes randomized scenarios.
//
// Tape lines (space separated):
//   S <vehicle_type> [NAME=value ...]  new Failsafe with PX4 defaults plus the given params, masks from
//                                      getModeRequirements(vehicle_type), all flags clear
//   Q NAME=value ...                   change params on the running instance (updateParams)
//   M <15 masks in hex>                replace the mode requirement masks (msg order)
//   D <enabled> <timeout_s> [ret]      deferFailsafes(), ret is its result
//   U <time_us> <state_bits> <mode|=> <flag_bits hex> <battery_warning> <mode_updated> <sticks>
//     [<action> <returned_mode> <nav_state> <takeover> <deferred> <defer_enabled>]
//     state_bits: 1 armed, 2 vtol_in_transition_mode, 4 mission_finished, 8 fw_mission_takeoff.
//     mode "=" feeds back the previous returned mode.
//   E <event> [args]                   events sent during the preceding U (and its failsafe_rc_override)
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <px4_platform_common/px4_config.h>
#include <lib/parameters/param.h>
#include <px4_platform_common/events.h>

#include "failsafe.h"
#include "../ModeUtil/mode_requirements.hpp"
#include <uORB/topics/vehicle_status.h>

#undef param_get

static std::map<int, param_value_u> g_params;
static std::vector<std::string> g_events;

static void reset_params()
{
	g_params.clear();
}

static int param_index(const char *name)
{
	for (int i = 0; i < (int)(sizeof(px4::parameters) / sizeof(px4::parameters[0])); ++i) {
		if (strcmp(px4::parameters[i].name, name) == 0) {
			return i;
		}
	}

	fprintf(stderr, "unknown param %s\n", name);
	exit(2);
}

static void set_param(const std::string &assignment)
{
	size_t eq = assignment.find('=');
	std::string name = assignment.substr(0, eq);
	std::string value = assignment.substr(eq + 1);
	int idx = param_index(name.c_str());
	param_value_u v;

	if (px4::parameters_type[idx] == PARAM_TYPE_FLOAT) {
		v.f = strtof(value.c_str(), nullptr);

	} else {
		v.i = (int32_t)strtol(value.c_str(), nullptr, 10);
	}

	g_params[idx] = v;
}

extern "C" {

int param_get(param_t param, void *val)
{
	auto it = g_params.find((int)param);
	param_value_u v = it != g_params.end() ? it->second : px4::parameters[param].val;
	memcpy(val, &v, 4);
	return 0;
}

int param_get_mark_used(param_t param, void *val) { return param_get(param, val); }
const char *param_name(param_t param) { return px4::parameters[param].name; }
param_type_t param_type(param_t param) { return px4::parameters_type[param]; }
int param_set(param_t param, const void *val) { return -1; }
int param_set_no_notification(param_t param, const void *val) { return -1; }

void px4_log_error(const char *module_name, const char *fmt, ...) {}
void mavlink_log_and_print(int severity, int log_level, const char *module_name, orb_advert_t *mavlink_log_pub,
			   const char *fmt, ...) {}
}

struct EventName {
	uint32_t id;
	const char *name;
	const char *args; // argument sizes after the custom mode: a=action(1) c=cause(1) d=delay(2) m=mode(4)
};

#define EV(n, a) {events::ID(n), n, a}
static const EventName g_event_names[] = {
	EV("commander_failsafe_enter_generic_hold", "mad"),
	EV("commander_failsafe_enter_hold", "madc"),
	EV("commander_failsafe_enter_generic_warn", "m"),
	EV("commander_failsafe_enter_autopilot_disengaged", "ma"),
	EV("commander_failsafe_enter_generic", "ma"),
	EV("commander_failsafe_enter_low_bat", ""),
	EV("commander_failsafe_enter_crit_bat_warn", ""),
	EV("commander_failsafe_enter_crit_low_bat_warn", ""),
	EV("commander_failsafe_enter_low_flight_time_warn", ""),
	EV("commander_failsafe_enter_warn", "mc"),
	EV("commander_failsafe_enter", "mac"),
	EV("failsafe_rc_override", ""),
};

static void record_event(uint32_t id, const uint8_t *args)
{
	for (const EventName &e : g_event_names) {
		if (e.id != id) {
			continue;
		}

		std::string line = std::string("E ") + e.name;
		const uint8_t *p = args;

		for (const char *k = e.args; *k; ++k) {
			char buf[32];

			if (*k == 'm') {
				p += 4; // MAVLink custom mode of the user intended mode, not compared

			} else if (*k == 'd') {
				uint16_t d;
				memcpy(&d, p, 2);
				p += 2;
				snprintf(buf, sizeof(buf), " %u", d);
				line += buf;

			} else {
				snprintf(buf, sizeof(buf), " %u", *p);
				p += 1;
				line += buf;
			}
		}

		g_events.push_back(line);
		return;
	}

	fprintf(stderr, "unknown event id %08x\n", id);
	exit(2);
}

namespace events
{
void send(event_s &event) { record_event(event.id, event.arguments); }
namespace util
{
void sendWithoutMessage(uint32_t id, Log external, LogInternal internal) { record_event(id, nullptr); }
}
}

class Holder : public ModuleParams
{
public:
	Holder() : ModuleParams(nullptr) {}
	void reload() { updateParams(); }
	Failsafe failsafe{this};
};

#define BOOL_FLAGS(X) \
	X(angular_velocity_invalid) X(attitude_invalid) X(local_altitude_invalid) X(local_position_invalid) \
	X(local_position_invalid_relaxed) X(local_velocity_invalid) X(global_position_invalid) \
	X(global_position_invalid_relaxed) X(auto_mission_missing) X(offboard_control_signal_lost) \
	X(home_position_invalid) X(manual_control_signal_lost) X(gcs_connection_lost) X(battery_low_remaining_time) \
	X(battery_unhealthy) X(fd_critical_failure) X(fd_esc_arming_failure) X(fd_imbalanced_prop) X(fd_motor_failure) \
	X(fd_motor_stuck_failure) X(fd_alt_loss) X(geofence_breached) X(mission_failure) \
	X(vtol_fixed_wing_system_failure) X(wind_limit_exceeded) X(flight_time_limit_exceeded) \
	X(position_accuracy_low) X(navigator_failure) X(parachute_unhealthy) X(traffic_avoidance_unhealthy) \
	X(remote_id_unhealthy) X(gnss_lost)

#define MASKS(X) \
	X(mode_req_angular_velocity) X(mode_req_attitude) X(mode_req_local_alt) X(mode_req_local_position) \
	X(mode_req_local_position_relaxed) X(mode_req_global_position) X(mode_req_global_position_relaxed) \
	X(mode_req_mission) X(mode_req_offboard_signal) X(mode_req_home_position) \
	X(mode_req_wind_and_flight_time_compliance) X(mode_req_prevent_arming) X(mode_req_manual_control) \
	X(mode_req_other) X(mode_not_supported)

static void set_bool_flags(failsafe_flags_s &f, uint32_t bits)
{
	int i = 0;
#define X(n) f.n = (bits >> i++) & 1;
	BOOL_FLAGS(X)
#undef X
}

static void set_masks(failsafe_flags_s &f, const uint32_t *m)
{
	int i = 0;
#define X(n) f.n = m[i++];
	MASKS(X)
#undef X
}

static std::string masks_line(const failsafe_flags_s &f)
{
	std::string s = "M";
	char buf[16];
#define X(n) snprintf(buf, sizeof(buf), " %x", f.n); s += buf;
	MASKS(X)
#undef X
	return s;
}

struct Runner {
	Holder *holder{nullptr};
	failsafe_flags_s flags{};
	uint8_t last_mode{0};

	~Runner() { delete holder; }

	void start(int vehicle_type, const std::vector<std::string> &assignments)
	{
		delete holder;
		reset_params();

		for (const std::string &a : assignments) {
			set_param(a);
		}

		holder = new Holder();
		flags = failsafe_flags_s{};
		mode_util::getModeRequirements(vehicle_type, flags);
		last_mode = 0;
	}

	void params(const std::vector<std::string> &assignments)
	{
		for (const std::string &a : assignments) {
			set_param(a);
		}

		holder->reload();
	}

	bool defer(bool enabled, int timeout_s) { return holder->failsafe.deferFailsafes(enabled, timeout_s); }

	std::string step(uint64_t time_us, int state_bits, int mode, int vehicle_type, uint32_t flag_bits, int battery_warning,
			 bool mode_updated, bool sticks)
	{
		FailsafeBase::State state{};
		state.armed = state_bits & 1;
		state.vtol_in_transition_mode = state_bits & 2;
		state.mission_finished = state_bits & 4;
		state.fw_mission_takeoff = state_bits & 8;
		state.user_intended_mode = mode;
		state.vehicle_type = vehicle_type;
		set_bool_flags(flags, flag_bits);
		flags.battery_warning = battery_warning;
		g_events.clear();
		FailsafeBase &fs = holder->failsafe;
		uint8_t ret = fs.update(time_us, state, mode_updated, sticks, flags);
		FailsafeBase::Action action = fs.selectedAction();
		int nav = action == FailsafeBase::Action::Terminate ? vehicle_status_s::NAVIGATION_STATE_TERMINATION
			  : FailsafeBase::modeFromAction(action, ret);
		last_mode = ret;
		char buf[96];
		snprintf(buf, sizeof(buf), " %d %d %d %d %d %d", (int)action, ret, nav, fs.userTakeoverActive(),
			 fs.failsafeDeferred(), fs.getDeferFailsafes());
		std::string out = buf;

		for (const std::string &e : g_events) {
			out += "\n" + e;
		}

		return out;
	}
};

static std::vector<std::string> split(const std::string &line)
{
	std::vector<std::string> w;
	std::istringstream ss(line);
	std::string t;

	while (ss >> t) {
		w.push_back(t);
	}

	return w;
}

static int run_tape()
{
	Runner r;
	int vehicle_type = 0;
	std::string line;
	char buf[256];

	while (std::getline(std::cin, line)) {
		std::vector<std::string> w = split(line);

		if (w.empty() || w[0] == "E" || w[0] == "#") {
			if (!w.empty() && w[0] == "#") {
				printf("%s\n", line.c_str());
			}

			continue;
		}

		if (w[0] == "S") {
			vehicle_type = atoi(w[1].c_str());
			r.start(vehicle_type, std::vector<std::string>(w.begin() + 2, w.end()));
			printf("%s\n", line.c_str());

		} else if (w[0] == "Q") {
			r.params(std::vector<std::string>(w.begin() + 1, w.end()));
			printf("%s\n", line.c_str());

		} else if (w[0] == "M") {
			uint32_t m[15];

			for (int i = 0; i < 15; ++i) {
				m[i] = (uint32_t)strtoul(w[1 + i].c_str(), nullptr, 16);
			}

			set_masks(r.flags, m);
			printf("%s\n", masks_line(r.flags).c_str());

		} else if (w[0] == "D") {
			bool ok = r.defer(atoi(w[1].c_str()), atoi(w[2].c_str()));
			printf("D %s %s %d\n", w[1].c_str(), w[2].c_str(), ok);

		} else if (w[0] == "U") {
			uint64_t t = strtoull(w[1].c_str(), nullptr, 10);
			int bits = atoi(w[2].c_str());
			int mode = w[3] == "=" ? r.last_mode : atoi(w[3].c_str());
			uint32_t flag_bits = (uint32_t)strtoul(w[4].c_str(), nullptr, 16);
			int bw = atoi(w[5].c_str());
			bool mu = atoi(w[6].c_str());
			bool st = atoi(w[7].c_str());
			std::string out = r.step(t, bits, mode, vehicle_type, flag_bits, bw, mu, st);
			snprintf(buf, sizeof(buf), "U %" PRIu64 " %d %d %x %d %d %d", t, bits, mode, flag_bits, bw, mu, st);
			printf("%s%s\n", buf, out.c_str());

		} else {
			fprintf(stderr, "bad line: %s\n", line.c_str());
			return 2;
		}
	}

	return 0;
}

struct ParamChoice {
	const char *name;
	std::vector<const char *> values;
};

static const std::vector<ParamChoice> g_choices = {
	{"NAV_DLL_ACT", {"0", "1", "2", "3", "5", "6", "7", "4"}},
	{"NAV_RCL_ACT", {"0", "1", "2", "3", "5", "6", "7", "4"}},
	{"COM_RCL_EXCEPT", {"0", "1", "2", "4", "7", "31"}},
	{"COM_DLL_EXCEPT", {"0", "1", "2", "4", "7", "31"}},
	{"COM_RC_IN_MODE", {"0", "1", "2", "3", "4"}},
	{"GF_ACTION", {"0", "1", "2", "3", "4", "5"}},
	{"COM_SPOOLUP_TIME", {"0.0", "1.0", "0.7", "2.3"}},
	{"CBRK_FLIGHTTERM", {"121212", "0"}},
	{"COM_ACT_FAIL_ACT", {"0", "1", "2", "3", "4"}},
	{"COM_LOW_BAT_ACT", {"0", "1", "2", "3", "4", "5", "6"}},
	{"COM_OBL_RC_ACT", {"0", "1", "2", "3", "4", "5", "6", "7"}},
	{"COM_QC_ACT", {"-1", "0", "1", "2"}},
	{"COM_WIND_MAX_ACT", {"0", "1", "2", "3", "4", "5"}},
	{"COM_POS_LOW_ACT", {"0", "1", "2", "3", "4", "5"}},
	{"COM_ARM_ODID", {"0", "1", "2", "3", "4", "5"}},
	{"COM_PARACHUTE", {"0", "1", "2", "3", "4"}},
	{"COM_TRAFF_AVOID", {"0", "1", "2", "3", "4"}},
	{"COM_GNSSLOSS_ACT", {"0", "1", "2", "3", "4"}},
	{"COM_FAIL_ACT_T", {"5.0", "0.0", "0.05", "0.7", "2.3", "1.0"}},
	{"COM_POS_FS_ACT", {"0", "1"}},
};

static const int g_modes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 26, 30};

static int gen(unsigned seed, int scenarios, int steps)
{
	std::mt19937 rng(seed);
	auto uni = [&](int n) { return (int)(rng() % (unsigned)n); };
	auto chance = [&](double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p; };
	Runner r;

	for (int s = 0; s < scenarios; ++s) {
		int vehicle_type = chance(0.8) ? 1 : (chance(0.5) ? 2 : 3);
		std::vector<std::string> assignments;

		for (const ParamChoice &c : g_choices) {
			if (chance(0.35)) {
				assignments.push_back(std::string(c.name) + "=" + c.values[uni(c.values.size())]);
			}
		}

		std::string sline = "S " + std::to_string(vehicle_type);

		for (const std::string &a : assignments) {
			sline += " " + a;
		}

		printf("%s\n", sline.c_str());
		r.start(vehicle_type, assignments);

		if (chance(0.15)) {
			uint32_t m[15];
			int i = 0;
#define X(n) m[i++] = r.flags.n;
			MASKS(X)
#undef X
			m[13] |= 1u << g_modes[uni(sizeof(g_modes) / sizeof(g_modes[0]))];
			m[14] |= chance(0.5) ? (1u << 12) : 0;
			set_masks(r.flags, m);
			printf("%s\n", masks_line(r.flags).c_str());
		}

		uint64_t t = 1000000ull + (uint64_t)uni(5000000);
		int mode = chance(0.5) ? 2 : g_modes[uni(sizeof(g_modes) / sizeof(g_modes[0]))];
		int state_bits = chance(0.7) ? 1 : 0;
		uint32_t flag_bits = 0;
		int bw = 0;
		double flip = chance(0.5) ? 0.01 : 0.03;
		int terminated_for = -1;

		for (int k = 0; k < steps; ++k) {
			static const uint64_t dts[] = {10000, 10000, 20000, 100000, 250000, 500000, 1000000, 2000000, 3000000, 6000000};
			t += dts[uni(10)];

			if (chance(0.03)) {
				t += (uint64_t)uni(10000000);
			}

			for (int b = 0; b < 32; ++b) {
				if (chance(flip)) {
					flag_bits ^= 1u << b;
				}
			}

			if (chance(0.03)) {
				flag_bits = 0;
			}

			if (chance(0.03)) {
				static const int levels[] = {0, 0, 1, 2, 3, 4, 6};
				bw = levels[uni(7)];
			}

			bool mode_updated = false;
			bool sticks = chance(0.04);
			int mode_in = r.last_mode;

			if (k == 0) {
				mode_in = mode;

			} else if (chance(0.06)) {
				mode_in = g_modes[uni(sizeof(g_modes) / sizeof(g_modes[0]))];
				mode_updated = chance(0.7);

			} else if (chance(0.02)) {
				mode_updated = true;
			}

			if ((state_bits & 1) ? chance(0.01) : chance(0.2)) {
				state_bits ^= 1;
			}

			if (chance(0.02)) {
				state_bits ^= 1 << (1 + uni(3));
			}

			if (chance(0.03)) {
				bool en = chance(0.6);
				static const int timeouts[] = {0, -1, 3, 10};
				int to = timeouts[uni(4)];
				bool ok = r.defer(en, to);
				printf("D %d %d %d\n", en, to, ok);
			}

			if (chance(0.01)) {
				const ParamChoice &c = g_choices[uni(g_choices.size())];
				std::string a = std::string(c.name) + "=" + c.values[uni(c.values.size())];
				r.params({a});
				printf("Q %s\n", a.c_str());
			}

			std::string out = r.step(t, state_bits, mode_in, vehicle_type, flag_bits, bw, mode_updated, sticks);
			printf("U %" PRIu64 " %d %d %x %d %d %d%s\n", t, state_bits, mode_in, flag_bits, bw, mode_updated, sticks,
			       out.c_str());

			if (r.holder->failsafe.selectedAction() == FailsafeBase::Action::Disarm && chance(0.8)) {
				state_bits &= ~1;
			}

			if (r.holder->failsafe.selectedAction() == FailsafeBase::Action::Terminate) {
				if (terminated_for < 0) {
					terminated_for = 0;
				}

				if (++terminated_for > 3) {
					break;
				}
			}
		}
	}

	return 0;
}

int main(int argc, char **argv)
{
	if (argc >= 2 && strcmp(argv[1], "run") == 0) {
		return run_tape();
	}

	if (argc >= 5 && strcmp(argv[1], "gen") == 0) {
		return gen((unsigned)atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
	}

	fprintf(stderr, "usage: fsref run < tape | fsref gen <seed> <scenarios> <steps>\n");
	return 2;
}
