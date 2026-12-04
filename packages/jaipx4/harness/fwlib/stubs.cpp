// Parameter, time, event and log stubs for fwref: parameters come from PX4's generated default table with the
// overrides the driver sets (rc_cessna by default), time is the driver's.
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include <px4_platform_common/px4_config.h>
#include <drivers/drv_hrt.h>
#include <lib/parameters/param.h>
#include <parameters/px4_parameters.hpp>
#include <px4_platform_common/events.h>

#undef param_get

uint64_t fwref_now = 0;
std::map<std::string, float> fwref_params;

hrt_abstime hrt_absolute_time() { return fwref_now; }

namespace events
{
void send(event_s &event) {}
}

float fwref_param(const char *name)
{
	for (size_t i = 0; i < sizeof(px4::parameters) / sizeof(px4::parameters[0]); i++) {
		if (strcmp(px4::parameters[i].name, name) == 0) {
			const auto it = fwref_params.find(name);

			if (it != fwref_params.end()) { return it->second; }

			return px4::parameters_type[i] == PARAM_TYPE_FLOAT ? px4::parameters[i].val.f : (float)px4::parameters[i].val.i;
		}
	}

	fprintf(stderr, "unknown parameter %s\n", name);
	return 0.f;
}

extern "C" {

int param_get(param_t param, void *val)
{
	if (param >= sizeof(px4::parameters) / sizeof(px4::parameters[0])) { return -1; }

	const char *name = px4::parameters[param].name;
	const auto it = fwref_params.find(name);

	if (px4::parameters_type[param] == PARAM_TYPE_FLOAT) {
		*static_cast<float *>(val) = it != fwref_params.end() ? it->second : px4::parameters[param].val.f;

	} else {
		*static_cast<int32_t *>(val) = it != fwref_params.end() ? (int32_t)it->second : px4::parameters[param].val.i;
	}

	return 0;
}

int param_get_mark_used(param_t param, void *val) { return param_get(param, val); }

int param_set_no_notification(param_t param, const void *val) { return 0; }

param_t param_find(const char *name)
{
	for (size_t i = 0; i < sizeof(px4::parameters) / sizeof(px4::parameters[0]); i++) {
		if (strcmp(px4::parameters[i].name, name) == 0) { return (param_t)i; }
	}

	return PARAM_INVALID;
}

const char *param_name(param_t param) { return px4::parameters[param].name; }

param_type_t param_type(param_t param) { return px4::parameters_type[param]; }

void px4_log_modulename(int level, const char *module_name, const char *fmt, ...) {}

void px4_log_warn(const char *module, const char *fmt, ...) {}

void px4_log_error(const char *module, const char *fmt, ...) {}

}
