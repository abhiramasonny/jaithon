// Parameter and log stubs for px4ref: MC_AIRMODE comes from px4ref, every other lookup fails.
#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include <px4_platform_common/px4_config.h>
#include <lib/parameters/param.h>
#include <parameters/px4_parameters.hpp>

#undef param_get

int px4ref_airmode = 0;

extern "C" {

int param_get(param_t param, void *val)
{
	if (param == static_cast<param_t>(px4::params::MC_AIRMODE)) {
		*static_cast<int32_t *>(val) = px4ref_airmode;
		return 0;
	}

	return -1;
}

int param_get_mark_used(param_t param, void *val) { return param_get(param, val); }

const char *param_name(param_t param) { return "px4ref"; }

param_type_t param_type(param_t param) { return PARAM_TYPE_INT32; }

void px4_log_error(const char *module, const char *fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	vfprintf(stderr, fmt, args);
	va_end(args);
	fputc('\n', stderr);
}

}
