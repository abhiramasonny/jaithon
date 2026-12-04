// uORB, parameter, time and log stubs for autoref: topics live in one in-process slot each, parameters
// come from PX4's generated default table with overrides set by the driver, time is the driver's.
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <px4_platform_common/px4_config.h>
#include <drivers/drv_hrt.h>
#include <lib/parameters/param.h>
#include <parameters/px4_parameters.hpp>
#include <uORB/Publication.hpp>
#include <uORB/Subscription.hpp>
#include <uORB/SubscriptionMultiArray.hpp>
#include <px4_platform_common/events.h>

#undef param_get

uint64_t autoref_now = 0;
std::map<std::string, float> autoref_params;

struct TopicSlot {
	std::vector<uint8_t> data;
	unsigned generation{0};
};

static TopicSlot &slot(ORB_ID id)
{
	static TopicSlot slots[512];
	return slots[static_cast<size_t>(id)];
}

void autoref_publish(const orb_metadata *meta, const void *data)
{
	TopicSlot &s = slot(static_cast<ORB_ID>(meta->o_id));
	s.data.assign((const uint8_t *)data, (const uint8_t *)data + meta->o_size);
	s.generation++;
}

void autoref_clear_topics()
{
	for (size_t i = 0; i < 512; i++) {
		TopicSlot &s = slot(static_cast<ORB_ID>(i));
		s.data.clear();
		s.generation = 0;
	}
}

hrt_abstime hrt_absolute_time() { return autoref_now; }

namespace uORB
{
Subscription::Subscription(ORB_ID id, uint8_t instance) : _orb_id(id), _instance(instance) {}
Subscription::Subscription(const orb_metadata *meta, uint8_t instance) :
	_orb_id(meta ? static_cast<ORB_ID>(meta->o_id) : ORB_ID::INVALID), _instance(instance) {}
Subscription::~Subscription() {}
Subscription::Subscription(const Subscription &other) : _orb_id(other._orb_id), _instance(other._instance) {}
Subscription &Subscription::operator=(const Subscription &other)
{
	_orb_id = other._orb_id;
	_instance = other._instance;
	_last_generation = 0;
	return *this;
}
Subscription &Subscription::operator=(Subscription &&other) noexcept { return *this = static_cast<const Subscription &>(other); }
bool Subscription::subscribe() { return true; }
void Subscription::unsubscribe() {}
bool Subscription::advertised() { return _orb_id != ORB_ID::INVALID && slot(_orb_id).generation > 0; }

bool Subscription::updated()
{
	if (_orb_id == ORB_ID::INVALID || _instance != 0) { return false; }

	const TopicSlot &s = slot(_orb_id);
	return s.generation > 0 && s.generation != _last_generation;
}

bool Subscription::update(void *dst)
{
	if (!updated()) { return false; }

	return copy(dst);
}

bool Subscription::copy(void *dst)
{
	if (_orb_id == ORB_ID::INVALID || _instance != 0) { return false; }

	const TopicSlot &s = slot(_orb_id);

	if (s.generation == 0) { return false; }

	memcpy(dst, s.data.data(), s.data.size());
	_last_generation = s.generation;
	return true;
}

bool Subscription::ChangeInstance(uint8_t instance) { _instance = instance; return true; }
unsigned Subscription::get_last_generation() const { return _last_generation; }

void subscribeMultiArray(Subscription *subscriptions, uint8_t count, ORB_ID id)
{
	for (uint8_t i = 0; i < count; i++) { subscriptions[i] = Subscription(id, i); }
}

bool PublicationBase::advertise() { _handle = (orb_advert_t)this; return true; }

bool PublicationBase::publish(const void *data)
{
	advertise();
	autoref_publish(get_orb_meta(_orb_id), data);
	return true;
}
}

namespace events
{
void send(event_s &event) {}
}

extern "C" {

int param_get(param_t param, void *val)
{
	if (param >= sizeof(px4::parameters) / sizeof(px4::parameters[0])) { return -1; }

	const char *name = px4::parameters[param].name;
	const auto it = autoref_params.find(name);
	const bool is_float = px4::parameters_type[param] == PARAM_TYPE_FLOAT;

	if (is_float) {
		*static_cast<float *>(val) = it != autoref_params.end() ? it->second : px4::parameters[param].val.f;

	} else {
		*static_cast<int32_t *>(val) = it != autoref_params.end() ? (int32_t)it->second : px4::parameters[param].val.i;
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

void px4_log_modulename(int level, const char *module_name, const char *fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	vfprintf(stderr, fmt, args);
	va_end(args);
	fputc('\n', stderr);
}

void px4_log_warn(const char *module, const char *fmt, ...) {}

void mavlink_log_and_print(int severity, int log_level, const char *module_name, orb_advert_t *mavlink_log_pub,
			   const char *fmt, ...) {}

void px4_log_error(const char *module, const char *fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	vfprintf(stderr, fmt, args);
	va_end(args);
	fputc('\n', stderr);
}

}
