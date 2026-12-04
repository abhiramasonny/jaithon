// Harness uORB: one latest message per (topic, instance) with a generation count, as uORB's
// Subscription sees it (updated() until copied, latest message wins). The harness publishes and reads.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include <uORB/uORB.h>

namespace uORB
{

struct HarnessSlot {
	unsigned generation{0};
	std::vector<uint8_t> data;
};

inline std::map<std::pair<const orb_metadata *, uint8_t>, HarnessSlot> &harness_store()
{
	static std::map<std::pair<const orb_metadata *, uint8_t>, HarnessSlot> store;
	return store;
}

using HarnessHook = void (*)(const orb_metadata *meta, const void *data);

inline HarnessHook &harness_hook()
{
	static HarnessHook hook = nullptr;
	return hook;
}

inline void harness_publish(const orb_metadata *meta, uint8_t instance, const void *data, size_t size)
{
	HarnessSlot &s = harness_store()[{meta, instance}];
	s.data.assign(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + size);
	s.generation++;

	if (harness_hook()) {
		harness_hook()(meta, data);
	}
}

class Subscription
{
public:
	Subscription(const orb_metadata *meta, uint8_t instance = 0) : _meta(meta), _instance(instance) {}

	bool advertised() { return slot().generation > 0; }
	bool updated() { return slot().generation != _last_generation; }
	bool update(void *dst) { return updated() && copy(dst); }

	bool copy(void *dst)
	{
		HarnessSlot &s = slot();

		if (s.generation == 0) {
			return false;
		}

		memcpy(dst, s.data.data(), s.data.size());
		_last_generation = s.generation;
		return true;
	}

	bool ChangeInstance(uint8_t instance)
	{
		_instance = instance;
		_last_generation = 0;
		return true;
	}

	bool subscribe() { return true; }
	void unsubscribe() {}
	bool valid() const { return true; }
	uint8_t get_instance() const { return _instance; }
	unsigned get_last_generation() const { return _last_generation; }
	orb_id_t get_topic() const { return _meta; }

private:
	HarnessSlot &slot() { return harness_store()[{_meta, _instance}]; }

	const orb_metadata *_meta;
	uint8_t _instance;
	unsigned _last_generation{0};
};

template<class T>
class SubscriptionData : public Subscription
{
public:
	SubscriptionData(const orb_metadata *meta, uint8_t instance = 0) : Subscription(meta, instance) { copy(&_data); }
	bool update() { return Subscription::update(&_data); }
	const T &get() const { return _data; }

private:
	T _data{};
};

} // namespace uORB
