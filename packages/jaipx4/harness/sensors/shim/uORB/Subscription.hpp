// Harness uORB: device nodes with PX4's queue, generation and callback semantics (uORBDeviceNode, uORBManager,
// Subscription.cpp), single threaded. Callbacks mark work items scheduled; the harness runs them.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#include <uORB/uORB.h>
#include <uORB/topics/uORBTopics.hpp>

namespace px4
{
class WorkItem;
}

namespace uORB
{

class SubscriptionCallback;

struct HarnessNode {
	const orb_metadata *meta{nullptr};
	uint8_t instance{0};
	bool advertised{false};
	bool data_valid{false};
	unsigned generation{0};
	std::vector<uint8_t> data;
	std::vector<SubscriptionCallback *> callbacks;

	unsigned initial_generation() const { return generation - (data_valid ? 1 : 0); }

	bool copy(void *dst, unsigned &gen)
	{
		if (!data_valid) {
			return false;
		}

		if (meta->o_queue == 1) {
			memcpy(dst, data.data(), meta->o_size);
			gen = generation;
			return true;
		}

		if (generation == gen) {
			--gen;
		}

		const unsigned lo = generation - meta->o_queue;

		if (!((gen - lo) <= (generation - 1 - lo))) {
			gen = lo;
		}

		memcpy(dst, data.data() + meta->o_size * (gen % meta->o_queue), meta->o_size);
		++gen;
		return true;
	}

	void write(const void *src);
};

using HarnessHook = void (*)(const orb_metadata *meta, uint8_t instance, const void *data);

inline HarnessHook &harness_hook()
{
	static HarnessHook hook = nullptr;
	return hook;
}

inline std::map<std::pair<int, uint8_t>, HarnessNode> &harness_nodes()
{
	static std::map<std::pair<int, uint8_t>, HarnessNode> nodes;
	return nodes;
}

inline HarnessNode *harness_find(ORB_ID id, uint8_t instance)
{
	auto it = harness_nodes().find({(int)id, instance});
	return it == harness_nodes().end() ? nullptr : &it->second;
}

inline HarnessNode *harness_create(ORB_ID id, uint8_t instance)
{
	HarnessNode &n = harness_nodes()[{(int)id, instance}];
	n.meta = get_orb_meta(id);
	n.instance = instance;
	return &n;
}

class Subscription
{
public:
	Subscription() = default;
	Subscription(ORB_ID id, uint8_t instance = 0) : _orb_id(id), _instance(instance) { subscribe(); }
	Subscription(const orb_metadata *meta, uint8_t instance = 0) :
		_orb_id(meta == nullptr ? ORB_ID::INVALID : static_cast<ORB_ID>(meta->o_id)), _instance(instance) { subscribe(); }
	Subscription(const Subscription &other) : _orb_id(other._orb_id), _instance(other._instance) {}
	Subscription &operator=(const Subscription &other)
	{
		unsubscribe();
		_orb_id = other._orb_id;
		_instance = other._instance;
		return *this;
	}

	bool subscribe()
	{
		if (_node) {
			return true;
		}

		if (_orb_id == ORB_ID::INVALID) {
			return false;
		}

		_node = harness_find(_orb_id, _instance);

		if (_node) {
			_last_generation = _node->initial_generation();
			return true;
		}

		return false;
	}

	void unsubscribe()
	{
		_node = nullptr;
		_last_generation = 0;
	}

	bool advertised() { return subscribe() && _node->advertised; }

	bool updated() { return subscribe() && _node->advertised && (_node->generation - _last_generation) != 0; }

	bool update(void *dst)
	{
		if (!subscribe() || !_node->advertised || (_node->generation - _last_generation) == 0) {
			return false;
		}

		return _node->copy(dst, _last_generation);
	}

	bool copy(void *dst)
	{
		if (!subscribe() || !_node->advertised) {
			return false;
		}

		return _node->copy(dst, _last_generation);
	}

	bool ChangeInstance(uint8_t instance)
	{
		if (instance != _instance) {
			if (harness_find(_orb_id, instance)) {
				unsubscribe();
				_instance = instance;
				subscribe();
				return true;
			}

			return false;
		}

		return true;
	}

	bool valid() const { return _orb_id != ORB_ID::INVALID; }
	uint8_t get_instance() const { return _instance; }
	unsigned get_last_generation() const { return _node ? _last_generation : 0; }
	orb_id_t get_topic() const { return get_orb_meta(_orb_id); }
	ORB_ID orb_id() const { return _orb_id; }
	HarnessNode *node() { return _node; }

private:
	ORB_ID _orb_id{ORB_ID::INVALID};
	uint8_t _instance{0};
	HarnessNode *_node{nullptr};
	unsigned _last_generation{0};
};

template<class T>
class SubscriptionData : public Subscription
{
public:
	SubscriptionData(ORB_ID id, uint8_t instance = 0) : Subscription(id, instance) { copy(&_data); }
	SubscriptionData(const orb_metadata *meta, uint8_t instance = 0) : Subscription(meta, instance) { copy(&_data); }
	bool update() { return Subscription::update(&_data); }
	const T &get() const { return _data; }

private:
	T _data{};
};

} // namespace uORB
