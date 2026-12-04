// Harness SubscriptionMultiArray over the harness nodes.
#pragma once

#include "Subscription.hpp"

namespace uORB
{

template<typename T, uint8_t SIZE = ORB_MULTI_MAX_INSTANCES>
class SubscriptionMultiArray
{
public:
	static constexpr uint8_t size() { return SIZE; }
	explicit SubscriptionMultiArray(ORB_ID id)
	{
		for (uint8_t i = 0; i < SIZE; i++) { _subscriptions[i] = Subscription{id, i}; }
	}

	Subscription &operator [](int i) { return _subscriptions[i]; }
	Subscription *begin() { return _subscriptions; }
	Subscription *end() { return _subscriptions + SIZE; }

	bool advertised()
	{
		for (auto &s : _subscriptions) { if (s.advertised()) { return true; } }

		return false;
	}

	uint8_t advertised_count()
	{
		uint8_t count = 0;

		for (auto &s : _subscriptions) { if (s.advertised()) { count++; } }

		return count;
	}

	bool updated()
	{
		for (auto &s : _subscriptions) { if (s.updated()) { return true; } }

		return false;
	}

private:
	Subscription _subscriptions[SIZE];
};

} // namespace uORB
