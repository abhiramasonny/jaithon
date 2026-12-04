// Harness SubscriptionInterval: platforms/common/uORB/SubscriptionInterval's interval gate over the harness nodes.
#pragma once

#include <drivers/drv_hrt.h>
#include <mathlib/mathlib.h>

#include "Subscription.hpp"

namespace uORB
{

class SubscriptionInterval
{
public:
	SubscriptionInterval(ORB_ID id, uint32_t interval_us = 0, uint8_t instance = 0) :
		_subscription{id, instance}, _interval_us(interval_us) {}
	SubscriptionInterval(const orb_metadata *meta, uint32_t interval_us = 0, uint8_t instance = 0) :
		_subscription{meta, instance}, _interval_us(interval_us) {}
	SubscriptionInterval() : _subscription{(const orb_metadata *)nullptr} {}

	bool subscribe() { return _subscription.subscribe(); }
	void unsubscribe() { _subscription.unsubscribe(); }
	bool advertised() { return _subscription.advertised(); }
	bool updated() { return _subscription.updated() && interval_elapsed(); }
	bool update(void *dst) { return updated() && copy(dst); }

	bool copy(void *dst)
	{
		if (_subscription.copy(dst)) {
			const hrt_abstime now = hrt_absolute_time();

			if (now > _interval_us) {
				_last_update = math::constrain(_last_update + _interval_us, now - _interval_us, now);

			} else {
				_last_update = now;
			}

			return true;
		}

		return false;
	}

	bool valid() const { return _subscription.valid(); }
	uint8_t get_instance() const { return _subscription.get_instance(); }
	uint32_t get_interval_us() const { return _interval_us; }
	unsigned get_last_generation() const { return _subscription.get_last_generation(); }
	orb_id_t get_topic() const { return _subscription.get_topic(); }
	void set_interval_us(uint32_t interval) { _interval_us = interval; }
	void set_interval_ms(uint32_t interval) { _interval_us = interval * 1000; }
	void set_last_update(hrt_abstime t) { _last_update = t; }

protected:
	bool interval_elapsed() const
	{
		if (_interval_us == 0) {
			return true;
		}

		const hrt_abstime last_update = _last_update;
		return hrt_elapsed_time(&last_update) >= _interval_us;
	}

	Subscription _subscription;
	uint64_t _last_update{0};
	uint32_t _interval_us{0};
};

} // namespace uORB
