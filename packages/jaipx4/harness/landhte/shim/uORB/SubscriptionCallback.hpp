// Harness SubscriptionCallbackWorkItem: the subscription half only; the harness decides when Run() executes.
#pragma once

#include <px4_platform_common/px4_work_queue/WorkItem.hpp>

#include "SubscriptionInterval.hpp"

namespace uORB
{

class SubscriptionCallback : public SubscriptionInterval
{
public:
	SubscriptionCallback(const orb_metadata *meta, uint32_t interval_us = 0, uint8_t instance = 0) :
		SubscriptionInterval(meta, interval_us, instance) {}

	bool registerCallback() { return true; }
	void unregisterCallback() {}
};

class SubscriptionCallbackWorkItem : public SubscriptionCallback
{
public:
	SubscriptionCallbackWorkItem(px4::WorkItem *work_item, const orb_metadata *meta, uint8_t instance = 0) :
		SubscriptionCallback(meta, 0, instance) {}

	void set_required_updates(uint8_t required_updates) {}
};

} // namespace uORB
