// Harness SubscriptionCallback: registration on the harness node and PX4's count and interval gate in call();
// scheduling queues the work item for the harness to run.
#pragma once

#include <algorithm>

#include <px4_platform_common/px4_work_queue/WorkItem.hpp>

#include "SubscriptionInterval.hpp"

namespace uORB
{

class SubscriptionCallback : public SubscriptionInterval
{
public:
	SubscriptionCallback(const orb_metadata *meta, uint32_t interval_us = 0, uint8_t instance = 0) :
		SubscriptionInterval(meta, interval_us, instance) {}
	virtual ~SubscriptionCallback() { unregisterCallback(); }

	bool registerCallback()
	{
		if (!_registered) {
			if (_subscription.subscribe()) {
				_subscription.node()->callbacks.push_back(this);
				_registered = true;
			}
		}

		return _registered;
	}

	void unregisterCallback()
	{
		if (_registered && _subscription.node()) {
			auto &v = _subscription.node()->callbacks;
			v.erase(std::remove(v.begin(), v.end(), this), v.end());
		}

		_registered = false;
	}

	bool ChangeInstance(uint8_t instance)
	{
		bool ret = false;

		if (instance != get_instance()) {
			const bool registered = _registered;

			if (registered) {
				unregisterCallback();
			}

			if (_subscription.ChangeInstance(instance)) {
				ret = true;
			}

			if (registered) {
				registerCallback();
			}

		} else {
			return true;
		}

		return ret;
	}

	virtual void call(unsigned generation) = 0;
	bool registered() const { return _registered; }

protected:
	bool _registered{false};
	unsigned _last_scheduled_generation{0};
};

class SubscriptionCallbackWorkItem : public SubscriptionCallback
{
public:
	SubscriptionCallbackWorkItem(px4::WorkItem *work_item, const orb_metadata *meta, uint8_t instance = 0) :
		SubscriptionCallback(meta, 0, instance), _work_item(work_item) {}

	void call(unsigned generation) override
	{
		if (((generation - _last_scheduled_generation) >= _required_updates) && interval_elapsed()) {
			_last_scheduled_generation = generation;
			_work_item->ScheduleNow();
		}
	}

	void set_required_updates(uint8_t required_updates) { _required_updates = required_updates; }

private:
	px4::WorkItem *_work_item;
	uint8_t _required_updates{0};
};

inline void HarnessNode::write(const void *src)
{
	if (data.empty()) {
		data.resize((size_t)meta->o_size * meta->o_queue);
	}

	const unsigned g = generation++;
	const size_t offset = (meta->o_queue > 1) ? ((size_t)meta->o_size * (g % meta->o_queue)) : 0;
	memcpy(data.data() + offset, src, meta->o_size);

	if (harness_hook()) {
		harness_hook()(meta, instance, src);
	}

	std::vector<SubscriptionCallback *> cbs = callbacks;

	for (auto *c : cbs) {
		c->call(g + 1);
	}

	data_valid = true;
}

} // namespace uORB
