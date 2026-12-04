// Harness ScheduledWorkItem: one pending hrt call per item (a new ScheduleDelayed replaces it), fired by the
// harness once the clock reaches it.
#pragma once

#include "WorkItem.hpp"

namespace px4
{

class ScheduledWorkItem;
void harness_timer(ScheduledWorkItem *item, hrt_abstime deadline);

class ScheduledWorkItem : public WorkItem
{
public:
	ScheduledWorkItem(const char *name, const wq_config_t &config) : WorkItem(name, config) {}

	void ScheduleDelayed(uint32_t delay_us) { harness_timer(this, hrt_absolute_time() + delay_us); }
	void ScheduleAt(hrt_abstime time_us) { harness_timer(this, time_us); }
	void ScheduleClear() { harness_timer(this, 0); }

	hrt_abstime deadline{0};
};

} // namespace px4
