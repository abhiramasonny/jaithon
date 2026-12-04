// Harness ScheduledWorkItem: scheduling calls are no-ops.
#pragma once

#include "WorkItem.hpp"

namespace px4
{

class ScheduledWorkItem : public WorkItem
{
public:
	ScheduledWorkItem(const char *name, const wq_config_t &config) : WorkItem(name, config) {}

	void ScheduleDelayed(uint32_t delay_us) {}
	void ScheduleOnInterval(uint32_t interval_us, uint32_t delay_us = 0) {}
	void ScheduleClear() {}
};

} // namespace px4
