// Harness WorkItem: no queue; Run() is public on the base so the harness calls it at the times it chooses.
#pragma once

#include <px4_platform_common/px4_work_queue/WorkQueueManager.hpp>
#include <px4_platform_common/defines.h>
#include <drivers/drv_hrt.h>
#include <lib/mathlib/mathlib.h>
#include <lib/perf/perf_counter.h>

namespace px4
{

class WorkItem
{
public:
	WorkItem(const char *name, const wq_config_t &config) {}
	virtual ~WorkItem() = default;

	virtual void Run() = 0;

	void ScheduleNow() {}
	bool Init() { return true; }
	void Deinit() {}
	bool ChangeWorkQueue(const wq_config_t &config) { return true; }
	void ScheduleClear() {}
};

} // namespace px4
