// Harness WorkItem: ScheduleNow queues the item on its work queue (once until it runs); the harness drains the
// queues in priority order and calls Run().
#pragma once

#include <px4_platform_common/px4_work_queue/WorkQueueManager.hpp>
#include <px4_platform_common/defines.h>
#include <drivers/drv_hrt.h>
#include <lib/mathlib/mathlib.h>
#include <lib/perf/perf_counter.h>

namespace px4
{

class WorkItem;
void harness_schedule(WorkItem *item);

class WorkItem
{
public:
	WorkItem(const char *name, const wq_config_t &config) : _item_name(name), _priority(config.relative_priority) {}
	virtual ~WorkItem() = default;

	virtual void Run() = 0;

	void ScheduleNow() { harness_schedule(this); }
	bool Init() { return true; }
	void Deinit() {}
	bool ChangeWorkQueue(const wq_config_t &config) { _priority = config.relative_priority; return true; }
	const char *ItemName() const { return _item_name; }
	int8_t priority() const { return _priority; }

	bool queued{false};

protected:
	const char *_item_name;
	int8_t _priority;
};

} // namespace px4
