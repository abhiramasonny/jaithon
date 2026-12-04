#: nav2_util::SimpleActionServer on jaiROS: one current goal and one pending (preempting) goal, Nav2's accept,
#: cancel, preempt, terminate and succeed semantics. Nav2 runs `work()` on a thread; here the execute callback
#: is called from the executor and either finishes the goal before returning (planners) or returns false and
#: later calls `work_done()` from its own timers (controllers, behaviors, navigators).
from jairos import ActionServer, GoalResponse, CancelResponse

pub class SimpleActionServer {
    pub var node: any
    pub var action_type: any
    pub var action_name: str
    pub var execute_callback: any
    pub var completion_callback: any
    pub var server: any
    pub var server_active: bool
    pub var stop_execution: bool
    pub var preempt_requested: bool
    pub var current_handle: any
    pub var pending_handle: any
    pub var running: bool
    var _kick: any

    #: Serve `action_type` on `action_name` for `node`. `execute_callback()` returns true when the current goal
    #: was finished synchronously, false when the caller will call `work_done()` later.
    pub fn init(
        self,
        node: any,
        action_type: any,
        action_name: str,
        execute_callback: any,
        completion_callback: any = null,
        result_timeout: float = 900.0
    ) {
        self.node = node
        self.action_type = action_type
        self.action_name = action_name
        self.execute_callback = execute_callback
        self.completion_callback = completion_callback
        self.server_active = false
        self.stop_execution = false
        self.preempt_requested = false
        self.current_handle = null
        self.pending_handle = null
        self.running = false
        self._kick = null
        self.server = ActionServer(
            node,
            action_type,
            action_name,
            |g| null,
            goal_callback: |req| self.handle_goal(req),
            cancel_callback: |h| self.handle_cancel(h),
            handle_accepted_callback: |h| self.handle_accepted(h),
            result_timeout: result_timeout
        )
    }

    fn _log(self) -> any { return self.node.get_logger() }

    pub fn handle_goal(self, request: any) -> GoalResponse {
        if not self.server_active {
            self._log().info(
                f"[{self.action_name}] [ActionServer] Action server is inactive. Rejecting the goal."
            )
            return GoalResponse.REJECT
        }
        return GoalResponse.ACCEPT
    }

    pub fn handle_cancel(self, handle: any) -> CancelResponse {
        if not handle.is_active() {
            self._log().warn(
                f"[{self.action_name}] [ActionServer] Received request for goal cancellation,but the handle is inactive, so reject the request"
            )
            return CancelResponse.REJECT
        }
        return CancelResponse.ACCEPT
    }

    pub fn is_active(self, handle: any) -> bool { return handle is not null and handle.is_active() }

    pub fn handle_accepted(self, handle: any) -> void {
        handle.execute(|g| null)
        if self.is_active(self.current_handle) or self.running {
            if self.is_active(self.pending_handle) {
                self._log().warn(
                    f"[{self.action_name}] [ActionServer] The pending slot is occupied. The previous pending goal will be terminated and replaced."
                )
                self.terminate_handle(self.pending_handle)
            }
            self.pending_handle = handle
            self.preempt_requested = true
        } else {
            if self.is_active(self.pending_handle) {
                self.terminate_handle(self.pending_handle)
                self.preempt_requested = false
            }
            self.current_handle = handle
            self.start_work()
        }
    }

    #: Run the execute callback from the executor (Nav2 starts `work()` on a new thread).
    pub fn start_work(self) -> void {
        self.running = true
        if self._kick is null { self._kick = self.node.create_guard_condition(|| self.kick()) }
        self._kick.trigger()
    }

    pub fn kick(self) -> void { self.work() }

    #: One round of Nav2's `work()` loop: execute, then terminate leftovers and continue with a pending goal.
    pub fn work(self) -> void {
        while not self.stop_execution and self.is_active(self.current_handle) {
            var finished = true
            try {
                finished = self.execute_callback()
            } catch e: Error {
                self._log().error(
                    f"Action server failed while executing action callback: \"{e.message}\""
                )
                self.terminate_all()
                if self.completion_callback is not null { self.completion_callback() }
                self.running = false
                return
            }
            if not finished { return }
            if not self._after_execute() { break }
        }
        self.running = false
    }

    #: Called by a timer-driven execute callback when its goal loop has ended.
    pub fn work_done(self) -> void {
        if self._after_execute() {
            self.start_work()
        } else {
            self.running = false
        }
    }

    fn _after_execute(self) -> bool {
        if self.stop_execution {
            self.terminate_all()
            if self.completion_callback is not null { self.completion_callback() }
            return false
        }
        if self.is_active(self.current_handle) {
            self.terminate_handle(self.current_handle)
            self.current_handle = null
            if self.completion_callback is not null { self.completion_callback() }
        }
        if self.is_active(self.pending_handle) {
            self.accept_pending_goal()
            return true
        }
        return false
    }

    pub fn activate(self) -> void {
        self.server_active = true
        self.stop_execution = false
    }

    pub fn deactivate(self) -> void {
        self.server_active = false
        self.stop_execution = true
        if self.running {
            self._log().warn(
                f"[{self.action_name}] [ActionServer] Requested to deactivate server but goal is still executing. Should check if action server is running before deactivating."
            )
            self.terminate_all()
            if self.completion_callback is not null { self.completion_callback() }
            self.running = false
        }
    }

    pub fn is_running(self) -> bool { return self.running }

    pub fn is_server_active(self) -> bool { return self.server_active }

    pub fn is_preempt_requested(self) -> bool { return self.preempt_requested }

    #: Make the pending goal current (aborting the current one) and return its request.
    pub fn accept_pending_goal(self) -> any {
        if not self.is_active(self.pending_handle) { return null }
        if self.is_active(self.current_handle) and self.current_handle is not self.pending_handle {
            self._log().info(
                f"[{self.action_name}] [ActionServer] Preempting the goal with the pending goal"
            )
            self.current_handle.abort(self.action_type.Result())
        }
        self.current_handle = self.pending_handle
        self.pending_handle = null
        self.preempt_requested = false
        return self.current_handle.request
    }

    pub fn terminate_pending_goal(self) -> void {
        if not self.is_active(self.pending_handle) { return }
        self.terminate_handle(self.pending_handle)
        self.pending_handle = null
        self.preempt_requested = false
    }

    pub fn get_current_goal(self) -> any {
        if not self.is_active(self.current_handle) { return null }
        return self.current_handle.request
    }

    pub fn get_current_goal_id(self) -> any {
        if not self.is_active(self.current_handle) { return null }
        return self.current_handle.goal_id
    }

    pub fn get_pending_goal(self) -> any {
        if not self.is_active(self.pending_handle) { return null }
        return self.pending_handle.request
    }

    pub fn is_cancel_requested(self) -> bool {
        if self.current_handle is null { return false }
        if self.pending_handle is not null { return self.pending_handle.is_canceling() }
        return self.current_handle.is_canceling()
    }

    pub fn terminate_handle(self, handle: any, result: any = null) -> void {
        if self.is_active(handle) {
            let r = result ?? self.action_type.Result()
            if handle.is_canceling() {
                self._log().warn(
                    f"[{self.action_name}] [ActionServer] Client requested to cancel the goal. Cancelling."
                )
                handle.canceled(r)
            } else {
                self._log().warn(f"[{self.action_name}] [ActionServer] Aborting handle.")
                handle.abort(r)
            }
        }
    }

    pub fn terminate_all(self, result: any = null) -> void {
        self.terminate_handle(self.current_handle, result)
        self.current_handle = null
        self.terminate_handle(self.pending_handle, result)
        self.pending_handle = null
        self.preempt_requested = false
    }

    pub fn terminate_current(self, result: any = null) -> void {
        self.terminate_handle(self.current_handle, result)
        self.current_handle = null
    }

    pub fn succeeded_current(self, result: any = null) -> void {
        if self.is_active(self.current_handle) {
            self._log().info(
                f"[{self.action_name}] [ActionServer] Setting succeed on current goal."
            )
            self.current_handle.succeed(result ?? self.action_type.Result())
            self.current_handle = null
        }
    }

    pub fn publish_feedback(self, feedback: any) -> void {
        if not self.is_active(self.current_handle) {
            self._log().error(
                f"[{self.action_name}] [ActionServer] Trying to publish feedback when the current goal handle is not active"
            )
            return
        }
        self.current_handle.publish_feedback(feedback)
    }

    pub fn destroy(self) -> void { self.server.destroy() }
}
