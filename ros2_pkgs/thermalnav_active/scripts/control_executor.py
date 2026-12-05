"""Humble single-writer executor with due control ahead of queued slow work.

All callbacks remain serialized. A due timer runs its complete safety/control
callback, never a replay of the previous Twist. Taking the timer uses the same
handle operation as Humble's Executor._take_timer and honors its callback group.
"""
from rclpy.executors import SingleThreadedExecutor
from rclpy.exceptions import TimerCancelledError

class ControlPriorityExecutor(SingleThreadedExecutor):
    def __init__(self,node):
        super().__init__(context=node.context);self.control_node=node

    def refresh_clock(self):
        # A due wall timer must not stamp a fresh command with an old /clock
        # value left queued behind region/image work. Take the existing depth-1
        # TimeSource subscription using Humble's normal subscription operation.
        # A previously queued executor handler can safely find an empty queue.
        node=self.control_node
        sub=getattr(getattr(node,'_time_source',None),'_clock_sub',None)
        if sub is None or not sub.callback_group.beginning_execution(sub):return
        try:
            message=self._take_subscription(sub)
            if message is not None:
                sub.callback(message)
                node.clock_priority_dispatches=getattr(node,'clock_priority_dispatches',0)+1
        finally:sub.callback_group.ending_execution(sub)

    def spin_once(self,timeout_sec=None):
        node=self.control_node;timer=node.control;ran=False
        if self.context.ok() and not timer.is_canceled() and timer.is_ready():self.refresh_clock()
        if (self.context.ok() and not timer.is_canceled() and not getattr(timer,'_executor_event',False)
            and timer.is_ready() and timer.callback_group.beginning_execution(timer)):
            try:
                try:
                    with timer.handle:timer.handle.call_timer()
                except TimerCancelledError:pass
                else:
                    timer.callback();ran=True
                    node.control_priority_dispatches=getattr(node,'control_priority_dispatches',0)+1
            finally:timer.callback_group.ending_execution(timer)
        # Always let one other callback run; inputs/maps cannot be starved by
        # a catch-up burst. The next call rechecks the control deadline.
        super().spin_once(timeout_sec=0. if ran else timeout_sec)
