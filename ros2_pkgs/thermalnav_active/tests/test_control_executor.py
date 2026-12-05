"""Real ROS /clock must reach the wall controller ahead of queued slow work."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.context import Context
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from rosgraph_msgs.msg import Clock as ClockMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from control_executor import ControlPriorityExecutor


def test_wall_control_refreshes_actual_ros_clock_under_queued_callback_load():
    context = Context()
    rclpy.init(context=context)
    node = Node('control_clock_test', context=context,
                parameter_overrides=[Parameter('use_sim_time', value=True)])
    source = Node('control_clock_test_source', context=context)
    publisher = source.create_publisher(ClockMessage, '/clock', 1)
    done = threading.Event()
    latest = [0.]
    lags = []
    work = []

    def publish_clock():
        begin = time.monotonic()
        while not done.is_set():
            latest[0] = 10. + 2. * (time.monotonic() - begin)
            publisher.publish(ClockMessage(clock=Time(seconds=latest[0]).to_msg()))
            done.wait(.005)

    def control():
        stamp = node.get_clock().now().nanoseconds * 1e-9
        if stamp > 0.:
            lags.append(latest[0] - stamp)

    def slow():
        work.append(1)
        time.sleep(.09)

    wall = Clock(clock_type=ClockType.STEADY_TIME)
    node.control = node.create_timer(.05, control, clock=wall)
    timers = [node.create_timer(.15, slow, clock=wall) for _ in range(3)]
    executor = ControlPriorityExecutor(node)
    executor.add_node(node)
    thread = threading.Thread(target=publish_clock)
    thread.start()
    try:
        end = time.monotonic() + 4.
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=.01)
        assert len(lags) >= 15 and len(work) >= 10
        assert node.clock_priority_dispatches >= 10
        assert np.percentile(lags, 99) < .1, lags
    finally:
        done.set()
        thread.join(timeout=2)
        executor.shutdown()
        node.destroy_node()
        source.destroy_node()
        context.shutdown()
