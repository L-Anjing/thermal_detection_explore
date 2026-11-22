#!/usr/bin/env python3
"""ROS status observer and session idle supervisor; never publishes motion."""
import json
import os
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile,DurabilityPolicy
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from session_metrics import SessionMetrics,atomic
from console_events import ConsoleEvents,ExplorationConsole


class ConsoleNode(Node):
    def __init__(self):
        super().__init__('thermalnav_console')
        self.events=ConsoleEvents();self.done=False
        self.session=SessionMetrics(float(os.getenv('THERMALNAV_IDLE_SECONDS','10')) if os.getenv('ACTIVE_STAGE','exploration')=='exploration' else 0.)
        self.session_path=os.getenv('THERMALNAV_SESSION_FILE','');self.stop_path=os.getenv('THERMALNAV_AUTOSTOP_FILE','')
        self.display=ExplorationConsole(self.events,float(os.getenv('THERMALNAV_CONSOLE_INTERVAL','10')))
        retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String,'/thermalnav/active_status',self.status,retained)
        self.create_subscription(Twist,'/robot0/cmd_vel',lambda m:self.session.command(m.linear.x,m.linear.y,m.angular.z),10)
        self.create_subscription(String,'/thermalnav/semantic/runtime',self.runtime,10)
        self.events.emit('CONSOLE','等待探索状态；仅监听，不发布导航指令')

    def runtime(self,message):
        try:self.session.event(json.loads(message.data));atomic(self.session_path,self.session.snapshot())
        except (ValueError,TypeError):pass

    def status(self,message):
        try:
            s=json.loads(message.data);sim=self.get_clock().now().nanoseconds*1e-9 if self.get_parameter('use_sim_time').value else None
            self.display.update(s,sim)
            trigger=self.session.update(s,sim);atomic(self.session_path,self.session.snapshot())
            if trigger and self.stop_path:
                atomic(self.stop_path,trigger);self.done=True
                self.events.emit('STOP','连续无动作达到阈值，停止本次仿真并汇总；不声明全建筑搜索完成',sim=sim)
        except (ValueError,TypeError,KeyError):self.events.emit('CONSOLE','状态数据不可解析，等待下一次更新',key='bad_status',interval=15.)


def main():
    rclpy.init();node=ConsoleNode()
    try:
        while rclpy.ok() and not node.done:rclpy.spin_once(node,timeout_sec=.2)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        atomic(node.session_path,node.session.snapshot())
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
