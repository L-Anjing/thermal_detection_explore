#!/usr/bin/env python3
"""Simulation-only velocity adapter, rejects lateral commands; deadman + contact stop."""
import yaml,rclpy,math
from rclpy.node import Node
from geometry_msgs.msg import Twist
from ros_gz_interfaces.msg import Contacts
class Adapter(Node):
    def __init__(self):
        super().__init__('scout_command')
        with open(self.declare_parameter('config','').value) as f:self.cfg=yaml.safe_load(f)['robot']
        self.pub=self.create_publisher(Twist,'/sim/cmd_vel',10);self.last=-1.;self.command=Twist();self.contact_until=-1.
        self.create_subscription(Twist,self.cfg['cmd_topic'],self.on_cmd,10)
        self.create_subscription(Contacts,'/sim/chassis_contacts',self.on_contact,10)
        self.create_timer(.05,self.tick)
    def now(self):return self.get_clock().now().nanoseconds*1e-9
    def on_contact(self,m):
        if m.contacts:self.contact_until=self.now()+.5
    def on_cmd(self,m):
        self.last=self.now();self.command=Twist()
        if not all(math.isfinite(v) for v in (m.linear.x,m.linear.y,m.angular.z)) or abs(m.linear.y)>1e-6:
            self.get_logger().error('Rejected non-differential/nonfinite velocity');return
        self.command.linear.x=max(0.,min(self.cfg['max_linear_velocity'],m.linear.x));self.command.angular.z=max(-self.cfg['max_angular_velocity'],min(self.cfg['max_angular_velocity'],m.angular.z))
    def tick(self):self.pub.publish(self.command if 0<=self.now()-self.last<.35 and self.now()>self.contact_until else Twist())
def main():
    rclpy.init();n=Adapter()
    try:rclpy.spin(n)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:n.pub.publish(Twist());n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
