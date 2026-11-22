#!/usr/bin/env python3
"""Validate synchronized native thermal stereo and publish a display preview.

Raw images, CameraInfo and TF remain the calibrated inputs. The concatenated
preview is display-only: it is neither a rectified camera nor a depth image.
"""
import copy
import json
import math
from collections import deque

import cv2
import message_filters
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray
from tf2_ros import Buffer, TransformListener
from thermal_core import thermal_gray
from stereo_target import StereoTargetLocalizer
from target_memory import TargetMemory
from target_markers import TargetMarkers
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()


def stamp(message):
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def validate_pair(left, right, left_info, right_info, slop):
    if max(map(stamp, (left, right, left_info, right_info))) - min(map(stamp, (left, right, left_info, right_info))) > slop:
        raise ValueError('thermal stereo timestamps exceed synchronization tolerance')
    if not left.header.frame_id or left.header.frame_id == right.header.frame_id:
        raise ValueError('thermal stereo needs distinct optical frames')
    if (left.width, left.height) != (right.width, right.height):
        raise ValueError('thermal stereo image sizes differ')
    for image, info in ((left, left_info), (right, right_info)):
        if image.encoding not in ('mono16', '16UC1'):
            raise ValueError('native L16 temperature counts required')
        if info.header.frame_id != image.header.frame_id or (image.width, image.height) != (info.width, info.height):
            raise ValueError('thermal CameraInfo frame/size mismatch')
        if not all(math.isfinite(v) for v in info.k) or min(info.k[0], info.k[4]) <= 0:
            raise ValueError('invalid thermal camera intrinsics')


class ThermalStereoNode(Node):
    def __init__(self):
        super().__init__('thermalnav_thermal_stereo')
        config = self.declare_parameter('config', get_package_share_directory('thermalnav_active') + '/config/thermal.yaml').value
        with open(config) as source:
            self.cfg = yaml.safe_load(source)
        target_config = self.declare_parameter('target_config', get_package_share_directory('thermalnav_active') + '/config/target_aware.yaml').value
        with open(target_config) as source:
            self.cfg.update(yaml.safe_load(source))
        self.localizer = StereoTargetLocalizer(self.cfg)
        self.memory = TargetMemory(self.cfg)
        self.marker_builder = TargetMarkers()
        self.target_markers = self.create_publisher(MarkerArray, '/thermalnav/thermal/target_markers',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.marker_timer = self.create_timer(1., self.publish_target_markers)
        self.target_stamp = -1.
        self.targets = self.create_publisher(String, '/thermalnav/thermal/targets', 10)
        self.evidence = self.create_publisher(String, '/thermalnav/thermal/target_observations', 10)
        self.target_log = self.declare_parameter('target_log', '').value
        self.localization_rejections = 0
        self.pending_targets = deque(maxlen=8)
        self.target_timer = self.create_timer(.1,self.process_pending_targets)
        self.slop = .03
        self.bridge = CvBridge()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.frames = 0
        self.rejected = 0
        self.last_stamp = -1.
        self.preview = self.create_publisher(Image, '/thermalnav/thermal/stereo/preview', qos_profile_sensor_data)
        self.status = self.create_publisher(String, '/thermalnav/thermal/stereo/status', 10)
        self.subscribers = [message_filters.Subscriber(self, kind, topic, qos_profile=qos_profile_sensor_data)
                            for side in ('left', 'right')
                            for kind, topic in ((Image, f'/robot0/thermal/{side}/image_raw'),
                                                (CameraInfo, f'/robot0/thermal/{side}/camera_info'))]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subscribers, 10, self.slop)
        self.sync.registerCallback(self.on_pair)

    def on_pair(self, left, left_info, right, right_info):
        try:
            validate_pair(left, right, left_info, right_info, self.slop)
            tf = self.tf.lookup_transform(left.header.frame_id, right.header.frame_id, Time.from_msg(left.header.stamp))
            t = tf.transform.translation
            baseline = math.sqrt(t.x*t.x + t.y*t.y + t.z*t.z)
            if not math.isfinite(baseline) or abs(baseline - self.cfg['stereo_baseline']) > .001:
                raise ValueError('thermal stereo TF baseline disagrees with configuration')
            images = [self.bridge.imgmsg_to_cv2(m, 'passthrough').astype(np.float32) * self.cfg['kelvin_per_count'] for m in (left, right)]
            grays = [thermal_gray(k, self.cfg.get('display_low_kelvin', 289.15), self.cfg.get('display_high_kelvin', 311.15)) for k in images]
            display = np.concatenate(grays, axis=1)
            for x, label in ((4, 'thermal left'), (left.width+4, 'thermal right')):
                cv2.putText(display, label, (x, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, 255, 1)
            preview = self.bridge.cv2_to_imgmsg(display, 'mono8')
            preview.header = copy.deepcopy(left.header)
            self.preview.publish(preview)
            self.frames += 1
            self.last_stamp = stamp(left)
            status = String()
            status.data = json.dumps(dict(source='gazebo_native_thermal_stereo', state='READY', pairs=self.frames,
                rejected=self.rejected, left_stamp=stamp(left), right_stamp=stamp(right),
                stamp_delta=abs(stamp(left)-stamp(right)), left_frame=left.header.frame_id,
                right_frame=right.header.frame_id, baseline_m=baseline,
                right_origin_in_left_optical=[t.x, t.y, t.z],
                width=left.width, height=left.height, preview_only=True, depth_available=False))
            self.status.publish(status)
            if stamp(left)-self.target_stamp >= self.cfg.get('target_processing_interval_s', .5):
                self.pending_targets.append((left,right,left_info,right_info))
        except Exception as error:
            self.rejected += 1
            status = String()
            status.data = json.dumps(dict(source='gazebo_native_thermal_stereo', state='WAIT_VALID_PAIR',
                                          pairs=self.frames, rejected=self.rejected, reason=str(error)))
            self.status.publish(status)

    def process_pending_targets(self):
        # FAST-LIO TF can arrive after camera messages. Wait for the exact
        # capture-time transforms instead of extrapolating or using latest TF.
        for pair in reversed(self.pending_targets):
            left,right,*_=pair
            if stamp(left)-self.target_stamp < self.cfg.get('target_processing_interval_s',.5):continue
            if not all(self.tf.can_transform('odom',m.header.frame_id,Time.from_msg(m.header.stamp)) for m in (left,right)):continue
            if not self.tf.can_transform('robot0/base',left.header.frame_id,Time.from_msg(left.header.stamp)):continue
            self.localize(*pair)
            break
        self.pending_targets=deque((p for p in self.pending_targets if stamp(p[0])>self.target_stamp),maxlen=8)

    def publish_target_markers(self):
        now = self.get_clock().now()
        markers = self.marker_builder.build(list(self.memory.tracks.values()), now.nanoseconds*1e-9, now.to_msg(),
            reliable_sigma=self.cfg.get('target_reliable_sigma_m', .8),
            fresh_seconds=self.cfg.get('target_max_age_seconds', 60.))
        self.target_markers.publish(markers)

    def localize(self, left, right, left_info, right_info):
        # Missing image-time odometry/TF never manufactures an odom target.
        try:
            world = self.tf.lookup_transform('odom', left.header.frame_id, Time.from_msg(left.header.stamp))
            right_world = self.tf.lookup_transform('odom', right.header.frame_id, Time.from_msg(right.header.stamp))
            body = self.tf.lookup_transform('robot0/base', left.header.frame_id, Time.from_msg(left.header.stamp))
            def extrinsics(transform):
                p=transform.transform.translation
                return np.array([p.x,p.y,p.z]),rotation(transform.transform.rotation)
            origin,R=extrinsics(world);right_origin,right_R=extrinsics(right_world)
            offset,body_R=extrinsics(body)
            world_body_R=R@body_R.T
            body_yaw=math.atan2(world_body_R[1,0],world_body_R[0,0])
            c,s=math.cos(body_yaw),math.sin(body_yaw)
            heading=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            raw=[self.bridge.imgmsg_to_cv2(m,'passthrough').astype(np.float32)*self.cfg['kelvin_per_count'] for m in (left,right)]
            K1=np.array(left_info.k).reshape(3,3);K2=np.array(right_info.k).reshape(3,3)
            if left_info.distortion_model not in ('','plumb_bob','rational_polynomial') or right_info.distortion_model not in ('','plumb_bob','rational_polynomial'):
                raise ValueError('unsupported thermal distortion model')
            # Use the two image-time camera poses, including motion across small capture skew.
            observations=self.localizer.process(*raw,K1,np.array(left_info.d),K2,np.array(right_info.d),right_R.T@R,right_R.T@(origin-right_origin))
            self.target_stamp=stamp(left)
            updated=self.memory.update(observations,origin,R,self.target_stamp)
            packet=self.memory.snapshot(self.target_stamp)
            baseline_tf=self.tf.lookup_transform(left.header.frame_id,right.header.frame_id,Time.from_msg(left.header.stamp))
            t=baseline_tf.transform.translation
            packet['camera']=dict(offset=offset.tolist(),rotation=body_R.tolist(),K=K1.tolist(),
                width=left.width,height=left.height,baseline_m=math.sqrt(t.x*t.x+t.y*t.y+t.z*t.z),
                optical_frame=left.header.frame_id,stamp=self.target_stamp,tilt=(heading.T@world_body_R).tolist(),
                distortion=list(left_info.d))
            right_body=self.tf.lookup_transform('robot0/base',right.header.frame_id,Time.from_msg(right.header.stamp))
            right_offset,right_body_R=extrinsics(right_body)
            packet['camera']['right']=dict(offset=right_offset.tolist(),rotation=right_body_R.tolist(),K=K2.tolist(),
                distortion=list(right_info.d),width=right.width,height=right.height,tilt=(heading.T@world_body_R).tolist(),
                optical_frame=right.header.frame_id,baseline_m=packet['camera']['baseline_m'])
            msg=String();msg.data=json.dumps(packet);self.targets.publish(msg)
            self.publish_target_markers()
            record=dict(stamp=self.target_stamp,frame='odom',updated_target_ids=updated,
                observations=observations,camera_origin=origin.tolist(),camera_rotation=R.tolist(),
                targets=packet['targets'],localization_rejections=self.localization_rejections)
            out=String();out.data=json.dumps(record);self.evidence.publish(out)
            if self.target_log:
                with open(self.target_log,'a') as stream:stream.write(out.data+'\n')
        except Exception as error:
            self.localization_rejections+=1
            if self.localization_rejections==1 or self.localization_rejections%100==0:
                self.get_logger().warning('thermal target localization waiting/rejected: '+str(error))


def main():
    rclpy.init()
    node = ThermalStereoNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
