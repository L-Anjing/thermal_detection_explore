#!/usr/bin/env python3
"""Native thermal image -> Kelvin, pseudocolor, timestamped 2D candidates.

Independent of exploration, cmd_vel, BEV and ground truth. Candidate boxes do
not claim confirmed humans or map positions; hot non-human objects can trigger.
"""
import copy,json
from collections import deque
import cv2,numpy as np,yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,CameraInfo
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray,Detection2D,ObjectHypothesisWithPose
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory
from thermal_core import detect_hot_regions,thermal_color,thermal_gray


def stamp(m):return m.header.stamp.sec+m.header.stamp.nanosec*1e-9


class ThermalNode(Node):
    def __init__(self):
        super().__init__('thermalnav_thermal')
        config=self.declare_parameter('config',get_package_share_directory('thermalnav_active')+'/config/thermal.yaml').value
        with open(config) as f:self.cfg=yaml.safe_load(f)
        camera=self.declare_parameter('camera_topic','/robot0/thermal').value.rstrip('/')
        output=self.declare_parameter('output_topic','/thermalnav/thermal').value.rstrip('/')
        self.bridge=CvBridge();self.images=deque(maxlen=4);self.infos=deque(maxlen=4);self.last_stamp=-1.;self.frames=0
        self.image_sub=self.create_subscription(Image,self.declare_parameter('image_topic',camera+'/image_raw').value,self.on_image,qos_profile_sensor_data)
        self.info_sub=self.create_subscription(CameraInfo,self.declare_parameter('info_topic',camera+'/camera_info').value,self.on_info,qos_profile_sensor_data)
        self.temperature=self.create_publisher(Image,camera+'/temperature_kelvin',qos_profile_sensor_data)
        self.color=self.create_publisher(Image,camera+'/color',qos_profile_sensor_data)
        self.gray=self.create_publisher(Image,camera+'/gray',qos_profile_sensor_data)
        self.overlay=self.create_publisher(Image,output+'/detections_image',qos_profile_sensor_data)
        self.mask=self.create_publisher(Image,output+'/hot_mask',qos_profile_sensor_data)
        self.boxes=self.create_publisher(Detection2DArray,output+'/detections',10)
        self.status=self.create_publisher(String,output+'/status',10)

    def on_image(self,msg):self.images.append(msg);self.process()
    def on_info(self,msg):self.infos.append(msg);self.process()

    def process(self):
        for msg in list(self.images):
            if stamp(msg)<=self.last_stamp:continue
            info=next((i for i in reversed(self.infos) if abs(stamp(i)-stamp(msg))<=.05 and i.header.frame_id==msg.header.frame_id and (i.width,i.height)==(msg.width,msg.height) and i.k[0]>0.),None)
            if info is None:continue
            try:
                if msg.encoding not in ('mono16','16UC1'):raise ValueError('native L16 temperature counts required: '+msg.encoding)
                raw=self.bridge.imgmsg_to_cv2(msg,'passthrough')
                kelvin=raw.astype(np.float32)*self.cfg['kelvin_per_count']
                detections,mask=detect_hot_regions(kelvin,self.cfg['threshold_kelvin'],self.cfg['min_area'],self.cfg['min_height'])
                low=self.cfg.get('display_low_kelvin',289.15);high=self.cfg.get('display_high_kelvin',311.15)
                gray=thermal_gray(kelvin,low,high);color=thermal_color(kelvin,low,high)
                overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR) if self.cfg.get('display_mode','white_hot')=='white_hot' else color.copy()
                boxes=Detection2DArray();boxes.header=copy.deepcopy(msg.header)
                for index,d in enumerate(detections):
                    box=Detection2D();box.header=copy.deepcopy(msg.header);box.id=f'{msg.header.stamp.sec}.{msg.header.stamp.nanosec}:{index}'
                    box.bbox.center.position.x=float(d['x']+d['width']/2);box.bbox.center.position.y=float(d['y']+d['height']/2)
                    box.bbox.size_x=float(d['width']);box.bbox.size_y=float(d['height'])
                    hypothesis=ObjectHypothesisWithPose();hypothesis.hypothesis.class_id='hot_person_candidate';hypothesis.hypothesis.score=d['score'];box.results=[hypothesis];boxes.detections.append(box)
                    x,y,w,h=d['x'],d['y'],d['width'],d['height'];cv2.rectangle(overlay,(x,y),(x+w,y+h),(60,255,80),1)
                    cv2.putText(overlay,f"hot {d['mean_kelvin']-273.15:.1f}C",(x,max(10,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.35,(60,255,80),1)
                for pub,array,encoding in ((self.temperature,kelvin,'32FC1'),(self.color,color,'bgr8'),(self.gray,gray,'mono8'),(self.overlay,overlay,'bgr8'),(self.mask,mask,'mono8')):
                    image=self.bridge.cv2_to_imgmsg(array,encoding);image.header=copy.deepcopy(msg.header);pub.publish(image)
                self.boxes.publish(boxes);self.last_stamp=stamp(msg);self.frames+=1
                status=String();status.data=json.dumps(dict(source='gazebo_native_thermal',frames=self.frames,stamp=self.last_stamp,frame=msg.header.frame_id,info_stamp_delta=abs(stamp(info)-stamp(msg)),kelvin_per_count=self.cfg['kelvin_per_count'],min_kelvin=float(np.min(kelvin)),max_kelvin=float(np.max(kelvin)),candidates=detections));self.status.publish(status)
            except Exception as error:self.get_logger().error(str(error))
        self.images=deque((m for m in self.images if stamp(m)>self.last_stamp),maxlen=4)


def main():
    rclpy.init();node=ThermalNode()
    try:rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':main()
