#!/usr/bin/env python3
"""Single native thermal + capture-time 3-D LiDAR TF -> existing TargetMemory."""
import json,math,os
from collections import deque
import numpy as np,yaml,rclpy,cv2
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy
from sensor_msgs.msg import Image,CameraInfo,PointCloud2
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray
from tf2_ros import Buffer,TransformListener
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory
from active_node import stamp,rotation,cloud_points
from lidar_target import localize
from target_memory import TargetMemory
from target_markers import TargetMarkers
from thermal_core import thermal_gray
class ThermalLidarNode(Node):
    def __init__(self):
        super().__init__('thermalnav_thermal_lidar');p=lambda n,d:self.declare_parameter(n,d).value
        with open(p('robot_config','')) as f:self.robot=yaml.safe_load(f)
        with open(p('thermal_config',get_package_share_directory('thermalnav_active')+'/config/thermal.yaml')) as f:self.cfg=yaml.safe_load(f)
        with open(p('target_config',get_package_share_directory('thermalnav_active')+'/config/target_aware.yaml')) as f:self.cfg.update(yaml.safe_load(f))
        self.cfg.update(self.robot['target_localization']);self.cfg['max_range']=self.robot['lidar']['max_range'];self.memory=TargetMemory(self.cfg);self.marker_builder=TargetMarkers();self.bridge=CvBridge();self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.synthetic=os.environ.get('THERMALNAV_SIMULATOR','gazebo')=='external'
        mock_config=p('mock_search_sensor_config','')
        self.scans=deque(maxlen=8);self.images=deque(maxlen=12 if mock_config else 4);self.infos=deque(maxlen=5);self.last=-1.;self.rejected=0;self.log=p('target_log','')
        t=self.robot['thermal_camera'];l=self.robot['lidar']
        self.create_subscription(Image,t['image_topic'],self.images.append,qos_profile_sensor_data);self.create_subscription(CameraInfo,t['camera_info_topic'],self.infos.append,qos_profile_sensor_data);self.create_subscription(PointCloud2,l['topic'],self.scans.append,qos_profile_sensor_data)
        self.overlay=self.create_publisher(Image,'/thermalnav/thermal/tracks_image',qos_profile_sensor_data)
        self.targets=self.create_publisher(String,'/thermalnav/thermal/targets',10);self.observations=self.create_publisher(String,'/thermalnav/thermal/target_observations',10);self.markers=self.create_publisher(MarkerArray,'/thermalnav/thermal/target_markers',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL));self.create_timer(.1,self.process)
        if mock_config:
            from mock_search_sensor import MockSensorAdapter
            self.mock_search=MockSensorAdapter(self,mock_config,p('mock_world_file',''),p('mock_sensor_log',''))

    def extrinsic(self,target,source,ts):
        tf=self.tf.lookup_transform(target,source,Time.from_msg(ts));p=tf.transform.translation;return np.array([p.x,p.y,p.z]),rotation(tf.transform.rotation)
    def process(self):
        if not self.images or not self.scans:return
        for img in reversed(self.images):
            if stamp(img)-self.last<self.cfg.get('target_processing_interval_s',.5):continue
            info=next((i for i in reversed(self.infos) if i.header.frame_id==img.header.frame_id and abs(stamp(i)-stamp(img))<.05),None)
            if info is None:continue
            scan=min(self.scans,key=lambda s:abs(stamp(s)-stamp(img)));delta=abs(stamp(scan)-stamp(img))
            try:
                origin,R=self.extrinsic('odom',img.header.frame_id,img.header.stamp);offset,body_R=self.extrinsic(self.robot['robot']['base_frame'],img.header.frame_id,img.header.stamp)
                points=np.empty((0,3))
                if delta<=self.cfg['max_time_difference']:
                    lp,lr=self.extrinsic('odom',scan.header.frame_id,scan.header.stamp);raw=cloud_points(scan);raw=raw[np.isfinite(raw).all(axis=1)];world=raw@lr.T+lp
                    # Heights are relative to the odometry floor, never a wall range or GT target.
                    floor=self.robot['robot'].get('navigation_floor_height',-self.robot['robot']['base_height']);world=world[(world[:,2]>floor+self.cfg['min_target_height'])&(world[:,2]<floor+self.cfg['max_target_height'])]
                    points=(world-origin)@R
                if img.encoding not in ('mono16','16UC1') or info.width!=img.width or info.height!=img.height:raise ValueError('Invalid radiometric image/calibration')
                raw=self.bridge.imgmsg_to_cv2(img,'passthrough').astype(np.float32);K=np.array(info.k).reshape(3,3)
                # Synthetic external counts are not a radiometric thermometer.
                # Retain camera metadata/overlay; only the independent standard
                # detector can supply search evidence in this mode.
                kelvin=raw if self.synthetic else raw*self.cfg['kelvin_per_count']
                observations=[] if self.synthetic else localize(kelvin,points,K,info.d,self.cfg)
                self.last=stamp(img);self.memory.update(observations,origin,R,self.last);packet=self.memory.snapshot(self.last)
                C=R@body_R.T;yaw=math.atan2(C[1,0],C[0,0]);c,s=math.cos(yaw),math.sin(yaw);heading=np.array([[c,-s,0],[s,c,0],[0,0,1]])
                packet['camera']=dict(modality='thermal_monocular_lidar',localization_method='lidar_projection',offset=offset.tolist(),rotation=body_R.tolist(),tilt=(heading.T@C).tolist(),K=K.tolist(),distortion=list(info.d),width=info.width,height=info.height,optical_frame=img.header.frame_id,stamp=self.last)
                for track in packet['targets']:
                    track['localization_state']='BEARING_ONLY' if track['position'] is None else ('CONFIRMED' if track['state']=='localized_candidate' else 'POSITION_ESTIMATED')
                    track['localization_method']='lidar_projection'
                msg=String();msg.data=json.dumps(packet);self.targets.publish(msg)
                record=dict(stamp=self.last,scan_stamp=stamp(scan),time_delta=delta,frame='odom',camera_origin=origin.tolist(),camera_rotation=R.tolist(),observations=observations,targets=packet['targets'],source='external_synthetic_l16_camera_metadata_only' if self.synthetic else 'native_monocular_thermal_lidar',human_semantics_confirmed=False,detector_executed=not self.synthetic)
                msg=String();msg.data=json.dumps(record);self.observations.publish(msg)
                if self.log:
                    with open(self.log,'a') as f:f.write(msg.data+'\n')
                self.markers.publish(self.marker_builder.build(packet['targets'],self.last,img.header.stamp))
                if self.overlay.get_subscription_count():
                    overlay=cv2.cvtColor(thermal_gray(kelvin,0.,65535.) if self.synthetic else thermal_gray(kelvin,self.cfg['display_low_kelvin'],self.cfg['display_high_kelvin']),cv2.COLOR_GRAY2BGR)
                    for track in packet['targets']:
                        box=track.get('last_evidence',{}).get('bbox')
                        if not box or len(box)!=4 or abs(track.get('last_seen',-1.)-self.last)>.001:continue
                        if not np.isfinite(box).all():continue
                        x,y,w,h=map(int,box);x0,y0=max(0,x),max(0,y);x1,y1=min(img.width-1,x+w),min(img.height-1,y+h)
                        if x1<=x0 or y1<=y0:continue
                        cv2.rectangle(overlay,(x0,y0),(x1,y1),(0,220,255),1)
                        cv2.putText(overlay,track['target_id'],(x0,max(10,y0-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,220,255),1)
                    display=self.bridge.cv2_to_imgmsg(overlay,'bgr8');display.header=img.header;self.overlay.publish(display)
                break
            except Exception as e:
                self.rejected+=1
                if self.rejected%50==1:self.get_logger().warning('Waiting/rejected mono LiDAR TF: '+str(e))

def main():
    rclpy.init();n=ThermalLidarNode()
    try:rclpy.spin(n)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
