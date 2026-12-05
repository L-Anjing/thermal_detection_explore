"""Bounded ROS adapter for the sensor-only 3D worker. No navigation writes."""
import os
import time
import uuid
import json
import multiprocessing
from pathlib import Path
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from hybrid_world import update


class HybridRuntime:
    def __init__(self,node,cfg):
        from std_msgs.msg import String
        from sensor_msgs.msg import PointCloud2
        from nav_msgs.msg import OccupancyGrid
        from visualization_msgs.msg import MarkerArray
        from geometry_msgs.msg import PoseWithCovarianceStamped
        self.node=node;self.cfg=dict(cfg,world_frame=node.frame);self.stats=dict(state='WAIT_SCAN')
        self.path=str((Path('.runtime/hybrid_world')/uuid.uuid4().hex).resolve())
        self.executor=ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'))
        self.future=None;self.scan=None;self.scans=deque(maxlen=20);self.images=deque(maxlen=4);self.packets=deque(maxlen=64);self.next_display=0.;self.last_camera=None;self.positive_stamp=None
        self.visual=os.environ.get('HEADLESS','false')!='true'
        self.clouds={name:node.create_publisher(PointCloud2,'/thermalnav/hybrid/'+name,1) for name in ('occupancy','thermal')}
        self.maps={name:node.create_publisher(OccupancyGrid,'/thermalnav/hybrid/'+name,1) for name in ('search_evidence','executed_evidence','target_belief')}
        self.markers=node.create_publisher(MarkerArray,'/thermalnav/hybrid/hypotheses',1)
        self.frustum=node.create_publisher(MarkerArray,'/thermalnav/hybrid/frustum',1)
        self.rays=node.create_publisher(MarkerArray,'/thermalnav/hybrid/rays',1)
        self.localization=node.create_publisher(PoseWithCovarianceStamped,'/thermalnav/hybrid/positive_pose',1)
        node.create_subscription(String,'/thermalnav/search/observations',self.packet,10)
        if node.planner.cfg.get('search_belief',{}).get('mock_enabled',False):node.create_subscription(String,'/thermalnav/search/mock_observations',self.packet,10)
        # Standard ROS detections provide localized positives only. Empty arrays
        # carry no execution status and are never interpreted as a negative.
        from vision_msgs.msg import Detection3DArray
        node.create_subscription(Detection3DArray,'/thermalnav/search/detections3d',self.detection3d,10)
        node.create_timer(.1,self.poll)
    def detection3d(self,m):
        detections=[]
        for d in m.detections:
            for result in d.results:
                pose=result.pose.pose.position;cov=np.asarray(result.pose.covariance).reshape(6,6)[:3,:3]
                position=np.array([pose.x,pose.y,pose.z]);frame=m.header.frame_id
                if frame!=self.node.frame:
                    try:
                        from rclpy.time import Time
                        from active_node import rotation
                        tf=self.node.tf.lookup_transform(self.node.frame,frame,Time.from_msg(m.header.stamp));R=rotation(tf.transform.rotation);t=tf.transform.translation
                        position=R@position+[t.x,t.y,t.z];cov=R@cov@R.T;frame=self.node.frame
                    except Exception:
                        detections.append(dict(state='unlocalized_positive',reason='measurement_TF_unavailable'));break
                detections.append(dict(position=position.tolist(),covariance=cov.tolist(),frame_id=frame))
                break
        if detections:self.packets.append(dict(source='real_detector',status='detected',image_stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9,optical_frame=self.cfg.get('optical_frame',self.node.infos[0].header.frame_id if 0 in self.node.infos else ''),detections=detections))
    def packet(self,m):
        try:
            p=json.loads(m.data)
            if p.get('source') not in ('real_detector','mock'):return
            if p['source']=='mock' and not self.node.planner.cfg.get('search_belief',{}).get('mock_enabled',False):return
            if not isinstance(p.get('image_stamp'),(int,float)) or not np.isfinite(p['image_stamp']) or not isinstance(p.get('optical_frame'),str):return
            self.packets.append(p)
        except (ValueError,TypeError):self.stats['packet_error']='invalid detection'
    def image(self,transforms):
        for _,img,origin,R,K,info in transforms:
            if any(abs(v)>1e-12 for v in info.d):self.stats['image_reject']='requires rectified thermal image and CameraInfo';continue
            if img.encoding not in ('mono16','16UC1'):self.stats['image_reject']='requires raw L16';continue
            pixels=np.asarray(self.node.bridge.imgmsg_to_cv2(img,'passthrough'))
            if pixels.dtype!=np.uint16 or pixels.shape!=(info.height,info.width):continue
            camera=(origin,R,K,info.width,info.height);self.last_camera=camera
            stamp=img.header.stamp.sec+img.header.stamp.nanosec*1e-9
            scan=min(self.scans,key=lambda s:abs(s[2]-stamp)) if self.scans else None
            if scan is not None and abs(scan[2]-stamp)>float(self.cfg.get('sync_s',.1)):scan=None
            self.images.append(dict(image=pixels.copy(),stamp=stamp,frame=img.header.frame_id,camera=camera,scan=scan))
    def lidar(self,points,origin,stamp):
        self.scan=(points,origin,stamp);self.scans.append(self.scan)
    def poll(self):
        if self.future is not None:
            if not self.future.done():return
            try:
                result=self.future.result();self.node.grid.hybrid_snapshot=result['ref'];self.stats=dict(state='READY',**result['stats'])
                if result['visual'] is not None:self.publish(result['visual'])
                last=self.stats.get('last_observation',{});measurement=last.get('measurement')
                if self.visual and measurement and self.localization.get_subscription_count() and last.get('image_stamp')!=self.positive_stamp:
                    from geometry_msgs.msg import PoseWithCovarianceStamped
                    m=PoseWithCovarianceStamped();m.header.frame_id=self.node.frame;
                    from rclpy.time import Time
                    m.header.stamp=Time(seconds=last['image_stamp']).to_msg();m.pose.pose.orientation.w=1.
                    m.pose.pose.position.x,m.pose.pose.position.y,m.pose.pose.position.z=map(float,measurement['position'])
                    cov=np.zeros((6,6));cov[:3,:3]=np.asarray(measurement['covariance']).reshape(3,3);m.pose.covariance=cov.ravel().tolist();self.localization.publish(m);self.positive_stamp=last['image_stamp']
            except Exception as e:self.stats=dict(state='ERROR',error=str(e))
            self.future=None
        if self.scan is None and not self.images and not self.packets:return
        display=self.visual and time.monotonic()>=self.next_display and (any(p.get_subscription_count() for p in [*self.clouds.values(),*self.maps.values()]) or self.markers.get_subscription_count() or self.frustum.get_subscription_count() or self.rays.get_subscription_count())
        if display:self.next_display=time.monotonic()+1/max(.01,float(self.cfg.get('display_hz',1)))
        self.future=self.executor.submit(update,self.cfg,self.path,self.scan,list(self.images),list(self.packets),self.node.get_clock().now().nanoseconds*1e-9,display)
        self.scan=None;self.images.clear();self.packets.clear()
    def publish(self,data):
        from std_msgs.msg import Header
        from sensor_msgs.msg import PointField
        from sensor_msgs_py.point_cloud2 import create_cloud
        from visualization_msgs.msg import Marker,MarkerArray
        from geometry_msgs.msg import Point
        header=Header();header.frame_id=self.node.frame;header.stamp=self.node.get_clock().now().to_msg()
        surface=data['surface']
        for name,pub in self.clouds.items():
            if not pub.get_subscription_count():continue
            rows=surface if name=='occupancy' else surface[surface[:,4]>0]
            columns=rows[:,:3] if name=='occupancy' else rows[:,:4]
            fields=[PointField(name=n,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,n in enumerate(('x','y','z') if name=='occupancy' else ('x','y','z','intensity'))]
            pub.publish(create_cloud(header,fields,columns.astype(np.float32).tolist()))
        if any(p.get_subscription_count() for p in self.maps.values()):
            from nav_msgs.msg import OccupancyGrid
            g=self.node.grid;hyp=data['hyp'];xy=np.floor((hyp[:,:2]-g.origin)/g.res).astype(int)
            valid=(xy[:,0]>=0)&(xy[:,0]<g.size)&(xy[:,1]>=0)&(xy[:,1]<g.size);xy=xy[valid];indices=(xy[:,1],xy[:,0])
            count=np.zeros((g.size,g.size));np.add.at(count,indices,1)
            for name,source in [('search_evidence','C'),('executed_evidence','E'),('target_belief','mass')]:
                pub=self.maps[name]
                if not pub.get_subscription_count():continue
                value=np.zeros_like(count);np.add.at(value,indices,data[source][valid])
                if source!='mass':value=1-np.exp(-value/np.maximum(1,count))
                pixels=np.full(count.shape,-1,np.int8);pixels[count>0]=np.rint(1+97*np.clip(value[count>0],0,1)).astype(np.int8)
                m=OccupancyGrid();m.header=header;m.info.resolution=g.res;m.info.width=m.info.height=g.size;m.info.origin.position.x=m.info.origin.position.y=float(g.origin);m.info.origin.position.z=.02;m.info.origin.orientation.w=1.;m.data=pixels.ravel().tolist();pub.publish(m)
        if self.markers.get_subscription_count():
            out=MarkerArray();clear=Marker();clear.action=Marker.DELETEALL;out.markers.append(clear)
            order=np.argsort(data['mass'])[::-1][:int(self.cfg.get('display_max_hypotheses',100))]
            for i in order:
                hyp=data['hyp'][i];m=Marker();m.header=header;m.ns='joint_single_target';m.id=int(i);m.type=Marker.CUBE;m.action=Marker.ADD
                m.pose.position.x,m.pose.position.y,m.pose.position.z=map(float,hyp[:3]);m.pose.orientation.z=float(np.sin(hyp[6]/2));m.pose.orientation.w=float(np.cos(hyp[6]/2));m.scale.x,m.scale.y,m.scale.z=map(float,hyp[3:6]);m.color.r=1.;m.color.g=.35;m.color.b=.05;m.color.a=float(min(.65,.1+data['mass'][i]*20));out.markers.append(m)
            self.markers.publish(out)
        if self.last_camera is not None and self.frustum.get_subscription_count():
            o,R,K,w,h=self.last_camera;corners=[]
            for u,v in ((0,0),(w,0),(w,h),(0,h)):
                p=np.linalg.solve(K,[u,v,1]);corners.append(o+R@p*min(3.,self.cfg.get('range_m',12.)))
            pairs=[(o,p) for p in corners]+[(corners[i],corners[(i+1)%4]) for i in range(4)]
            self.publish_lines(self.frustum,header,pairs,'frustum')
        if self.last_camera is not None and self.rays.get_subscription_count():
            self.publish_lines(self.rays,header,[(self.last_camera[0],h[:3]) for h in data['hyp'][:32]],'hypothesis_center_debug_not_surface_visibility')
    @staticmethod
    def publish_lines(pub,header,pairs,namespace):
        from visualization_msgs.msg import Marker,MarkerArray
        from geometry_msgs.msg import Point
        m=Marker();m.header=header;m.ns=namespace;m.id=0;m.type=Marker.LINE_LIST;m.action=Marker.ADD;m.pose.orientation.w=1.;m.scale.x=.01;m.color.r=1.;m.color.g=.8;m.color.a=.5
        for a,b in pairs:
            for p in (a,b):m.points.append(Point(x=float(p[0]),y=float(p[1]),z=float(p[2])))
        pub.publish(MarkerArray(markers=[m]))
    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)
        import shutil
        shutil.rmtree(self.path,ignore_errors=True)
