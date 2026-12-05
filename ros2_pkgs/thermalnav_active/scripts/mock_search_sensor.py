"""TEST/SIMULATION ONLY. Ground truth ends at this independent sensor boundary.

No planner import and no belief access. Outputs only mock observation events and
noisy detected centroids; truth counts/missed events stay in evaluation telemetry.
"""
from collections import Counter
import math
import xml.etree.ElementTree as ET
import numpy as np
from active_core import ray


class MockSearchSensor:
    def __init__(self,cfg,targets):
        self.cfg=dict(cfg);self.targets=np.asarray(targets,float).reshape(-1,3)
        if not np.isfinite(self.targets).all():raise ValueError('invalid simulated target coordinates')
        self.rng=np.random.default_rng(int(cfg.get('seed',7)));self.stats=Counter();self.last_evaluation={}
        for key,default in [('p_base',.8),('miss_rate',0.),('failure_rate',0.),('drop_rate',0.)]:
            value=float(cfg.get(key,default))
            if not math.isfinite(value) or not 0<=value<=1:raise ValueError('invalid mock '+key)
        for key,default in [('position_noise_m',.2),('max_range_m',7.),('decay_length_m',4.),('target_radius_m',.3),('target_center_height_m',.9)]:
            value=float(cfg.get(key,default))
            if not math.isfinite(value) or value<0 or (key in ('max_range_m','decay_length_m') and value==0):raise ValueError('invalid mock '+key)
        if cfg.get('model','constant') not in ('constant','distance_decay'):raise ValueError('invalid mock model')

    @staticmethod
    def from_world(cfg,path):
        # Static fixtures only. This is simulated sensor input, never robot state.
        targets=[]
        for model in ET.parse(path).getroot().findall('./world/model'):
            if model.get('name','').startswith('person_'):
                xyz=list(map(float,model.findtext('pose','0 0 0 0 0 0').split()))[:3]
                xyz[2]+=float(cfg.get('target_center_height_m',.9));targets.append(xyz)
        return MockSearchSensor(cfg,targets)

    def visible(self,target,grid,origin,R,K,width,height):
        optical=(target-origin)@R;distance=float(np.linalg.norm(target[:2]-origin[:2]))
        if optical[2]<=.1 or not .5<distance<=self.cfg.get('max_range_m',7.):return False
        uv=K@optical;uv=uv[:2]/uv[2]
        if not (0<=uv[0]<width and 0<=uv[1]<height):return False
        start,end=grid.cell(origin),grid.cell(target)
        if not grid.inside(start) or not grid.inside(end):return False
        # A person can occupy its own endpoint column; it must not occlude itself.
        occ=grid.occupancy();margin=float(self.cfg.get('target_radius_m',.3))
        return all(occ[y,x]==0 for x,y in ray(start,end)
                   if np.linalg.norm((grid.origin+(np.array([x,y])+.5)*grid.res)-target[:2])>margin)

    def observe(self,grid,origin,R,K,width,height,stamp,frame):
        packet=dict(source='mock',status='error',image_stamp=float(stamp),optical_frame=frame)
        self.stats['requests']+=1
        self.last_evaluation=dict(image_stamp=stamp,status='error',stats=dict(self.stats))
        if not all(np.isfinite(a).all() for a in (origin,R,K)) or min(K[0,0],K[1,1])<=0:
            self.stats['error']+=1;return packet
        if self.rng.random()<self.cfg.get('drop_rate',0.):
            self.stats['dropped']+=1;self.last_evaluation=dict(image_stamp=stamp,status='dropped',stats=dict(self.stats));return None
        if self.rng.random()<self.cfg.get('failure_rate',0.):
            self.stats['error']+=1;self.last_evaluation=dict(image_stamp=stamp,status='error',stats=dict(self.stats));return packet
        measurements=[];visible=0;missed=0
        for target in self.targets:
            if not self.visible(target,grid,origin,R,K,width,height):continue
            visible+=1;distance=float(np.linalg.norm(target[:2]-origin[:2]))
            pd=self.cfg.get('p_base',.8)
            if self.cfg.get('model','constant')=='distance_decay':pd*=math.exp(-distance/self.cfg.get('decay_length_m',4.))
            pd*=1-self.cfg.get('miss_rate',0.)
            if self.rng.random()<pd:
                sigma=float(self.cfg.get('position_noise_m',.2));measurement=target+self.rng.normal(0.,sigma,3)
                measurements.append(dict(position=measurement.tolist(),covariance=(np.eye(3)*sigma**2).tolist(),frame='odom',localization='synthetic_noisy_centroid'))
            else:missed+=1
        packet.update(status='detected' if measurements else 'valid_no_detection',detections=measurements)
        self.stats[packet['status']]+=1;self.stats['false_negatives']+=missed
        self.last_evaluation=dict(image_stamp=stamp,visible_truth_count=visible,missed=missed,status=packet['status'],stats=dict(self.stats))
        return packet


class SensorMap:
    """Only received measured occupancy; no access to robot probability layers."""
    def __init__(self,message):
        self.res=message.info.resolution;self.size=message.info.width;self.origin=message.info.origin.position.x
        if message.header.frame_id!='odom' or message.info.height!=self.size or self.res<=0:
            raise ValueError('mock sensor needs aligned square odom BEV')
        if abs(self.origin-message.info.origin.position.y)>1e-6:raise ValueError('BEV origin mismatch')
        self.data=np.asarray(message.data,np.int8).reshape(self.size,self.size).copy()
        self.stamp=message.header.stamp.sec+message.header.stamp.nanosec*1e-9
    def occupancy(self):return self.data
    def cell(self,p):return tuple(np.floor((np.asarray(p[:2])-self.origin)/self.res).astype(int))
    def inside(self,c):return 0<=c[0]<self.size and 0<=c[1]<self.size


class MockSensorAdapter:
    """Runs inside the EXISTING thermal detector process, simulation only.

    Requests carry image identity only; this process resolves its own image-time
    camera TF. Result packets use the pre-existing independent mock output topic.
    """
    def __init__(self,node,config_path,world_path,log_path):
        import yaml
        from collections import OrderedDict
        from nav_msgs.msg import OccupancyGrid
        from std_msgs.msg import String
        from rclpy.qos import QoSProfile,DurabilityPolicy
        if not node.get_parameter('use_sim_time').value:raise ValueError('mock sensor requires simulation time')
        with open(config_path) as stream:self.sensor=MockSearchSensor.from_world(yaml.safe_load(stream),world_path)
        self.node=node;self.queue=OrderedDict();self.seen=OrderedDict();self.grid=None;self.log_path=log_path
        self.output=node.create_publisher(String,'/thermalnav/search/mock_observations',10)
        self.subs=[node.create_subscription(String,'/thermalnav/search/mock_requests',self.request,10),
                   node.create_subscription(OccupancyGrid,'/thermalnav/bev',self.map, QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))]
        self.timer=node.create_timer(.05,self.process)
    def map(self,message):
        try:self.grid=SensorMap(message)
        except ValueError:self.grid=None
    def request(self,message):
        import json
        try:
            request=json.loads(message.data);key=(float(request['image_stamp']),str(request['optical_frame']))
            if key not in self.seen:self.queue[key]=request
            while len(self.queue)>16:self.queue.popitem(last=False)
        except (ValueError,TypeError,KeyError):return
    def process(self):
        import json
        from std_msgs.msg import String
        from thermal_observation import thermal_display
        from active_node import stamp
        now=self.node.get_clock().now().nanoseconds*1e-9
        for key in list(self.queue):
            ts,frame=key
            if not 0<=now-ts<=1.:
                self.queue.pop(key);continue
            image=next((m for m in self.node.images if abs(stamp(m)-ts)<1e-6 and m.header.frame_id==frame),None)
            info=next((m for m in self.node.infos if abs(stamp(m)-ts)<.05 and m.header.frame_id==frame),None)
            if image is None or info is None:continue
            self.queue.pop(key);self.seen[key]=True
            while len(self.seen)>64:self.seen.popitem(last=False)
            try:
                thermal_display(self.node.bridge.imgmsg_to_cv2(image,'passthrough'),image.encoding,self.node.cfg)
                origin,R=self.node.extrinsic('odom',frame,image.header.stamp)
                if self.grid is None or abs(ts-self.grid.stamp)>1.5:raise ValueError('no recent sensor occupancy')
                packet=self.sensor.observe(self.grid,origin,R,np.array(info.k).reshape(3,3),info.width,info.height,ts,frame)
            except Exception as error:
                packet=dict(source='mock',status='error',image_stamp=ts,optical_frame=frame)
                self.sensor.stats['adapter_error']+=1
                self.sensor.last_evaluation=dict(image_stamp=ts,status='error',reason=str(error),stats=dict(self.sensor.stats))
            if packet is not None:
                msg=String();msg.data=json.dumps(packet);self.output.publish(msg)
            # Evaluation-only file, never subscribed to or packed by the planner.
            if self.log_path:
                with open(self.log_path,'a') as stream:stream.write(json.dumps(self.sensor.last_evaluation)+'\n')
