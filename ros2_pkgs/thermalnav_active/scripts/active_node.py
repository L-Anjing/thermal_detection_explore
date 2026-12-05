#!/usr/bin/env python3
"""ROS boundary for DiffDrive NBV and frame-evidenced observation, without GT input."""
import json
import math
import time
import yaml
from pathlib import Path as FilePath
from collections import deque
from array import array as ByteArray
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.time import Time
from rclpy.clock import Clock,ClockType
from motion_timing import valid_camera_input,motion_camera_stamp,control_dt
from rclpy.duration import Duration
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, Imu
from nav_msgs.msg import Odometry, OccupancyGrid, Path
from geometry_msgs.msg import Twist, TwistStamped, PoseStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener
from active_visualization import ActiveVisualization
from navigation_control import ForwardTracker
from execution_observer import PoseStability,execution_time
from active_core import Grid, Viewpoint, astar, line_safe, wrap
from nbv_planner import NBVPlanner
from target_aware import TargetAwareNBV
from thermal_observation import thermal_display,heading_view
from runtime_evidence import decision_stage
from footprint_diagnostics import FootprintRecorder
from exploration_memory import ObservationBarrier
from runtime_evidence import measured_visibility,footprint_window,scan_idle_budget,waypoint_skippable
from ament_index_python.packages import get_package_share_directory


def stamp(m):
    return m.header.stamp.sec+m.header.stamp.nanosec*1e-9


def rotation(q):
    x,y,z,w=q.x,q.y,q.z,q.w
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def cloud_points(m):
    # Honor field offsets, row padding and endianness, not a packed XYZ guess.
    offsets={f.name:f.offset for f in m.fields};types={f.name:f.datatype for f in m.fields}
    if not all(types.get(k)==7 for k in ('x','y','z')):raise ValueError('XYZ float32 fields required')
    endian='>' if m.is_bigendian else '<'
    arrays=[np.ndarray((m.height,m.width),dtype=endian+'f4',buffer=m.data,offset=offsets[k],strides=(m.row_step,m.point_step)).ravel() for k in ('x','y','z')]
    return np.stack(arrays,axis=1)


class ActiveNode(Node):
    def __init__(self):
        super().__init__('thermalnav_active')
        param=lambda name,default:self.declare_parameter(name,default).value
        self.monocular=param('observation_modality','thermal_monocular_lidar')=='thermal_monocular_lidar'
        self.lidar_frame=param('lidar_frame','lidar_link')
        self.policy=param('exploration_policy','exploration')
        if self.policy=='intent_nav_nbv':self.policy='exploration'
        if self.policy!='exploration':raise ValueError('Only the exploration mainline is maintained')
        if param('mapping_backend','lidar_lio')!='lidar_lio':raise ValueError('active stage requires lidar_lio; legacy depth remains in thermalnav')
        self.coverage_enabled=param('enable_coverage',True)
        self.transit_observations=param('transit_observations',True)
        self.transit_pairs=0;self.transit_new_cells=0
        self.yaw_integral=0.
        self.max_speed=param('max_speed',.35);self.max_yaw_rate=param('max_yaw_rate',.4)
        self.execution_clock=param('execution_clock','wall')
        execution_time(self.execution_clock,0.,0.)
        self.look_stability=PoseStability();self.execution_trace_last=-1.;self.execution_trace_phase=None
        self.tracker=ForwardTracker(self.max_speed,self.max_yaw_rate)
        self.rotation_radius=max(param('rotation_radius',.40),param('footprint_radius',.38))
        self.blocked_since=None;self.recovery_cell=None;self.recovery_attempts=0
        self.look_started_stamp=-1.;self.goal_observation_stamp=-1.
        self.odometry_source=param('odometry_source','gazebo_wheel_encoder');self.enabled=param('autostart',False);self.autonomous=self.enabled;self.radius=self.get_parameter('footprint_radius').value
        self.ground_method=param('ground_segmentation.method','height_threshold')
        self.grid=Grid(resolution=param('resolution',.2),size=param('map_size_cells',520),floor=param('floor_height',-.33),ground_method=self.ground_method)
        self.mapping_max_range=param('mapping_max_range',10.);self.body=param('body_frame','base_link');self.frame='odom'
        self.pending_scans=deque(maxlen=8);self.imus=deque(maxlen=2000);self.up_samples=[]
        self.tf=Buffer(cache_time=Duration(seconds=20.));self.listener=TransformListener(self.tf,self)
        self.bridge=CvBridge();self.planner=None
        with open(param('thermal_config_file',get_package_share_directory('thermalnav_active')+'/config/thermal.yaml')) as source:self.thermal_cfg=yaml.safe_load(source)
        self.thermal_projection={}
        self.nbv_action_log=''
        config=param('nbv_config_file',get_package_share_directory('thermalnav_active')+'/config/nbv.yaml')
        with open(config) as f:cfg=yaml.safe_load(f)
        cfg['hierarchical_enabled']=True
        cfg['transit_observations']=self.transit_observations
        cfg['room_footprint_radius_m']=self.radius
        self.nbv_mode=param('nbv_mode','target_aware')
        if self.nbv_mode!='target_aware':raise ValueError('Only target_aware is maintained; use its reference scoring configurations for Frontier ablations')
        with open(param('target_config_file',get_package_share_directory('thermalnav_active')+'/config/target_aware.yaml')) as source:cfg.update(yaml.safe_load(source))
        self.planner=TargetAwareNBV(cfg,clock=lambda:self.get_clock().now().nanoseconds*1e-9,speed=self.max_speed,yaw_rate=self.max_yaw_rate,rotation_radius=self.rotation_radius)
        self.search_belief=None;self.search_belief_error=''
        search_cfg=cfg.get('search_belief',{})
        if search_cfg.get('enabled',False):
            from search_belief import SearchBeliefMap
            self.search_belief=SearchBeliefMap(search_cfg)
            if search_cfg.get('mock_enabled',False) and not self.get_parameter('use_sim_time').value:
                raise ValueError('Mock search observations require use_sim_time=true')
        if cfg.get('detection_shadow',{}).get('enabled',False):
            if self.search_belief is None or cfg.get('nbv_backend')!='cpp':
                raise ValueError('detection shadow requires Search Belief and existing C++ NBV')
            if not cfg['detection_shadow'].get('shadow_mode',True):raise ValueError('shadow ranking only')
        self.search_detection_pending=deque(maxlen=64)
        self.search_mock_requests=None
        self.async_nbv=None
        if cfg.get('nbv_async',False):
            from async_nbv import AsyncNBV
            self.async_nbv=AsyncNBV()
        self.nbv_prefetch=None
        if cfg.get('nbv_prefetch_enabled',False):
            if self.async_nbv is None:raise ValueError('NBV prefetch requires nbv_async=true')
            from nbv_prefetch import NextNBVPrefetch
            self.nbv_prefetch=NextNBVPrefetch(cfg,self.async_nbv)
        if cfg.get('region_by_region_enabled',False):
            self.region_memory_timer=self.create_timer(1.,lambda:self.timed('regions',self.refresh_region_memory))
        self.smooth_navigation=bool(cfg.get('smooth_navigation_enabled',False))
        if self.smooth_navigation:
            from path_navigation import LookaheadTracker
            self.tracker=LookaheadTracker(cfg,self.max_speed,self.max_yaw_rate)
        self.observation_barrier=ObservationBarrier(cfg.get('planning_map_max_age_seconds',2.),cfg['sensor_timeout_seconds'])
        self.nbv_action_log=param('nbv_action_log','')
        if self.nbv_action_log:FilePath(self.nbv_action_log).parent.mkdir(parents=True,exist_ok=True)
        self.last_candidate_check=0.;self.sensor_blocked_since=None
        self.scan_cpu_fraction=param('scan_cpu_fraction',.55 if isinstance(self.planner,NBVPlanner) and self.planner.hierarchical else 1.)
        scan_idle_budget(0.,self.scan_cpu_fraction);self.next_scan_wall=0.
        self.odom=None;self.odom_wall=0.;self.scan_wall=0.;self.scan_process_wall=0.;self.coverage_process_wall=0.
        self.infos={};self.images={i:deque(maxlen=8) for i in range(1 if self.monocular else 2)};self.views={};self.last_pair=-1.
        self.last_thermal_input=-math.inf;self.last_command_ros=None
        self.current=None;self.path=[];self.visual_path=[];self.action_start=0.;self.settle=None;self.last_plan=0.;self.last_pose=None
        self.distance=0.;self.turns=0;self.looks=0;self.moves=0;self.leaves=0;self.look_completed=0;self.move_completed=0;self.observed_yaws=[];self.failures=0;self.started=time.monotonic()
        self.action_id=0;self.action_start_new=0;self.action_outcome={};self.action_sim_start=0.
        self.execution_metrics=dict(verified_observations=0,effective_observations=0,effective_looks=0,zero_gain_observations=0,move_timeouts=0,look_timeouts=0,planner_ms=0.)
        self.healthy=True;self.last_fault=''
        self.diagnostic='waiting for LiDAR, stereo pair, calibrated TF';self.scan_diagnostic={};self.navigation_diagnostic={}
        latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscriptions_=[self.create_subscription(Imu,param('imu_topic','/imu'),self.imus.append,qos_profile_sensor_data),self.create_subscription(Odometry,param('odom_topic','/odom'),self.on_odom,latest),
                             self.create_subscription(PointCloud2,param('scan_topic','/lidar/points'),self.on_scan,latest),
                             self.create_subscription(PoseStamped,'/thermalnav/goal_pose',self.on_goal,10)]
        topics=[(param('thermal_image_topic','/thermal/image_raw'),param('thermal_info_topic','/thermal/camera_info'))] if self.monocular else [(f'/robot0/thermal/{side}/image_raw',f'/robot0/thermal/{side}/camera_info') for side in ('left','right')]
        for i,(image_topic,info_topic) in enumerate(topics):
            self.subscriptions_.append(self.create_subscription(CameraInfo,info_topic,lambda m,i=i:self.infos.__setitem__(i,m),latest))
            self.subscriptions_.append(self.create_subscription(Image,image_topic,lambda m,i=i:self.timed('image',self.on_image,i,m),latest))
        retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.maps={name:self.create_publisher(OccupancyGrid,'/thermalnav/'+name,retained) for name in ('bev','visual_coverage','visual_remaining')}
        if self.search_belief is not None:
            for name in ('search_evidence','executed_evidence','target_belief'):
                self.maps[name]=self.create_publisher(OccupancyGrid,'/thermalnav/'+name,retained)
            self.subscriptions_.append(self.create_subscription(String,'/thermalnav/search/observations',self.on_search_detection,10))
            if search_cfg.get('mock_enabled',False):
                self.search_mock_requests=self.create_publisher(String,'/thermalnav/search/mock_requests',10)
                self.subscriptions_.append(self.create_subscription(String,'/thermalnav/search/mock_observations',lambda m:self.on_search_detection(m,mock=True),10))
        self.command_lease=param('command_lease_enabled',False)
        self.cmd=self.create_publisher(TwistStamped if self.command_lease else Twist,param('cmd_topic','/cmd_vel'),1 if self.command_lease else 10)
        self.cmd_topic=self.cmd.topic_name
        self.command_evidence=self.create_publisher(String,'/thermalnav/command_evidence',10)
        self.command_sequence=0;self.callback_times={}
        self.status=self.create_publisher(String,'/thermalnav/active_status',retained)
        self.target_subscription=self.create_subscription(String,'/thermalnav/thermal/targets',self.on_thermal_targets,10)
        self.path_pub=self.create_publisher(Path,'/thermalnav/path',retained)
        self.services_=[self.create_service(Trigger,'/thermalnav/start',self.start),self.create_service(Trigger,'/thermalnav/stop',self.stop)]
        self.visualization=ActiveVisualization(self)
        self.footprint_recorder=FootprintRecorder(self,param('footprint_diagnostic_file',''))
        self.scan_timer=self.create_timer(.05,lambda:self.timed('scan',self.process_scan))
        self.control_clock=Clock(clock_type=ClockType.STEADY_TIME) if self.command_lease else self.get_clock()
        self.control=self.create_timer(.1,lambda:self.timed('control',self.tick),clock=self.control_clock);self.publishing=self.create_timer(1.,lambda:self.timed('publish',self.publish))

    def on_search_detection(self,message,mock=False):
        try:
            packet=json.loads(message.data)
            if not isinstance(packet,dict) or packet.get('source')!=('mock' if mock else 'real_detector'):return
            if not isinstance(packet.get('image_stamp'),(int,float)) or not isinstance(packet.get('optical_frame'),str):return
            self.search_detection_pending.append((packet,mock))
            self.drain_search_results()
        except (ValueError,TypeError,AttributeError):
            self.search_belief_error='invalid detection packet'

    def drain_search_results(self):
        now=self.get_clock().now().nanoseconds*1e-9
        keep=deque(maxlen=64);changed=False
        for packet,mock in self.search_detection_pending:
            key=(float(packet['image_stamp']),packet['optical_frame'])
            if key in self.search_belief.pending:
                self.search_belief.detection(self.grid,packet,now,mock=mock);changed=True
            elif 0<=now-key[0]<=self.search_belief.timeout:
                keep.append((packet,mock))
        self.search_detection_pending=keep
        if changed:self.publish_search_snapshot(now)

    def publish_search_snapshot(self,now):
        if self.planner.cfg.get('detection_shadow',{}).get('enabled',False):
            self.grid.detection_search=self.search_belief.snapshot(self.grid)
            self.grid.detection_search['stamp']=now

    def update_search_belief(self,transforms):
        # Sensor requests refer only to independently validated images. Ground
        # truth and sensor model parameters never enter this node or its worker.
        try:
            for j,img,origin,R,K,info in transforms:
                novel=self.search_belief.observe(self.grid,origin,R,K,info.width,info.height,stamp(img),img.header.frame_id)
                if self.search_mock_requests is not None and (stamp(img),img.header.frame_id) in self.search_belief.pending:
                    request=String();request.data=json.dumps(dict(image_stamp=stamp(img),optical_frame=img.header.frame_id))
                    self.search_mock_requests.publish(request)
            self.drain_search_results()
            if getattr(self.grid,'detection_search',{}).get('geometry')!=(self.grid.size,float(self.grid.origin),float(self.grid.res)):
                self.publish_search_snapshot(self.get_clock().now().nanoseconds*1e-9)
            self.search_belief_error=''
        except Exception as error:
            self.search_belief_error=str(error)


    def refresh_region_memory(self):
        if self.odom is not None:self.planner.refresh_region_memory(self.grid,self.pose())



    def on_thermal_targets(self,m):
        if not isinstance(self.planner,TargetAwareNBV):return
        try:self.planner.accept_targets(json.loads(m.data))
        except (ValueError,KeyError,TypeError):self.planner.target_receive_rejections+=1


    def record_age(self,name,source_stamp):
        if not hasattr(self,'latency_samples'):self.latency_samples={}
        values=self.latency_samples.setdefault(name,deque(maxlen=4096))
        values.append(max(0.,self.get_clock().now().nanoseconds*1e-9-source_stamp)*1000.)

    def timed(self,name,callback,*args):
        begin=time.perf_counter()
        if not hasattr(self,'duration_samples'):self.duration_samples={};self.period_samples={};self.callback_previous={}
        if name in self.callback_previous:self.period_samples.setdefault(name,deque(maxlen=4096)).append((begin-self.callback_previous[name])*1000.)
        self.callback_previous[name]=begin
        if args and hasattr(args[-1],'header'):self.record_age(name+'_input',stamp(args[-1]))
        try:return callback(*args)
        finally:
            elapsed=(time.perf_counter()-begin)*1000.
            self.duration_samples.setdefault(name,deque(maxlen=4096)).append(elapsed)
            r=self.callback_times.setdefault(name,dict(count=0,total_ms=0.,max_ms=0.,last_ms=0.))
            r.update(count=r['count']+1,total_ms=r['total_ms']+elapsed,max_ms=max(r['max_ms'],elapsed),last_ms=elapsed)

    def pose(self):
        p=self.odom.pose.pose.position;q=self.odom.pose.pose.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        return p.x,p.y,yaw,p.z

    def on_odom(self,m):
        self.record_age('odom_input',stamp(m))
        if m.header.frame_id!=self.frame:return
        if self.odom and stamp(m)<stamp(self.odom):
            self.abort('clock/odometry epoch reset; restart mapping');self.enabled=False
            self.grid=Grid(resolution=self.grid.res,size=self.grid.size,floor=self.grid.floor,ground_method=self.ground_method);self.pending_scans.clear();self.imus.clear();self.up_samples=[];self.last_pose=None;self.views.clear();self.visualization.reset()
        self.odom=m;self.odom_wall=time.monotonic();p=self.pose()
        if rotation(m.pose.pose.orientation)[2,2]<.85 and self.healthy:
            self.healthy=False;self.enabled=False;self.abort('unsafe roll/pitch; mapping and coverage frozen until restart')
        if self.last_pose and self.healthy:
            d=math.dist(p[:2],self.last_pose[:2])
            if d>1.:
                self.enabled=False;self.abort('odometry discontinuity: check duplicate FAST-LIO')
            else:self.distance+=d
        self.last_pose=p

    def on_scan(self,m):
        if self.healthy and m.header.frame_id==self.frame:self.pending_scans.append(m)

    def filter_self(self,points,local):
        return points[~np.all((local>[-.45,-.22,-.2])&(local<[.4,.22,.2]),axis=1)]

    def process_scan(self):
        if not self.healthy or not self.pending_scans:return
        m=next((m for m in reversed(self.pending_scans)
                if self.tf.can_transform(self.frame,self.lidar_frame,Time.from_msg(m.header.stamp))
                and self.tf.can_transform(self.body,self.frame,Time.from_msg(m.header.stamp))),None)
        if m is None:return
        if time.monotonic()-self.scan_process_wall<.2 or time.monotonic()<self.next_scan_wall:return
        self.scan_process_wall=time.monotonic()
        while self.pending_scans and stamp(self.pending_scans[0])<=stamp(m):self.pending_scans.popleft()
        processing_started=time.perf_counter()
        try:
            tf=self.tf.lookup_transform(self.frame,self.lidar_frame,Time.from_msg(m.header.stamp))
            p=tf.transform.translation;origin=np.array([p.x,p.y,p.z]);points=cloud_points(m)
            # Current registered scan only. Deterministic angular subsampling retains all azimuths.
            points=points[np.isfinite(points).all(axis=1)]
            if self.odom:
                body=self.tf.lookup_transform(self.body,self.frame,Time.from_msg(m.header.stamp))
                b=body.transform.translation;local=points@rotation(body.transform.rotation).T+np.array([b.x,b.y,b.z])
                points=self.filter_self(points,local)
            if self.imus and len(self.up_samples)<20:
                imu=min(self.imus,key=lambda i:abs(stamp(i)-stamp(m)))
                a=imu.linear_acceleration;w=imu.angular_velocity;acc=np.array([a.x,a.y,a.z])
                if abs(stamp(imu)-stamp(m))<.025 and 8.8<np.linalg.norm(acc)<10.8 and np.linalg.norm([w.x,w.y,w.z])<.1:
                    ti=self.tf.lookup_transform(self.frame,imu.header.frame_id,Time.from_msg(m.header.stamp))
                    up=rotation(ti.transform.rotation)@acc;self.up_samples.append(up/np.linalg.norm(up))
                    mean=np.mean(self.up_samples,axis=0);self.grid.ground.imu_up=mean/np.linalg.norm(mean)
            self.scan_diagnostic=self.grid.integrate(points[::2],origin,stamp(m),max_range=self.mapping_max_range);self.scan_wall=time.monotonic()
            self.visualization.on_scan(points,origin,stamp(m),header=m.header)
            low=points[(np.linalg.norm(points[:,:2]-origin[:2],axis=1)<6.)&(points[:,2]<origin[2]-.15)]
            if len(low)>20:self.scan_diagnostic['lower_return_z_percentiles']=np.percentile(low[:,2],[10,50,90]).tolist()
        except Exception as e:self.diagnostic='scan/TF: '+str(e)
        # Reserve callback time, but do not add a long idle after an unusually
        # slow scan: the existing stereo synchronization window remains .25s.
        finally:self.next_scan_wall=time.monotonic()+min(.2,scan_idle_budget(time.perf_counter()-processing_started,self.scan_cpu_fraction))

    def on_image(self,i,m):
        if i not in self.infos:return
        info=self.infos[i]
        if m.width!=info.width or m.height!=info.height or m.header.frame_id!=info.header.frame_id:return
        try:
            thermal_display(self.bridge.imgmsg_to_cv2(m,'passthrough'),m.encoding,self.thermal_cfg)
            self.images[i].append(m)
            if not self.coverage_enabled or not self.healthy:return
            latest_input=valid_camera_input(self)
            if latest_input is not None:self.last_thermal_input=latest_input
            if not all(self.images.values()):return
            if time.monotonic()-self.coverage_process_wall<.3:return
            pairs=[(a,b) for a in self.images[0] for b in (self.images[0] if self.monocular else self.images[1])
                   if abs(stamp(a)-stamp(b))<=.03 and min(stamp(a),stamp(b))>self.last_pair]
            pairs.sort(key=lambda pair:min(stamp(pair[0]),stamp(pair[1])),reverse=True)
            pair=next(((a,b) for a,b in pairs if abs(self.grid.last_scan-stamp(a))<=.25 and all(self.tf.can_transform(self.frame,img.header.frame_id,Time.from_msg(img.header.stamp)) for img in (a,b))),None)
            if pair is None:return
            a,b=pair
            if abs(self.grid.last_scan-stamp(a))>.25:return
            transforms=[]
            for j,img in enumerate((a,) if self.monocular else (a,b)):
                info=self.infos[j];K=np.array(info.k).reshape(3,3)
                if K[0,0]<=0 or K[1,1]<=0:return
                tf=self.tf.lookup_transform(self.frame,img.header.frame_id,Time.from_msg(img.header.stamp))
                p=tf.transform.translation;origin=np.array([p.x,p.y,p.z]);R=rotation(tf.transform.rotation)
                body=self.tf.lookup_transform(self.body,img.header.frame_id,Time.from_msg(img.header.stamp))
                t=body.transform.translation
                self.views[j]=heading_view(R,np.array([t.x,t.y,t.z]),rotation(body.transform.rotation),K,info.width,info.height)
                transforms.append((j,img,origin,R,K,info))
            if getattr(self,'hybrid',None) is not None:self.hybrid.image(transforms)
            self.coverage_process_wall=time.monotonic()
            pair_stamp=min(stamp(a),stamp(b))
            eligible=self.current is None
            if self.current is not None and self.tracker.phase=='LOOK' and pair_stamp>self.look_started_stamp:
                eligible=True
                goal=self.grid.world(self.current.cell)
                for _,img,*_ in transforms:
                    body_pose=self.tf.lookup_transform(self.frame,self.body,Time.from_msg(img.header.stamp))
                    t=body_pose.transform.translation;Rbody=rotation(body_pose.transform.rotation)
                    yaw=math.atan2(Rbody[1,0],Rbody[0,0])
                    if math.hypot(t.x-goal[0],t.y-goal[1])>.35 or abs(wrap(yaw-self.current.yaw))>.12:eligible=False
            if self.monocular and eligible and self.current is not None:
                twist=self.odom.twist.twist
                eligible=(self.look_stability.ready() and self.look_stability.anchor is not None
                    and pair_stamp>self.look_stability.anchor[0]+.7
                    and math.hypot(twist.linear.x,twist.linear.y)<.03 and abs(twist.angular.z)<.04)
            # Coverage records what the cameras actually saw, including MOVE.
            # Completing the selected view still requires its separate gate.
            commit=eligible or self.transit_observations
            if commit:
                before=self.grid.visual_new
                for j,img,origin,R,K,info in transforms:
                    from near_field import body_from_view
                    cells=measured_visibility(self.grid,origin,R,K,info.width,info.height,body_pose=body_from_view(origin,R,self.views[j]))
                    added=self.grid.observe(cells,j,stamp(img),origin)
                    self.thermal_projection['monocular' if self.monocular else ('left','right')[j]]=dict(stamp=stamp(img),optical_frame=img.header.frame_id,projected_cells=len(cells),new_gain_m2=added)
                if eligible and self.current is not None:
                    self.goal_observation_stamp=pair_stamp
                if not eligible:
                    self.transit_pairs+=1;self.transit_new_cells+=max(0,self.grid.visual_new-before)
            self.visualization.on_pair(transforms,commit=commit)
            if commit and hasattr(self.visualization,'publish_camera_map'):self.visualization.publish_camera_map(a.header.stamp)
            if commit and hasattr(self,'observation_barrier'):
                self.observation_barrier.commit(pair_stamp,self.grid.last_scan,self.visualization.camera_map_stats['image_stamp'])
            scan=getattr(self,'initial_scan',None)
            if commit and scan is not None and scan.pending:
                for j,img,origin,R,K,info in transforms:
                    if j==0:scan.observe_thermal(stamp(img),math.atan2(R[1,2],R[0,2]),2*math.atan2(info.width,2*K[0,0]))
            self.record_age('thermal_commit',pair_stamp)
            if getattr(self,'search_belief',None) is not None:self.update_search_belief(transforms)
            self.last_pair=pair_stamp;self.diagnostic=('valid stereo; goal observation committed' if eligible else 'valid stereo; transit coverage committed; goal unconfirmed') if commit else 'valid stereo; waiting for observation pose'
        except Exception as e:self.diagnostic='stereo/TF: '+str(e)

    def start(self,req,res):
        del req
        self.autonomous=True;self.enabled=self.healthy;res.success=self.healthy;res.message='map navigation enabled' if self.healthy else self.last_fault;return res

    def stop(self,req,res):
        if getattr(self,'nbv_prefetch',None) is not None:self.nbv_prefetch.cancel('user stop')
        if getattr(self,'async_nbv',None) is not None:self.async_nbv.cancel()
        del req
        if self.current and isinstance(self.planner,NBVPlanner) and self.autonomous:self.feedback_current(False,'user stop')
        self.enabled=False;self.current=None;self.path=[];self.tracker.phase='IDLE';self.velocity()
        res.success=True;res.message='stopped';return res

    def velocity(self,v=0.,w=0.):
        if v==0. and w==0.:self.tracker.stop()
        m=Twist();m.linear.x=float(v);m.angular.z=float(w)
        if getattr(self,'command_lease',False):
            leased=TwistStamped();leased.header.stamp=self.get_clock().now().to_msg();self.last_command_ros=stamp(leased);leased.twist=m;self.cmd.publish(leased)
        else:self.cmd.publish(m)
        # Read-only evidence after the unchanged velocity publication. No gate,
        # clipping, recovery, timeout or motion decision depends on this probe.
        if self.odom is not None and self.command_evidence.get_subscription_count():
            self.command_sequence+=1;pose=self.pose();snapshot=footprint_window(self.grid,pose,self.radius)
            ros_now=self.get_clock().now().nanoseconds*1e-9
            snapshot.update(sequence=self.command_sequence,stamp=ros_now,odom_stamp=stamp(self.odom),pose=list(pose),vx=v,wz=w,phase=self.tracker.phase,moving=abs(v)>.02 or abs(w)>.02,body_speed=math.hypot(self.odom.twist.twist.linear.x,self.odom.twist.twist.linear.y),stereo_odom_delta=abs(stamp(self.odom)-self.last_pair),odom_age=abs(ros_now-stamp(self.odom)),odom_wall_age=time.monotonic()-self.odom_wall,scan_wall_age=time.monotonic()-self.scan_wall)
            out=String();out.data=json.dumps(snapshot);self.command_evidence.publish(out)

    def abort(self,reason):
        if self.current:
            self.record_outcome(False,reason)
            if isinstance(self.planner,NBVPlanner) and self.autonomous:self.feedback_current(False,reason)
            else:self.planner.attempted(self.current)
        if self.current:self.trace_execution('abort',reason=reason)
        self.current=None;self.path=[];self.tracker.phase='IDLE';self.failures+=1;self.diagnostic=reason;self.last_fault=reason;self.last_plan=time.monotonic();self.velocity()

    def navigation_path(self,start,goal,safe):
        if self.smooth_navigation:return self.planner.plan_path(self.grid,start,goal,safe)
        return astar(start,goal,safe)

    def install_navigation_path(self,path):
        self.path=path[1:];self.visual_path=list(path)
        if self.smooth_navigation and self.current is not None:
            self.current.path=self.visual_path
            planner=getattr(self,'planner',None)
            if getattr(planner,'active',None):planner.active.pop('remaining_gain_probe',None)

    def on_goal(self,m):
        if not self.healthy or m.header.frame_id!=self.frame or self.odom is None:return
        safe=self.grid.safe(self.radius);goal=self.grid.cell((m.pose.position.x,m.pose.position.y));start=self.grid.cell(self.pose())
        path=self.navigation_path(start,goal,safe)
        if not path:
            occ=self.grid.occupancy()
            local=[]
            for dy in range(-3,4):
                local.append([int(occ[start[1]+dy,start[0]+dx]) if self.grid.inside((start[0]+dx,start[1]+dy)) else -1 for dx in range(-3,4)])
            self.navigation_diagnostic={'start_cell':start,'goal_cell':goal,
                'start_safe':bool(self.grid.inside(start) and safe[start[1],start[0]]),
                'goal_safe':bool(self.grid.inside(goal) and safe[goal[1],goal[0]]),
                'local_occupancy_7x7':local, 'goal_local_occupancy_7x7':[[int(occ[goal[1]+dy,goal[0]+dx]) if self.grid.inside((goal[0]+dx,goal[1]+dy)) else -1 for dx in range(-3,4)] for dy in range(-3,4)]}
            self.abort('fixed goal unreachable in measured Free');return
        q=m.pose.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        if getattr(self,'nbv_prefetch',None) is not None:self.nbv_prefetch.cancel('manual task replaced parent')
        self.autonomous=False;self.enabled=True;self.current=Viewpoint(goal,yaw,set(),path,'MOVE');self.install_navigation_path(path);self.action_start=self.execution_now();self.moves+=1;self.settle=None;self.begin_execution()

    def begin_execution(self):
        self.tracker.begin(self.current.yaw,bool(self.path));self.settle=None;self.look_stability.reset()
        if self.smooth_navigation:
            distance=sum(math.dist(a,b)*self.grid.res for a,b in zip(self.current.path,self.current.path[1:]))
            self.navigation_motion_budget_s=min(150.,max(45.,distance/.1+math.pi/.1+15.))
        self.action_id+=1;self.action_start_new=self.grid.visual_new;self.action_sim_start=self.get_clock().now().nanoseconds*1e-9
        self.action_start_transit=self.transit_new_cells
        self.execution_trace_last=-1.;self.execution_trace_phase=None
        self.last_candidate_check=time.monotonic();self.sensor_blocked_since=None
        if isinstance(self.planner,NBVPlanner) and self.autonomous:self.planner.begin(self.current,self.grid,self.pose())
        self.blocked_since=None;self.recovery_cell=None;self.recovery_attempts=0
        self.look_started_stamp=-1.;self.goal_observation_stamp=-1.
        self.trace_execution('begin',path=self.current.path)

    def record_outcome(self,success,reason):
        if not success and getattr(self,'nbv_prefetch',None) is not None:self.nbv_prefetch.cancel('parent did not complete: '+reason)
        gain=max(0,self.grid.visual_new-self.action_start_new)*self.grid.res**2
        action=self.current.action;effective=bool(success and gain>=.2)
        if success:
            self.execution_metrics['verified_observations']+=1
            self.execution_metrics['effective_observations']+=int(effective)
            self.execution_metrics['effective_looks']+=int(effective and action=='LOOK')
            self.execution_metrics['zero_gain_observations']+=int(not effective)
        if 'motion timeout' in reason:self.execution_metrics['look_timeouts' if action=='LOOK' else 'move_timeouts']+=1
        self.action_outcome=dict(id=self.action_id,action=action,success=success,effective=effective,actual_gain_m2=gain,reason=reason,sim_elapsed=self.get_clock().now().nanoseconds*1e-9-self.action_sim_start)
        transit=max(0,self.transit_new_cells-self.action_start_transit)*self.grid.res**2
        self.action_outcome.update(transit_gain_m2=transit,arrival_gain_m2=max(0.,gain-transit),gain_scope='executed action including actual transit frames')

    def observe_execution(self,phase=None):
        """Passive probe only; execution conditions and commands stay unchanged."""
        if not isinstance(self.planner,NBVPlanner) or not self.autonomous or self.current is None:return
        pose=self.pose();goal=self.grid.world(self.current.cell)
        settled=self.settle is not None and self.execution_now()-self.settle[0]>.7
        frame=self.tracker.phase=='LOOK' and self.goal_observation_stamp>self.look_started_stamp
        self.planner.observe_execution(phase or self.tracker.phase,settled,frame,math.dist(pose[:2],goal),wrap(self.current.yaw-pose[2]),pose)

    def execution_now(self):
        return execution_time(self.execution_clock,time.monotonic(),self.get_clock().now().nanoseconds*1e-9)

    def trace_execution(self,event,**extra):
        if not self.nbv_action_log or not self.current or self.odom is None:return
        now=self.get_clock().now().nanoseconds*1e-9;phase=self.tracker.phase
        if event=='tick' and phase==self.execution_trace_phase and now-self.execution_trace_last<1.:return
        self.execution_trace_last=now;self.execution_trace_phase=phase
        pose=self.pose();twist=self.odom.twist.twist
        data=dict(event=event,id=self.action_id,stamp=now,wall=time.monotonic(),execution_clock=self.execution_clock,phase=phase,pose=pose,goal_cell=self.current.cell,goal_yaw=self.current.yaw,position_error_m=math.dist(pose[:2],self.grid.world(self.current.cell)),yaw_error_rad=wrap(self.current.yaw-pose[2]),linear_speed=math.hypot(twist.linear.x,twist.linear.y),angular_speed_reported=twist.angular.z,tracker_requested_v=self.tracker.v,tracker_requested_w=self.tracker.w,odom_stamp=stamp(self.odom),scan_stamp=self.grid.last_scan,pair_stamp=self.last_pair,goal_frame_stamp=self.goal_observation_stamp,look_entry_stamp=self.look_started_stamp,stability=self.look_stability.diagnostic(),map_epoch=self.observation_barrier.diagnostic() if hasattr(self,'observation_barrier') else None,remaining_gain_probe=self.planner.active.get('remaining_gain_probe') if isinstance(self.planner,NBVPlanner) and self.planner.active else None,coverage_m2=self.grid.visual_new*self.grid.res**2,travel_m=self.distance,**extra)
        if self.smooth_navigation:
            from path_navigation import path_signature
            data.update(route_signature=path_signature(self.current.path),rviz_route_signature=path_signature(self.visual_path),tracking=dict(self.tracker.diagnostic))
        try:
            with open(FilePath(self.nbv_action_log).with_suffix('.execution.jsonl'),'a') as f:f.write(json.dumps(data)+'\n')
        except OSError as error:self.get_logger().error('Execution trace: '+str(error))

    def log_decision(self,ros_now,pose):
        if not isinstance(self.planner,NBVPlanner) or not self.nbv_action_log:return
        d=self.planner.diagnostics()
        selected_cells=self.current.cells if self.current is not None else set()
        candidates=[]
        for v in self.planner.candidates[:64]:
            union=v.cells|selected_cells
            overlap=len(v.cells&selected_cells)/len(union) if union else None
            candidates.append(dict(cell=v.cell,xy=self.grid.world(v.cell),yaw=v.yaw,action=v.action,predicted_unobserved_cell_jaccard_with_selected=overlap,**v.components))
        record=dict(stamp=ros_now,policy=self.policy,pose=pose,stage=decision_stage(d),planner=d,eligible_candidates=candidates,candidates_truncated=len(self.planner.candidates)>64,planning_map_epoch=self.observation_barrier.diagnostic(),travel_m=self.distance,coverage_m2=float(self.grid.covered.sum())*self.grid.res**2)
        try:
            with open(FilePath(self.nbv_action_log).with_suffix('.decisions.jsonl'),'a') as f:f.write(json.dumps(record)+'\n')
        except OSError as error:self.get_logger().error('NBV decision log: '+str(error))

    def write_feedback_log(self,record):
        if not self.nbv_action_log:return
        try:
            with open(self.nbv_action_log,'a') as f:f.write(json.dumps(record)+'\n')
        except OSError as error:self.get_logger().error('NBV feedback log: '+str(error))

    def feedback_current(self,success,reason='verified observation'):
        self.trace_execution('finish' if success else 'cancel',reason=reason)
        self.planner.feedback(self.current,self.grid,success,reason)
        if self.planner.hierarchical:
            now=self.get_clock().now().nanoseconds*1e-9
            self.observation_barrier.arm(self.goal_observation_stamp if success else now,self.execution_now(),require_new=not success)
            self.planner.last_result['map_epoch']=self.observation_barrier.diagnostic()
        if self.action_outcome.get('id')!=self.action_id:self.action_outcome=dict(id=self.action_id,action=self.current.action,sim_elapsed=self.get_clock().now().nanoseconds*1e-9-self.action_sim_start)
        self.action_outcome.update(self.planner.last_result)
        self.write_feedback_log(dict(self.action_outcome,sim_stamp=self.get_clock().now().nanoseconds*1e-9,coverage_m2=float(self.grid.covered.sum())*self.grid.res**2,travel_m=self.distance))

    def log_pending_action(self):
        if isinstance(self.planner,NBVPlanner) and self.autonomous and self.current and self.planner.active:
            self.write_feedback_log(dict(id=self.action_id,action=self.current.action,success=False,reason='run_ended',censored=True,scoring_version=self.planner.version,timing=self.planner.execution_snapshot(reason='run_ended',censored=True)))

    def recover_rotation(self,safe,turn_safe,pose,here,now):
        """A bounded forward A* move to a measured turning bay, or stop."""
        self.velocity()
        if self.blocked_since is None:self.blocked_since=now
        self.diagnostic='BLOCKED: rotation swept footprint lacks measured clearance'
        if now-self.blocked_since<2.:return
        if self.recovery_attempts>=1:
            self.abort('rotation blocked after bounded forward recovery');return
        choices=[]
        for y,x in np.argwhere(turn_safe):
            c=(int(x),int(y));wx,wy=self.grid.world(c);d=math.hypot(wx-pose[0],wy-pose[1])
            if not .6<d<2.5 or abs(wrap(math.atan2(wy-pose[1],wx-pose[0])-pose[2]))>.15:continue
            if not line_safe(here,c,safe):continue
            choices.append((d,c))
        for _,c in sorted(choices):
            route=self.navigation_path(here,c,safe)
            if not route:continue
            self.trace_execution('turnbay_recovery',path=route)
            self.install_navigation_path(route);self.recovery_cell=c
            self.recovery_attempts+=1;self.tracker.begin(self.current.yaw,True)
            self.blocked_since=None;self.diagnostic='bounded forward recovery to measured turning bay';return
        self.abort('rotation blocked; no safe forward turning bay')

    def tick(self):
        wall_now=time.monotonic();now=self.execution_now()
        if not self.enabled or self.odom is None:
            self.velocity();return
        control_ros=self.get_clock().now().nanoseconds*1e-9
        step_dt=control_dt(getattr(self,'last_command_ros',None),control_ros) if getattr(self,'command_lease',False) else .1
        self.control_step_dt=step_dt
        q=self.odom.pose.pose.orientation
        up=rotation(q)[2,2]
        if up<.8:
            self.enabled=False;self.abort('unsafe roll/pitch; stop motion commands');return
        ros_now=self.get_clock().now().nanoseconds*1e-9
        camera_stamp=motion_camera_stamp(self,ros_now)
        if wall_now-self.odom_wall>1. or wall_now-self.scan_wall>2. or abs(stamp(self.odom)-camera_stamp)>1. or abs(ros_now-stamp(self.odom))>1.:
            self.look_stability.reset()
            if self.execution_clock=='simulation':self.settle=None
            self.observe_execution('SENSOR_WAIT')
            self.velocity();self.diagnostic='BLOCKED: stale odometry, scan or valid stereo pair'
            if isinstance(self.planner,NBVPlanner) and self.planner.hierarchical and self.current is None:
                if not self.observation_barrier.ready(ros_now,self.grid.last_scan,now):
                    self.planner.state=self.observation_barrier.diagnostic()['state']
            if isinstance(self.planner,NBVPlanner) and self.autonomous and self.current:
                if self.sensor_blocked_since is None:self.sensor_blocked_since=now
                if now-self.sensor_blocked_since>self.planner.cfg['sensor_timeout_seconds']:self.abort('sensor timeout: stale odometry, scan or stereo')
            return
        self.observe_execution()
        self.sensor_blocked_since=None
        if self.count_publishers(self.cmd_topic)>1:
            self.enabled=False;self.abort('multiple cmd_vel publishers; stop other navigation owner');return
        pose=self.pose();safe=self.grid.safe(self.radius)
        prefetch=getattr(self,'nbv_prefetch',None)
        if prefetch is not None and (self.current is None or not prefetch.control_after_publish):prefetch.observe(self,ros_now)
        if self.current is None and self.autonomous and getattr(self,'initial_scan',None) is not None and self.initial_scan.pending:
            self.tick_initial_scan(ros_now,now,pose,safe);return
        if self.current is None:
            self.velocity()
            if not self.autonomous:return
            if isinstance(self.planner,NBVPlanner) and self.planner.hierarchical and not self.observation_barrier.ready(ros_now,self.grid.last_scan,now):
                self.planner.state=self.observation_barrier.diagnostic()['state'];self.diagnostic=self.planner.state+': require a recent committed stereo/geometry map epoch';return
            if getattr(self,'async_nbv',None) is not None:
                handled=False;candidate=None
                if prefetch is not None:
                    had_prefetch=prefetch.parent is not None or self.async_nbv.kind=='prefetch'
                    handled,candidate=prefetch.take(self,ros_now)
                    if had_prefetch and not handled:self.last_plan=0.
                ready=handled and candidate is not None
                if not handled:ready,candidate=self.async_nbv.poll(self.planner,self.grid,pose,list(self.views.values()),ros_now,self.radius)
                if not ready:
                    if not handled and wall_now-self.last_plan>=4 and self.async_nbv.future is None:
                        self.last_plan=wall_now
                        self.async_nbv.request(self.planner,self.grid,pose,list(self.views.values()),self.policy,self.radius,ros_now)
                    self.diagnostic=('NBV_ASYNC ERROR: '+self.async_nbv.last['error']) if self.async_nbv.last.get('error') else 'NBV_ASYNC: sensor/control callbacks continue while snapshot is solved'
                    return
                self.current=candidate
                self.execution_metrics['planner_ms']=self.async_nbv.last.get('solver_wall_ms',0.)
            else:
                if wall_now-self.last_plan<4:return
                self.last_plan=wall_now
                plan_start=time.perf_counter();plan_cpu=time.process_time()
                self.current=self.planner.plan(self.grid,pose,list(self.views.values()),self.policy,self.radius)
                self.execution_metrics['planner_ms']=(time.perf_counter()-plan_start)*1000.
                self.execution_metrics['planner_cpu_ms']=(time.process_time()-plan_cpu)*1000.
            self.log_decision(ros_now,pose)
            if self.current:
                self.install_navigation_path(self.current.path);self.action_start=self.execution_now();self.settle=None;self.yaw_integral=0.;self.begin_execution()
                if isinstance(self.planner,NBVPlanner) and self.planner.hierarchical:
                    self.planner.active['planning_map_epoch']=dict(self.observation_barrier.diagnostic(),planning_stamp=ros_now,scan_stamp=self.grid.last_scan)
                if self.current.action=='LOOK':self.looks+=1
                else:
                    self.moves+=1
                    if self.current.action=='LEAVE':self.leaves+=1
            self.diagnostic=self.planner.reason
            return
        if isinstance(self.planner,NBVPlanner) and self.autonomous and self.recovery_cell is None and self.tracker.phase!='LOOK' and wall_now-self.last_candidate_check>2.:
            self.last_candidate_check=wall_now
            reason=self.planner.invalidated(self.current,self.grid,pose,list(self.views.values()),path=self.visual_path)
            if reason:self.abort(reason);return
        if isinstance(self.planner,NBVPlanner) and self.autonomous and self.planner.motion_stalled():
            self.abort('NBV no progress: '+self.tracker.phase+' action infeasible; reselect safe viewpoint');return
        path_cost=sum(math.dist(a,b)*self.grid.res for a,b in zip(self.current.path,self.current.path[1:]))
        motion_budget=min(150.,max(45.,path_cost/.1+math.pi/.1+15.))
        if self.smooth_navigation:motion_budget=self.navigation_motion_budget_s
        if now-self.action_start>motion_budget:
            self.abort('motion timeout; partial region retained');return
        model=getattr(self.grid,'footprint',None)
        if model is not None and not model.pose_free(self.grid,pose):
            self.abort('current rectangular footprint no longer collision free');return
        here=self.grid.cell(pose)
        if not self.grid.inside(here) or not safe[here[1],here[0]]:
            self.abort('current footprint no longer collision free');return
        turn_safe=self.grid.safe(self.rotation_radius)
        rotation_clear=bool(turn_safe[here[1],here[0]])
        if model is not None:
            target_yaw=self.current.yaw
            if self.path and self.tracker.phase not in ('FINAL_ALIGN','LOOK','BRAKE'):
                ahead=next((self.grid.world(c) for c in self.path if math.dist(self.grid.world(c),pose[:2])>.2),self.grid.world(self.path[-1]))
                target_yaw=math.atan2(ahead[1]-pose[1],ahead[0]-pose[0])
            rotation_clear=True if self.path and self.tracker.phase=='FOLLOW' else model.turn_free(self.grid,pose,target_yaw)
        if isinstance(self.planner,NBVPlanner) and self.autonomous and not self.path and self.recovery_cell is None and self.planner.refine_arrival(self.grid,pose,list(self.views.values()),self.tracker.phase,math.hypot(self.odom.twist.twist.linear.x,self.odom.twist.twist.linear.y)):
            self.tracker.begin(self.current.yaw,False);self.settle=None;self.look_stability.reset();self.look_started_stamp=-1.;self.goal_observation_stamp=-1.
            self.trace_execution('yaw_refinement',details=self.planner.active.get('orientation_refinement'))
        if self.path and not self.smooth_navigation:
            target=self.path[0];wx,wy=self.grid.world(target)
            if waypoint_skippable(self.grid,pose,self.path,safe):
                self.path.pop(0);self.velocity();return
            if not line_safe(here,target,safe):
                self.velocity()
                goal=self.recovery_cell if self.recovery_cell is not None else self.current.cell
                replanned=self.navigation_path(here,goal,safe)
                if not replanned:self.abort('dynamic replan blocked');return
                self.trace_execution('route_replan',reason='current_segment_no_longer_safe',path=replanned)
                self.install_navigation_path(replanned)
                self.tracker.begin(self.current.yaw,bool(self.path));self.velocity();return
        if not self.path and self.recovery_cell is not None:
            self.recovery_cell=None;route=self.navigation_path(here,self.current.cell,safe)
            if not route:self.abort('goal unreachable after forward recovery');return
            self.trace_execution('recovery_resume',path=route)
            self.install_navigation_path(route)
            self.tracker.begin(self.current.yaw,bool(self.path));self.velocity();return
        target=self.grid.world(self.path[0]) if self.path else None
        previous=self.tracker.phase
        speed=math.hypot(self.odom.twist.twist.linear.x,self.odom.twist.twist.linear.y)
        if self.smooth_navigation and self.path:
            v,w=self.tracker.step_route(self.grid,pose,self.visual_path,safe,rotation_clear,speed,self.odom.twist.twist.angular.z,dt=step_dt)
            if self.tracker.path_blocked:
                self.velocity()
                goal=self.recovery_cell if self.recovery_cell is not None else self.current.cell
                route=self.navigation_path(here,goal,safe)
                if not route:
                    reason=getattr(self.planner,'path_diagnostic',{}).get('reason','grid_search_unreachable')
                    self.abort('dynamic replan blocked: '+reason+' after '+self.tracker.diagnostic.get('reason','path_check'));return
                self.install_navigation_path(route)
                self.trace_execution('route_replan',reason=self.tracker.diagnostic.get('reason','path_check'),path=route)
                self.tracker.begin(self.current.yaw,True);self.velocity();return
            self.path=[] if self.tracker.arrived else self.visual_path[self.tracker.remaining_index:]
        else:v,w=self.tracker.step(pose,target,rotation_clear,speed,dt=step_dt)
        if self.tracker.phase=='BLOCKED':
            self.look_stability.reset()
            self.recover_rotation(safe,turn_safe,pose,here,now);return
        self.blocked_since=None
        self.velocity(v,w)
        self.trace_execution('tick')
        if prefetch is not None and prefetch.control_after_publish:prefetch.observe(self,ros_now)
        if self.tracker.phase!='LOOK':self.settle=None;self.look_stability.reset();return
        if previous!='LOOK' or self.settle is None:
            self.look_started_stamp=ros_now;self.goal_observation_stamp=-1.;self.settle=(now,self.last_pair)
        if math.dist(pose[:2],self.grid.world(self.current.cell))>.35:
            route=self.navigation_path(here,self.current.cell,safe)
            if not route:self.abort('arrival drift; safe replan blocked');return
            self.trace_execution('arrival_drift_replan',path=route)
            self.install_navigation_path(route);self.tracker.begin(self.current.yaw,bool(self.path));self.settle=None;return
        self.look_stability.update(stamp(self.odom),pose)  # read-only drift diagnostic
        stable=self.settle is not None and now-self.settle[0]>.7
        if stable and self.goal_observation_stamp>self.look_started_stamp:
            self.trace_execution('observation_confirmed')
            self.record_outcome(True,'verified new stereo observation at selected pose')
            if isinstance(self.planner,NBVPlanner) and self.autonomous:self.feedback_current(True)
            if self.current.action=='LOOK':
                self.look_completed+=1;self.planner.look_streak+=1
                self.observed_yaws.append(round(math.degrees(pose[2]),1))
            else:self.move_completed+=1;self.planner.look_streak=0
            if not isinstance(self.planner,NBVPlanner):self.planner.attempted(self.current)
            if prefetch is not None:prefetch.finish(self.action_id,True,ros_now)
            self.turns+=1;self.current=None
            self.tracker.phase='IDLE';self.velocity()

    def publish(self):
        self.publication_stamp=self.get_clock().now().to_msg()
        self.visualization.publish()
        occ=self.grid.occupancy()
        coverage=np.full(occ.shape,-1,np.int8);coverage[occ==0]=0;coverage[self.grid.covered]=100
        remaining=np.full(occ.shape,-1,np.int8);remaining[occ==0]=100;remaining[self.grid.covered]=0
        layers=[('bev',occ),('visual_coverage',coverage),('visual_remaining',remaining)]
        if self.search_belief is not None:
            try:
                evidence,belief=self.search_belief.display(self.grid)
                executed=np.rint(1+97*self.search_belief.executed_evidence).astype(np.int8)
                executed[occ==100]=100;executed[occ<0]=-1
                layers += [('search_evidence',evidence),('executed_evidence',executed),('target_belief',belief)]
            except ValueError as error:self.search_belief_error=str(error)
        for name,array in layers:
            m=OccupancyGrid();m.header.frame_id=self.frame;m.header.stamp=self.publication_stamp
            m.info.resolution=self.grid.res;m.info.width=m.info.height=self.grid.size
            m.info.origin.position.x=m.info.origin.position.y=self.grid.origin;m.info.origin.position.z=self.grid.floor+{'bev':.035,'visual_coverage':.055,'visual_remaining':.075,'search_evidence':.095,'executed_evidence':.105,'target_belief':.115}[name];m.info.origin.orientation.w=1.
            m.data=ByteArray('b',array.tobytes());self.maps[name].publish(m)
        path=Path();path.header.frame_id=self.frame;path.header.stamp=self.get_clock().now().to_msg()
        # Keep the actual complete last A* solution for RViz. Tracking consumes
        # self.path; that can contain just one endpoint after safe smoothing.
        for c in self.visual_path if self.current else []:
            p=PoseStamped();p.header=path.header;p.pose.position.x,p.pose.position.y=self.grid.world(c);p.pose.position.z=self.grid.floor+.18;p.pose.orientation.w=1.;path.poses.append(p)
        self.path_pub.publish(path)
        area=float(self.grid.covered.sum())*self.grid.res**2;elapsed=time.monotonic()-self.started
        data={'active_goal':None if not self.current or self.odom is None else {'xy':self.grid.world(self.current.cell),'yaw':self.current.yaw,'position_error':math.dist(self.pose()[:2],self.grid.world(self.current.cell)),'yaw_error':wrap(self.current.yaw-self.pose()[2]),'remaining_segments':len(self.path)},'near_field_inferred_cells':self.visualization.inferred_display_cells,'near_field_model':getattr(self.visualization,'near_field_stats',{'enabled':False}),'initial_scan':self.initial_scan.snapshot(self.execution_now()) if getattr(self,'initial_scan',None) is not None else {'enabled':False},'ground_surface':self.visualization.surface.diagnostic,'camera_ground_seen_cells':int(self.visualization.camera_seen.sum()),'navigation_phase':self.tracker.phase,'move_yaw':self.tracker.move_yaw,'observe_yaw':None if not self.current else self.current.yaw,'rotation_radius':self.rotation_radius,'recovery_cell':self.recovery_cell,'goal_observation_stamp':self.goal_observation_stamp,'policy':self.policy,'state':self.current.action if self.current else 'IDLE','enabled':self.enabled,
              'diagnostic':self.diagnostic,'last_fault':self.last_fault,'healthy':self.healthy,'navigation_diagnostic':self.navigation_diagnostic,'geometry':self.scan_diagnostic,'scan_frames':self.grid.frames,
              'valid_pair_stamp':self.last_pair,'visual_coverage_m2':area,'coverage_per_meter':area/max(self.distance,.01),
              'transit_observations':self.transit_observations,'transit_pairs':self.transit_pairs,'transit_new_m2':self.transit_new_cells*self.grid.res**2,
              'coverage_per_minute':area/max(elapsed,1)*60,'repeated_coverage':1-self.grid.visual_new/max(self.grid.visual_samples,1),
              'travel_m':self.distance,'LOOK':self.looks,'MOVE':self.moves,'LEAVE':self.leaves,'observed_yaws_deg':self.observed_yaws[-20:],'look_completed':self.look_completed,'move_completed':self.move_completed,'turns':self.turns,'nav_failures':self.failures,
              'region_switches':self.planner.regions.switches,'regions':{str(k):v for k,v in self.planner.regions.history.items()},
              'sequence_predicted_gain_m2':[getattr(v,'components',{}).get('expected_gain_m2',len(v.cells)*self.grid.res**2) for v in self.planner.sequence],
              'coverage_semantics':'thermal camera three-height visibility proxy; conservative LiDAR geometry occlusion, not detection completion' + ('; forward HFOV near-field and physical footprint Free-only model fill' if getattr(self.grid,'near_field_cfg',{}).get('enabled',False) else '')}
        data['hybrid_world']=getattr(getattr(self,'hybrid',None),'stats',{'enabled':False})
        data['odometry_continuity']=getattr(self,'odometry_diagnostic',dict(source=self.odometry_source))
        if getattr(self,'nbv_prefetch',None) is not None:data['nbv_prefetch']=self.nbv_prefetch.diagnostic()
        data['smooth_navigation']=dict(enabled=self.smooth_navigation,**getattr(self.tracker,'diagnostic',{}))
        data['mapping_max_range_m']=self.mapping_max_range
        data['observation_modality']='thermal_monocular_lidar' if self.monocular else 'thermal_stereo'
        data['odometry_source']=self.odometry_source if self.monocular else 'FAST_LIO'
        if self.monocular:
            data['diagnostic']=data['diagnostic'].replace('stereo','monocular thermal')
            data['valid_frame_stamp']=self.last_pair
        data['search_belief']={'enabled':False} if self.search_belief is None else dict(self.search_belief.diagnostic(),enabled=True,error=self.search_belief_error)
        if self.search_belief is not None:
            topology=getattr(getattr(self.planner,'room_manager',None),'topology',None)
            labels=getattr(topology,'labels',None)
            if labels is not None and labels.shape==occ.shape:
                try:data['search_belief']['region_mean_evidence']=self.search_belief.region_summary(self.grid,labels)
                except ValueError as error:
                    self.search_belief_error=str(error);data['search_belief']['error']=str(error)
        data['thermal_projection']=dict(self.thermal_projection)
        data['thermal_camera_coverage_cells']=dict(left=int(np.count_nonzero(self.grid.camera_mask&1)),right=int(np.count_nonzero(self.grid.camera_mask&2)),union=int(self.grid.covered.sum()))
        data['execution_metrics']=dict(self.execution_metrics);data['action_outcome']=dict(self.action_outcome);data['action_id']=self.action_id
        data['motion_input_freshness']=dict(camera_stamp=getattr(self,'last_thermal_input',None),coverage_stamp=self.last_pair,geometry_stamp=self.grid.last_scan,wall_control=bool(getattr(self,'command_lease',False)),priority_dispatches=getattr(self,'control_priority_dispatches',0),clock_priority_dispatches=getattr(self,'clock_priority_dispatches',0))
        data['callback_timing']={k:dict(v,mean_ms=v['total_ms']/max(1,v['count'])) for k,v in self.callback_times.items()}
        if getattr(self,'control_gc',None) is not None:data['python_gc']=self.control_gc.diagnostic()
        data['latency_percentiles_ms']={category:{k:dict(p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)),count=len(v)) for k,v in getattr(self,attribute,{}).items() if v} for category,attribute in [('callbacks','duration_samples'),('periods_wall','period_samples'),('sensor_age_ros','latency_samples')]}
        data['scan_cpu_fraction']=self.scan_cpu_fraction
        if getattr(self.grid,'footprint',None) is not None:data['navigation_footprint']=self.grid.footprint.diagnostic()
        if self.monocular:data['thermal_camera_coverage_cells']=dict(monocular=int(np.count_nonzero(self.grid.camera_mask&1)),union=int(self.grid.covered.sum()))
        data['camera_bev_publication']=dict(self.visualization.camera_map_stats)
        if isinstance(self.planner,NBVPlanner):
            if getattr(self.planner,'room_manager',None):self.planner.room_manager.ground_seen=self.visualization.camera_seen
            data['nbv']=self.planner.diagnostics();
            if getattr(self,'async_nbv',None) is not None:data['async_nbv']=self.async_nbv.diagnostic()
            data['planning_map_epoch']=dict(enabled=self.planner.hierarchical,**self.observation_barrier.diagnostic())
        m=String();m.data=json.dumps(data);self.status.publish(m)


def main():
    rclpy.init();node=ActiveNode()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        try:
            node.log_pending_action()
            if rclpy.ok():node.velocity()
        except Exception:
            if rclpy.ok():raise
        node.footprint_recorder.close()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
