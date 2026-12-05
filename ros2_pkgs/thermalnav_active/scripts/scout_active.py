#!/usr/bin/env python3
"""Wheel odometry/raw-cloud boundary around unchanged BEV, Region and NBV."""
import numpy as np,rclpy,yaml,time,math,multiprocessing,json
from pathlib import Path
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from motion_timing import motion_camera_stamp
from mapping_snapshot import integrate_snapshot,commit_geometry,geometry_input
from rclpy.time import Time
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from nav_msgs.msg import OccupancyGrid,Path as NavigationPath
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from active_node import ActiveNode,cloud_points,rotation,stamp
class ScoutActiveNode(ActiveNode):
    def __init__(self):
        super().__init__()
        with open(self.declare_parameter('robot_config','').value) as f:platform=yaml.safe_load(f)
        self.robot=platform['robot']
        self.hybrid=None
        if self.planner.cfg.get('hybrid_world',{}).get('enabled',False):
            from hybrid_runtime import HybridRuntime
            self.hybrid=HybridRuntime(self,self.planner.cfg['hybrid_world'])
        if self.planner.cfg.get('rectangular_footprint_enabled',False):
            from footprint_collision import RectFootprint,FootprintGrid
            model=RectFootprint(self.robot);self.grid.__class__=FootprintGrid;self.grid.footprint=model
            self.radius=model.inscribed;self.rotation_radius=model.outer;self.planner.rotation_radius=model.outer
            self.planner.cfg['room_footprint_radius_m']=model.inscribed
            self.planner.cfg['goal_margin_m']=0.

        from initial_scan import InitialScan
        from clearance_recovery import ClearanceRecovery
        self.clearance_recovery=ClearanceRecovery();self.clearance_logged=None
        from navigation_control import ForwardTracker
        self.initial_scan=InitialScan(self.planner.cfg.get('initial_scan',{}),self.max_yaw_rate)
        self.initial_tracker=ForwardTracker(0.,self.initial_scan.rate)
        import os
        if os.environ.get('THERMALNAV_SIMULATOR','gazebo')=='gazebo':
            from ros_gz_interfaces.msg import Contacts
            self.create_subscription(Contacts,'/sim/chassis_contacts',self.on_initial_contacts,qos_profile_sensor_data)
        from near_field import platform_near_field_config
        self.grid.near_field_cfg=platform_near_field_config(platform,self.planner.cfg.get('forward_near_fill_enabled',False),self.thermal_cfg,self.planner.cfg.get('observation_range',7.))
        self.create_timer(.05,lambda:self.timed('raw',self.retry_raw));self.raw=[]
        self.async_mapping=self.declare_parameter('async_mapping',self.robot['type']=='scout_mini').value
        self.geometry_backend=self.declare_parameter('geometry_backend','cpp' if self.planner.cfg.get('nbv_backend')=='cpp' else 'python').value
        if self.geometry_backend not in ('python','cpp'):raise ValueError('geometry_backend must be python or cpp')
        self.map_executor=ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn'));self.map_future=None;self.map_input=None
        if self.async_mapping:self.images={i:deque(v,maxlen=40) for i,v in self.images.items()}
        retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid,'/thermalnav/camera_bev',self.on_observation_map,retained)
        for key,topic in (('path','/thermalnav/path'),('trajectory','/thermalnav/trajectory')):
            self.create_subscription(NavigationPath,topic,lambda m,k=key:self.on_navigation_view(m,k),retained)
        from control_gc import IdleCollections
        self.control_gc=IdleCollections() if self.command_lease else None
    def velocity(self,v=0.,w=0.):
        scan=getattr(self,'initial_scan',None)
        if v==0. and w==0. and scan is not None and scan.pending and hasattr(self,'initial_tracker'):
            self.initial_tracker.stop();self.initial_resume=True
        model=getattr(getattr(self,'grid',None),'footprint',None)
        if model is not None and self.odom is not None and (v!=0. or w!=0.):
            twist=self.odom.twist.twist
            if not model.rollout_free(self.grid,self.pose(),v,w,math.hypot(twist.linear.x,twist.linear.y),twist.angular.z,self.planner.cfg.get('lookahead_reaction_s',.5)):
                v=w=0.;self.diagnostic='BLOCKED: rectangular footprint swept command/braking clearance'
            elif abs(w)>0 and math.hypot(twist.linear.x,twist.linear.y)>.015:
                from clearance_recovery import measured_drift_free
                if not measured_drift_free(self.grid,model,self.pose(),twist.linear.x,twist.linear.y,twist.angular.z):
                    v=w=0.;self.diagnostic='BLOCKED: rectangular footprint measured lateral drift/braking clearance'
        return super().velocity(v,w)

    def scan_targets(self):
        return [t['target_id'] for t in self.planner.target_inputs()[1]] if hasattr(self.planner,'target_inputs') else []

    def write_initial_scan(self):
        if self.nbv_action_log:
            path=Path(self.nbv_action_log).with_suffix('.initial_scan.json')
            path.write_text(json.dumps(self.initial_scan.snapshot(self.execution_now()),indent=2))

    def on_initial_contacts(self,message):
        if message.contacts and self.initial_scan.pending:
            self.initial_scan.fail(self.execution_now(),'chassis collision during initial scan');self.enabled=False;self.velocity();self.write_initial_scan()

    def tick_initial_scan(self,ros_now,now,pose,safe):
        scan=self.initial_scan;here=self.grid.cell(pose)
        if not self.grid.inside(here) or not safe[here[1],here[0]]:
            self.velocity();self.diagnostic='INITIAL_SCAN_WAITING: measured current footprint clearance required';return
        if not self.views or not self.infos or self.last_pair<=0 or self.grid.last_scan<=0:
            self.velocity();self.diagnostic='INITIAL_SCAN_WAITING: valid TF/LiDAR/Thermal CameraInfo/image required';return
        turn_safe=self.grid.safe(self.rotation_radius)
        if scan.state=='WAITING':
            if not self.observation_barrier.ready(ros_now,self.grid.last_scan,now):self.velocity();return
            from initial_scan import start_geometry
            evidence=start_geometry(self.grid,pose,self.rotation_radius,self.robot['length'])
            if evidence['decision'].startswith('SKIPPED_'):
                self.velocity();scan.skip(now,evidence,pose,self.grid.visual_new*self.grid.res**2,self.scan_targets());self.tracker.phase='IDLE';self.diagnostic=scan.state+': '+scan.reason;self.write_initial_scan();return
            if evidence['decision']!='SCAN':self.velocity();self.diagnostic='INITIAL_SCAN_WAITING: '+evidence['reason'];return
            scan.start_geometry=evidence
            scan.begin(now,time.monotonic(),stamp(self.odom),pose,self.grid.visual_new*self.grid.res**2,self.scan_targets())
            self.initial_tracker.begin(pose[2],False);self.write_initial_scan()
        if not turn_safe[here[1],here[0]]:
            self.velocity();scan.fail(now,'rotation swept footprint no longer safe');self.diagnostic=scan.state+': '+scan.reason;return
        if scan.stop_rotation(now):
            self.velocity();self.observation_barrier.arm(ros_now,now,require_new=True)
        self.tracker.phase='INITIAL_SCAN_'+scan.state
        twist=self.odom.twist.twist;speed=math.hypot(twist.linear.x,twist.linear.y);omega=twist.angular.z
        if scan.state=='ROTATING':
            if getattr(self,'initial_resume',False):
                self.initial_tracker.w=max(-scan.rate,min(scan.rate,omega));self.initial_resume=False
            remaining=max(0.,abs(scan.angle)-scan.progress)
            # Existing 0.8 rad/s² slew plus a braking-speed envelope; keep
            # a small nonzero terminal cap until measured full-turn progress.
            self.initial_tracker.max_yaw_rate=min(scan.rate,math.sqrt(2*.8*max(remaining,.04)))
            self.initial_tracker.observe_yaw=pose[2]+math.copysign(3*math.pi/4,scan.angle)
            self.initial_tracker.phase='FINAL_ALIGN'
            # Before starting, retain the existing full-speed stop check. Once
            # rotating with zero linear command, base-point lateral velocity is
            # not residual forward travel. Use measured longitudinal feedback,
            # while keeping a physical rotational-speed envelope and clearance.
            if speed>abs(omega)*self.rotation_radius+.07:
                self.velocity();scan.fail(now,'unexpected translation outside rotational velocity envelope');return
            gate_speed=speed if scan.progress<.04 else abs(scan.forward_speed)
            _,w=self.initial_tracker.step(pose,None,True,gate_speed,getattr(self,'control_step_dt',.1));self.velocity(0.,w)
        elif scan.state=='SETTLING':
            self.velocity();latest=self.observation_barrier.diagnostic().get('latest') or {}
            ready=self.observation_barrier.ready(ros_now,self.grid.last_scan,now)
            if scan.complete(now,pose,speed,omega,latest.get('pair',-1.),ready):
                self.tracker.phase='IDLE';self.diagnostic='INITIAL_SCAN_DONE: plan from actual final yaw';self.write_initial_scan()
        self.diagnostic='INITIAL_SCAN_'+scan.state+': '+scan.reason

    def log_decision(self,ros_now,pose):
        super().log_decision(ros_now,pose)
        if self.initial_scan.enabled and self.initial_scan.first_nbv is None and self.current is not None:
            self.initial_scan.first_nbv=dict(stamp=ros_now,pose=list(pose),cell=list(self.current.cell),yaw=self.current.yaw,action=self.current.action,coverage_m2=self.grid.visual_new*self.grid.res**2,targets=self.scan_targets())
            self.write_initial_scan()

    def start(self,req,res):
        was_running=self.enabled and self.autonomous;result=super().start(req,res)
        if result.success and (not was_running or not self.initial_scan.once):
            from initial_scan import InitialScan
            self.initial_scan=InitialScan(self.planner.cfg.get('initial_scan',{}),self.max_yaw_rate)
        return result

    def on_goal(self,message):
        if self.initial_scan.pending:
            self.initial_scan.enabled=False;self.initial_scan.state='DISABLED';self.initial_scan.reason='manual goal override';self.velocity();self.write_initial_scan()
        return super().on_goal(message)

    def stop(self,req,res):
        if self.initial_scan.pending:self.initial_scan.fail(self.execution_now(),'user stop');self.write_initial_scan()
        return super().stop(req,res)

    def tick_clearance_recovery(self):
        recovery=getattr(self,'clearance_recovery',None)
        model=getattr(getattr(self,'grid',None),'footprint',None)
        if recovery is None or model is None or self.current is not None or not self.autonomous or not self.enabled or not self.healthy or self.odom is None:return False
        if getattr(self,'initial_scan',None) is not None and self.initial_scan.pending:return False
        wall=time.monotonic();ros_now=self.get_clock().now().nanoseconds*1e-9
        # Keep the same data/owner/attitude gates as normal motion. Let the
        # parent publish its usual zero command when any sensor is stale.
        if (wall-self.odom_wall>1. or wall-self.scan_wall>2. or abs(stamp(self.odom)-motion_camera_stamp(self,ros_now))>1.
            or abs(ros_now-stamp(self.odom))>1. or rotation(self.odom.pose.pose.orientation)[2,2]<.8
            or self.count_publishers(self.cmd_topic)>1):return False
        twist=self.odom.twist.twist;now=self.execution_now();pose=self.pose();previous=recovery.state
        command=recovery.step(self.grid,model,pose,math.hypot(twist.linear.x,twist.linear.y),twist.angular.z,now)
        if command is None:
            if previous!='IDLE':
                self.tracker.phase='IDLE';self.observation_barrier.arm(ros_now,now,require_new=True);self.last_plan=0.
            return False
        if command:
            from clearance_recovery import measured_drift_free
            if any(not measured_drift_free(self.grid,model,pose,twist.linear.x,twist.linear.y,w,extra=.02-model.margin) for w in (twist.angular.z,command)):
                command=0.;recovery.state='BLOCKED';recovery.reason='measured drift lacks body clearance during recovery stop'
        self.tracker.phase='CLEARANCE_RECOVERY'
        self.planner.state='CLEARANCE_RECOVERY' if recovery.state!='BLOCKED' else 'CLEARANCE_BLOCKED'
        self.planner.reason=recovery.reason
        self.diagnostic=('RECOVERING: ' if recovery.state!='BLOCKED' else 'BLOCKED: ')+recovery.reason
        # This one rotation-only command has the separate escape certificate:
        # body+2cm remains Free, inflation overlap decreases, stop arc is bounded.
        # Ordinary commands still use the full inflated rollout gate above.
        super().velocity(0.,command)
        token=(recovery.state,recovery.reason)
        if self.nbv_action_log and token!=self.clearance_logged:
            self.clearance_logged=token
            path=Path(self.nbv_action_log).with_suffix('.clearance_recovery.jsonl')
            with path.open('a') as stream:stream.write(json.dumps(dict(stamp=ros_now,state=recovery.state,reason=recovery.reason,pose=pose,target_yaw=recovery.target,command_yaw_rate=command,attempts=recovery.attempts))+'\n')
        return True

    def tick(self):
        if self.odom is not None and getattr(getattr(self,'grid',None),'footprint',None) is not None:self.grid.navigation_pose=self.pose()
        scan=getattr(self,'initial_scan',None)
        collector=getattr(self,'control_gc',None)
        if collector is not None:
            idle=(self.current is None and self.odom is not None and self.tracker.phase=='IDLE'
                  and not (scan is not None and scan.pending)
                  and getattr(self.clearance_recovery,'state','IDLE')=='IDLE')
            if idle:
                twist=self.odom.twist.twist
                idle=math.hypot(twist.linear.x,twist.linear.y)<.03 and abs(twist.angular.z)<.04
            collector.maintain(idle,self.velocity)
        if scan is not None and scan.pending and scan.state!='WAITING' and not self.enabled:scan.fail(self.execution_now(),self.last_fault or 'navigation disabled')
        if scan is not None and self.autonomous and self.enabled:scan.monitor(self.execution_now(),time.monotonic())
        if scan is not None and scan.failed and not scan.terminal_written:
            self.enabled=False;self.velocity();self.diagnostic=scan.state+': '+scan.reason;self.write_initial_scan();scan.terminal_written=True
        # Preserve only fresh measured stability across image/scan waits. The
        # parent still executes its unchanged zero-command safety gate first.
        keep=(self.planner.cfg.get('efficiency_fix_enabled',False) and self.current is not None
            and self.tracker.phase=='LOOK' and self.odom is not None
            and time.monotonic()-self.odom_wall<=1.
            and abs(self.get_clock().now().nanoseconds*1e-9-stamp(self.odom))<=1.)
        action=self.current
        saved=(self.look_stability.anchor,self.look_stability.stamp,self.look_stability.reason,self.settle) if keep else None
        if self.odom is not None:
            twist=self.odom.twist.twist
            self.planner.motion_state=(math.hypot(twist.linear.x,twist.linear.y),twist.angular.z)
        if self.tick_clearance_recovery():return
        super().tick()
        if (saved is not None and self.current is action and self.tracker.phase=='LOOK'
            and self.look_stability.anchor is None and self.settle is None
            and self.diagnostic.startswith('BLOCKED: stale')):
            self.look_stability.anchor,self.look_stability.stamp,self.look_stability.reason,self.settle=saved

    def accept_scout_odometry(self,message):
        """SCOUT model-pose continuity; reject faults before changing live pose."""
        from odometry_guard import message_pose,continuity
        if getattr(self,'odometry_fault_latched',False) or message.header.frame_id!=self.frame:return False
        ros_now=self.get_clock().now().nanoseconds*1e-9;new_stamp=stamp(message)
        previous=self.odom;event=None
        try:
            pose=message_pose(message)
            if previous is not None:
                event=continuity(self.pose(),stamp(previous),pose,new_stamp,ros_now,self.max_speed,self.max_yaw_rate)
                if not event['accept']:
                    if event['fault']:self.odometry_fault(event)
                    return False
        except ValueError as error:
            self.odometry_fault(dict(kind='invalid_pose',stamp=new_stamp,reason=str(error)));return False
        # The normal attitude stop remains mandatory. A rejected packet never
        # becomes the current pose, TF/map input, or a travelled-distance sample.
        if rotation(message.pose.pose.orientation)[2,2]<.85:
            self.odometry_fault(dict(kind='unsafe_attitude',stamp=new_stamp,reason='unsafe roll/pitch'));return False
        wall=time.monotonic()
        if wall-getattr(self,'odom_owner_checked',-math.inf)>=1.:
            self.odom_owner_checked=wall
            owners=self.count_publishers(self.robot['odom_topic'])
            if owners>1:
                self.odometry_fault(dict(kind='multiple_publishers',stamp=new_stamp,publishers=owners));return False
        self.odom=message;self.odom_wall=wall
        if event is not None and self.healthy:self.distance+=event['step_m']
        self.last_pose=pose
        if event is not None and event['kind']=='gap':self.log_odometry_event(event)
        return True

    def log_odometry_event(self,event):
        self.odometry_diagnostic=dict(event,source=self.odometry_source)
        if self.nbv_action_log:
            path=Path(self.nbv_action_log).with_suffix('.odometry.jsonl')
            with path.open('a') as stream:stream.write(json.dumps(self.odometry_diagnostic)+'\n')

    def odometry_fault(self,event):
        self.odometry_fault_latched=True
        self.log_odometry_event(event)
        self.enabled=False;self.healthy=False
        reason=('odometry fault: '+event['kind']+'; source='+self.odometry_source+
            ('; step=%.3fm dt=%.3fs limit=%.3fm'%(event['step_m'],event['dt_s'],event['max_step_m']) if 'step_m' in event else '')+
            '; restart required after checking source/clock')
        self.abort(reason)
        self.planner.state='ODOMETRY_FAULT';self.planner.reason=reason
        self.diagnostic='BLOCKED: '+reason

    def on_odom(self,message):
        if getattr(self,'odometry_source',None)=='gazebo_model_pose_3d':
            self.record_age('odom_input',stamp(message))
            if not self.accept_scout_odometry(message):return
        else:super().on_odom(message)
        scan=getattr(self,'initial_scan',None)
        if scan is not None and self.odom is message and self.initial_scan.pending:
            if not self.enabled and scan.state!='WAITING':scan.fail(self.execution_now(),self.last_fault or 'navigation disabled')
            elif abs(self.get_clock().now().nanoseconds*1e-9-stamp(message))<=1.:
                twist=message.twist.twist
                scan.observe(stamp(message),self.pose(),math.hypot(twist.linear.x,twist.linear.y),twist.angular.z,self.execution_now(),self.grid.visual_new*self.grid.res**2,self.scan_targets())
        if (getattr(self.planner,'cfg',{}).get('efficiency_fix_enabled',False)
            and self.current is not None and self.tracker.phase=='LOOK' and self.odom is message
            and abs(self.get_clock().now().nanoseconds*1e-9-stamp(message))<=1.):
            self.look_stability.update(stamp(message),self.pose())

    def install_navigation_path(self,path):
        old=getattr(self,'visual_path',[]);tracker=getattr(self,'tracker',None)
        preserve=(bool(old) and bool(path) and tuple(old[-1])==tuple(path[-1]) and getattr(tracker,'phase',None)=='FOLLOW')
        super().install_navigation_path(path)
        if tracker is not None:tracker.preserve_follow=preserve

    def abort(self,reason):
        from nbv_planner import NBVPlanner
        if self.current is not None and not self.autonomous and isinstance(self.planner,NBVPlanner):
            # A fixed/manual task has no NBV history transaction to finalize.
            self.record_outcome(False,reason);self.trace_execution('abort',reason=reason)
            self.current=None;self.path=[];self.tracker.phase='IDLE';self.failures+=1
            self.diagnostic=self.last_fault=reason;self.last_plan=time.monotonic();self.velocity();return
        if self.planner.cfg.get('efficiency_fix_enabled',False) and reason.startswith('productive_preemption:') and self.current is not None:
            # This is neither a reached goal nor an execution failure. Evidence
            # already came from real transit frames; do not claim a LOOK frame.
            self.record_outcome(False,reason);self.feedback_current(False,reason)
            self.trace_execution('productive_preemption',reason=reason)
            self.current=None;self.path=[];self.tracker.phase='IDLE'
            self.diagnostic=reason;self.last_plan=time.monotonic();self.velocity();return
        super().abort(reason)

    def on_navigation_view(self,message,key):
        manager=getattr(self.planner,'room_manager',None)
        if manager is None or not self.planner.cfg.get('vlm_multimodal_enabled',False) or message.header.frame_id!='odom':return
        if not hasattr(manager,'world_paths'):manager.world_paths={}
        manager.world_paths[key]=[(float(p.pose.position.x),float(p.pose.position.y)) for p in message.poses]
    def on_observation_map(self,message):
        manager=getattr(self.planner,'room_manager',None)
        if manager is None or not self.planner.cfg.get('vlm_multimodal_enabled',False):return
        if message.info.width<=0 or message.info.height<=0 or len(message.data)!=message.info.width*message.info.height:return
        manager.thermal_observation=dict(values=np.asarray(message.data,np.int8).reshape(message.info.height,message.info.width).copy(),stamp=stamp(message),frame_id=message.header.frame_id,resolution=message.info.resolution,origin=[message.info.origin.position.x,message.info.origin.position.y])
    def filter_self(self,points,local):
        r=self.robot;x,y,z=local.T;pad=.008
        inside=(abs(x)<r['length']/2+pad)&(abs(y)<r['width']/2+pad)&(abs(z)<r['height']/2+pad)
        xs=(-r['wheelbase']/2,r['wheelbase']/2)
        wheel_z=r.get('wheel_vertical_offset',r['wheel_radius']-r['base_height'])
        for sign in (-1,1):
            for wx in xs:
                inside|=((x-wx)**2+(z-wheel_z)**2<(r['wheel_radius']+pad)**2)&(abs(y-sign*r['wheel_separation']/2)<r['wheel_width']+pad)
        return points[~inside]
    def process_scan(self):
        if not getattr(self,'async_mapping',False):return super().process_scan()
        if self.map_future is not None:
            if not self.map_future.done():return
            try:
                work,diagnostic,milliseconds=self.map_future.result();commit_geometry(self.grid,work)
                points,origin,m=self.map_input;self.scan_diagnostic=diagnostic
                self.record_age('geometry_commit',stamp(self.map_input[2]))
                self.scan_diagnostic['async_mapping_ms']=milliseconds;self.scan_wall=time.monotonic()
                self.visualization.on_scan(points,origin,stamp(m),header=m.header)
                # The isolated worker already bounds concurrency to one job.
                # An extra CPU-share sleep ages the committed scan beyond the
                # unchanged one-second image/odometry freshness gate.
                self.next_scan_wall=time.monotonic()
            except Exception as error:self.diagnostic='async scan/TF: '+str(error)
            finally:self.map_future=None;self.map_input=None
        if not self.healthy or not self.pending_scans or time.monotonic()<self.next_scan_wall:return
        m=next((m for m in reversed(self.pending_scans) if self.tf.can_transform(self.frame,self.lidar_frame,Time.from_msg(m.header.stamp)) and self.tf.can_transform(self.body,self.frame,Time.from_msg(m.header.stamp))),None)
        if m is None:return
        while self.pending_scans and stamp(self.pending_scans[0])<=stamp(m):self.pending_scans.popleft()
        try:
            tf=self.tf.lookup_transform(self.frame,self.lidar_frame,Time.from_msg(m.header.stamp));p=tf.transform.translation;origin=np.array([p.x,p.y,p.z]);points=cloud_points(m);points=points[np.isfinite(points).all(axis=1)]
            body=self.tf.lookup_transform(self.body,self.frame,Time.from_msg(m.header.stamp));b=body.transform.translation;local=points@rotation(body.transform.rotation).T+np.array([b.x,b.y,b.z]);points=self.filter_self(points,local)
            if self.hybrid is not None:self.hybrid.lidar(points,origin,stamp(m))
            if self.imus and len(self.up_samples)<20:
                imu=min(self.imus,key=lambda i:abs(stamp(i)-stamp(m)));a=imu.linear_acceleration;w=imu.angular_velocity;acc=np.array([a.x,a.y,a.z])
                if abs(stamp(imu)-stamp(m))<.025 and 8.8<np.linalg.norm(acc)<10.8 and np.linalg.norm([w.x,w.y,w.z])<.1:
                    ti=self.tf.lookup_transform(self.frame,imu.header.frame_id,Time.from_msg(m.header.stamp));up=rotation(ti.transform.rotation)@acc;self.up_samples.append(up/np.linalg.norm(up));mean=np.mean(self.up_samples,axis=0);self.grid.ground.imu_up=mean/np.linalg.norm(mean)
            self.map_input=(points,origin,m);self.map_future=self.map_executor.submit(integrate_snapshot,geometry_input(self.grid),points[::2],origin,stamp(m),self.mapping_max_range,backend=self.geometry_backend)
        except Exception as error:self.diagnostic='scan/TF: '+str(error)
    def destroy_node(self):
        if getattr(self,'control_gc',None) is not None:self.control_gc.close()
        if getattr(self,'async_nbv',None) is not None:self.async_nbv.close()
        if getattr(self,'hybrid',None) is not None:self.hybrid.close()
        if hasattr(self,'map_executor'):self.map_executor.shutdown(wait=True,cancel_futures=True)
        return super().destroy_node()
    def on_scan(self,m):
        self.record_age('lidar_input',stamp(m))
        if not hasattr(self,'raw'):self.raw=[]
        self.raw.append(m);self.raw=self.raw[-4:]
    def retry_raw(self):
        for m in reversed(self.raw):
            if not self.tf.can_transform(self.frame,m.header.frame_id,Time.from_msg(m.header.stamp)):continue
            try:
                tf=self.tf.lookup_transform(self.frame,m.header.frame_id,Time.from_msg(m.header.stamp));p=tf.transform.translation;raw=cloud_points(m);raw=raw[np.isfinite(raw).all(axis=1)];points=raw@rotation(tf.transform.rotation).T+np.array([p.x,p.y,p.z])
                header=Header();header.stamp=m.header.stamp;header.frame_id=self.frame
                super().on_scan(create_cloud_xyz32(header,points.astype(np.float32)));self.raw=[];break
            except Exception as e:self.diagnostic='raw cloud/TF: '+str(e)
def main():
    rclpy.init();n=ScoutActiveNode()
    from control_executor import ControlPriorityExecutor
    executor=ControlPriorityExecutor(n) if n.command_lease else None
    if executor is not None:executor.add_node(n)
    try:
        if executor is not None:executor.spin()
        else:rclpy.spin(n)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        if executor is not None:executor.shutdown()
        try:
            n.log_pending_action()
            if n.initial_scan.pending:n.initial_scan.fail(n.execution_now(),'run ended before initial scan evidence completed')
            n.write_initial_scan()
            if rclpy.ok():n.velocity()
        except Exception:
            if rclpy.ok():raise
        n.footprint_recorder.close()
        n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
