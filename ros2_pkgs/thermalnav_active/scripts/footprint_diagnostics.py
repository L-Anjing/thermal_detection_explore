"""Opt-in, bounded, read-only map provenance. No command or map mutation.

Transparent integration/display observers preserve original calls/return values.
Only a constructor registration is added to the running node. SQLite holds
compressed scan evidence; no per-frame files, RGB, GT or inferred-Free data.
"""
import io,json,math,queue,sqlite3,threading
from collections import deque
from pathlib import Path
import numpy as np


def stamp(m):return m.header.stamp.sec+m.header.stamp.nanosec*1e-9

def xyz(m):
    fields={f.name:f for f in m.fields};endian='>' if m.is_bigendian else '<'
    if not all(k in fields and fields[k].datatype==7 for k in ('x','y','z')):return np.empty((0,3))
    return np.stack([np.ndarray((m.height,m.width),dtype=endian+'f4',buffer=m.data,offset=fields[k].offset,strides=(m.row_step,m.point_step)).ravel() for k in ('x','y','z')],axis=1)

def pose(m):
    p=m.pose.pose.position;q=m.pose.pose.orientation
    return dict(stamp=stamp(m),frame=m.header.frame_id,child=m.child_frame_id,position=[p.x,p.y,p.z],quaternion=[q.x,q.y,q.z,q.w])

def transform(m):
    t=m.transform.translation;q=m.transform.rotation
    return dict(stamp=stamp(m),parent=m.header.frame_id,child=m.child_frame_id,translation=[t.x,t.y,t.z],quaternion=[q.x,q.y,q.z,q.w])


def integration_observer(original,recorder):
    def observed(points,origin,t,*args,**kwargs):
        recorder.pending=None
        if t<=recorder.limit:
            try:recorder.pending=recorder.before(points,origin,t)
            except Exception:recorder.errors+=1
        result=original(points,origin,t,*args,**kwargs)
        if recorder.pending is not None:
            try:recorder.after(recorder.node.grid,result)
            except Exception:recorder.errors+=1;recorder.pending=None
        return result
    return observed


class FootprintRecorder:
    def __init__(self,node,path,limit_seconds=420.):
        self.node=node;self.enabled=bool(path);self.pending=None;self.errors=0;self.dropped=0
        if not self.enabled:return
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.limit=limit_seconds;self.raw=deque(maxlen=64);self.registered=deque(maxlen=24);self.lio=deque(maxlen=64);self.joints=deque(maxlen=64)
        self.jobs=queue.Queue(maxsize=4);self.thread=threading.Thread(target=self.writer,daemon=True);self.thread.start()
        from sensor_msgs.msg import PointCloud2,JointState
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String
        from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy
        self.subs=[node.create_subscription(PointCloud2,'/robot0/lidar_points/points',self.raw.append,qos_profile_sensor_data),node.create_subscription(PointCloud2,'/cloud_registered',self.registered.append,qos_profile_sensor_data),node.create_subscription(Odometry,'/Odometry',self.lio.append,qos_profile_sensor_data),node.create_subscription(JointState,'/robot0/joint_states',self.joints.append,qos_profile_sensor_data),node.create_subscription(String,'/robot0/robot_description',self.description,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))]
        self.description_saved=False
        node.grid.integrate=integration_observer(node.grid.integrate,self)
        original_display=node.visualization.on_scan
        def observed_display(points,origin,t,*args,**kwargs):
            result=original_display(points,origin,t,*args,**kwargs)
            if self.pending is not None:
                try:
                    arrays,meta=self.pending
                    arrays['linefit_input']=np.asarray(points).copy()
                    arrays['linefit_labels']=node.visualization.surface.labels.copy()
                    meta['linefit']=dict(node.visualization.surface.diagnostic)
                    self.submit(meta,arrays)
                except Exception:self.errors+=1
                self.pending=None
            return result
        node.visualization.on_scan=observed_display

    def description(self,m):
        if not self.description_saved:
            self.submit(dict(event='robot_description',xml=m.data),{});self.description_saved=True

    def bounds(self,g,origin):
        # Watch the historic trigger even before the robot approaches it.
        a=g.cell((6.5,-1.5));b=g.cell(origin);r=math.ceil(2./g.res)
        return max(0,min(a[0],b[0])-r),max(0,min(a[1],b[1])-r),min(g.size,max(a[0],b[0])+r+1),min(g.size,max(a[1],b[1])+r+1)

    def voxels(self,g,b):
        x0,y0,x1,y1=b
        return np.array([(*v,e) for v,e in g.obstacle_voxels.items() if x0<=v[0]<x1 and y0<=v[1]<y1],np.float64).reshape(-1,4)

    def before(self,points,origin,t):
        n=self.node;g=n.grid;b=self.bounds(g,origin);x0,y0,x1,y1=b
        arrays=dict(nav_input=np.asarray(points).copy(),log_before=g.log[y0:y1,x0:x1].copy(),clearance_before=g.clearance[y0:y1,x0:x1].copy(),voxels_before=self.voxels(g,b))
        meta=dict(event='scan',stamp=t,bounds=b,grid_origin=g.origin,resolution=g.res,origin=list(origin),last_scan_before=g.last_scan,frames_before=g.frames,odom=None if n.odom is None else pose(n.odom),navigation_ground_method=g.ground.method,footprint_radius=n.radius,rotation_radius=n.rotation_radius,phase=n.tracker.phase,ground_normal_before=g.ground.normal.tolist(),ground_offset_before=g.ground.offset)
        from rclpy.time import Time
        when=Time(nanoseconds=int(round(t*1e9)))
        meta['tf']={}
        for parent,child in [('odom','robot0/lidar_link'),('odom','robot0/base'),('robot0/base','odom')]:
            try:meta['tf'][parent+'<-'+child]=transform(n.tf.lookup_transform(parent,child,when))
            except Exception as e:meta['tf'][parent+'<-'+child]=dict(error=str(e))
        for key,messages in [('raw_lidar',self.raw),('registered',self.registered)]:
            m=min(messages,key=lambda m:abs(stamp(m)-t)) if messages else None
            if m is not None:
                meta[key]=dict(stamp=stamp(m),delta_s=stamp(m)-t,frame=m.header.frame_id)
                # Exact matched raw scan where available; an unmatched scan is
                # explicitly marked, never silently treated as synchronized.
                arrays[key]=xyz(m).astype(np.float32)
        if self.lio:
            m=min(self.lio,key=lambda m:abs(stamp(m)-t));meta['fastlio']=pose(m)
        if self.joints:
            m=min(self.joints,key=lambda m:abs(stamp(m)-t));meta['joints']=dict(stamp=stamp(m),names=list(m.name),position=list(m.position))
        return arrays,meta

    def after(self,g,result):
        arrays,meta=self.pending;x0,y0,x1,y1=meta['bounds']
        arrays.update(log_after=g.log[y0:y1,x0:x1].copy(),clearance_after=g.clearance[y0:y1,x0:x1].copy(),support=g.ground_support[y0:y1,x0:x1].copy(),voxels_after=self.voxels(g,meta['bounds']))
        ground,obstacle,uncertain,_=g.ground.classify(arrays['nav_input'],np.array(meta['origin']),g.height,False)
        arrays.update(nav_ground=ground,nav_obstacle=obstacle,nav_uncertain=uncertain)
        meta.update(result=result,ground_normal=g.ground.normal.tolist(),ground_offset=g.ground.offset,ground_ready=g.ground.ready,imu_up=None if g.ground.imu_up is None else g.ground.imu_up.tolist(),frames_after=g.frames)

    def submit(self,meta,arrays):
        try:self.jobs.put_nowait((meta,arrays))
        except queue.Full:self.dropped+=1

    def writer(self):
        try:
            db=sqlite3.connect(self.path);db.execute('CREATE TABLE IF NOT EXISTS frames (id INTEGER PRIMARY KEY, stamp REAL, meta TEXT, arrays BLOB)')
            while True:
                job=self.jobs.get()
                if job is None:break
                meta,arrays=job;buf=io.BytesIO();np.savez_compressed(buf,**arrays)
                db.execute('INSERT INTO frames(stamp,meta,arrays) VALUES(?,?,?)',(meta.get('stamp'),json.dumps(meta),buf.getvalue()));db.commit()
            db.close()
        except Exception:self.errors+=1

    def close(self):
        if not self.enabled:return
        if not self.thread.is_alive():return
        try:
            self.jobs.put((dict(event='recorder_summary',errors=self.errors,dropped=self.dropped),{}),timeout=1.)
            self.jobs.put(None,timeout=1.)
        except queue.Full:self.errors+=1
        self.thread.join(timeout=10.)
