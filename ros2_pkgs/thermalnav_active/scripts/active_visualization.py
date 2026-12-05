"""Read-only RViz outputs; persistent camera BEV is separate from navigation."""
import math
from collections import OrderedDict
import copy
from array import array
import time
import cv2
import numpy as np
from std_msgs.msg import String, ColorRGBA
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path, OccupancyGrid
from sensor_msgs.msg import PointCloud2, PointField, Image
from visualization_msgs.msg import Marker, MarkerArray
from rclpy.qos import QoSProfile, DurabilityPolicy
from active_core import line_safe
from ground_surface import SurfaceMap
from region_markers import region_markers


def overlay_marker(source):
    # Points/colors are read-only until immediate ROS serialization. Copy only
    # metadata the overlay changes, not tens of thousands of Point objects.
    result=copy.copy(source)
    result.scale=copy.copy(source.scale);result.color=copy.copy(source.color)
    result.lifetime=copy.copy(source.lifetime)
    return result


def cached_cell_points(visual,grid,namespace,cells,z):
    # Geometry is immutable for one grid transform. Bound the cache by current
    # grid dimensions and namespace; map resets/height changes replace it.
    cache=getattr(visual,'cell_point_cache',None)
    if cache is None:cache={};visual.cell_point_cache=cache
    token=(grid.size,grid.res,grid.origin,z)
    old=cache.get(namespace)
    table=old[1] if old is not None and old[0]==token else {}
    points=[]
    for cell in cells:
        point=table.get(cell)
        if point is None:point=visual.point(*grid.world(cell),z);table[cell]=point
        points.append(point)
    cache[namespace]=(token,table)
    return points


def voxel_debug_points(grid):
    """Read-only display packing; identical order/heights without per-point NumPy calls."""
    keys=[key for key,evidence in grid.obstacle_voxels.items() if evidence>=.8]
    if not keys:return np.empty((0,3))
    bins=np.asarray(keys,dtype=float);xy=grid.origin+(bins[:,:2]+.5)*grid.res
    z=grid.ground.ground_z(xy[:,0],xy[:,1])+(bins[:,2]+.5)*.1/grid.ground.normal[2]
    return np.column_stack((xy,z))


def project_scan(points, origin, R, K, width, height, max_range=7.):
    """Current registered returns inside the real optical frustum, z-buffered."""
    if len(points)==0:return np.empty((0,3))
    optical=(points-origin)@R
    valid=np.isfinite(optical).all(axis=1)&(optical[:,2]>.1)&(np.linalg.norm(optical,axis=1)<=max_range)
    indices=np.flatnonzero(valid);p=optical[valid]
    uv=p@K.T;uv=uv[:,:2]/uv[:,2,None]
    good=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    indices=indices[good];uv=uv[good].astype(int)
    if not len(indices):return np.empty((0,3))
    order=np.argsort(optical[indices,2],kind='stable')
    _,first=np.unique(uv[order,1]*width+uv[order,0],return_index=True)
    return points[indices[order[first]]]



def display_candidates(candidates, safe, limit=10):
    """Read-only rank/filter of planner outputs, one dot per valid position."""
    result=[];seen=set()
    for v in sorted(candidates,key=lambda v:v.utility,reverse=True):
        x,y=v.cell
        if v.cell in seen or not (0<=y<safe.shape[0] and 0<=x<safe.shape[1]) or not safe[y,x]:continue
        from path_navigation import segment_safe
        continuous=any(any(float(x)!=int(x) for x in c) for c in v.path)
        check=segment_safe if continuous else lambda a,b,s:line_safe(tuple(map(int,a)),tuple(map(int,b)),s)
        if any(not check(a,b,safe) for a,b in zip(v.path,v.path[1:])):continue
        seen.add(v.cell);result.append(v.cell)
        if len(result)>=limit:break
    return result


class ActiveVisualization:
    def __init__(self,node):
        self.node=node;self.scan=None;self.voxels=OrderedDict();self.projected=[];self.frusta={}
        self.surface=SurfaceMap(node.grid)
        self.camera_seen=np.zeros(node.grid.log.shape,bool)
        self.near_field_stats=dict(enabled=False)
        self.inferred=np.zeros(node.grid.log.shape,bool);self.inferred_stamp=-1.;self.inferred_display_cells=0
        self.camera_history=np.full(node.grid.log.shape,-1,np.int8)
        retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.description=node.create_publisher(String,'/thermalnav/robot_description',retained)
        self.description_sub=node.create_subscription(String,'/robot0/robot_description',self.on_description,retained)
        self.cloud=node.create_publisher(PointCloud2,'/thermalnav/lio_registered_map',retained)
        self.ground_clouds={key:node.create_publisher(PointCloud2,'/thermalnav/'+key,retained) for key in ('ground_points','nonground_points','uncertain_points','obstacle_voxels')}
        self.ground_points={}
        self.camera_cloud=node.create_publisher(PointCloud2,'/thermalnav/camera_projected_cloud',retained)
        self.camera_map=node.create_publisher(OccupancyGrid,'/thermalnav/camera_bev',retained)
        self.surface_map=node.create_publisher(OccupancyGrid,'/thermalnav/ground_surface',retained)
        self.inferred_map=node.create_publisher(OccupancyGrid,'/thermalnav/camera_inferred',retained)
        self.markers=node.create_publisher(MarkerArray,'/thermalnav/markers',retained)
        self.main_markers=node.create_publisher(MarkerArray,'/thermalnav/exploration_markers',retained)
        self.async_regions=bool(getattr(getattr(node,'planner',None),'cfg',{}).get('nbv_async',False))
        self.room_debug=node.create_publisher(MarkerArray,'/thermalnav/region_metadata' if self.async_regions else '/thermalnav/room_debug',retained)
        self.region_labels=node.create_publisher(Image,'/thermalnav/region_labels',retained) if self.async_regions else None
        self.trajectory=node.create_publisher(Path,'/thermalnav/trajectory',retained)
        self.trajectory_3d=node.create_publisher(Path,'/thermalnav/trajectory_3d',retained)
        self.orientation=node.create_publisher(PoseStamped,'/thermalnav/orientation',10)
        self.trace=[];self.old_ids=set();self.main_old_ids=set();self.scan_header=None
        self.camera_map_stats={}

    def on_description(self,msg):
        out=String()
        out.data=msg.data.replace('file:///legged_ws/install/share/go2_description/meshes/','package://go2_description/meshes/')
        self.description.publish(out)

    def reset(self):
        self.scan=None;self.voxels.clear();self.projected=[];self.frusta.clear();self.trace=[]
        self.surface=SurfaceMap(self.node.grid)
        self.camera_seen=np.zeros(self.node.grid.log.shape,bool)
        self.inferred=np.zeros(self.node.grid.log.shape,bool);self.inferred_stamp=-1.;self.inferred_display_cells=0
        self.camera_history.fill(-1);self.scan_header=None

    def on_scan(self,points,origin,stamp,header=None):
        self.scan=(points.copy(),origin.copy(),stamp);self.scan_header=copy.deepcopy(header)
        g=self.node.grid
        labels=self.surface.update(points,origin,g)
        self.surface.diagnostic["scan_stamp"]=stamp
        self.ground_points=dict(ground_points=points[labels==1],nonground_points=points[labels==0],uncertain_points=points[labels<0])
        # Bounded display-only accumulation: never used as clearing rays.
        key=np.floor(points/.15).astype(np.int32)
        _,idx=np.unique(key,axis=0,return_index=True)
        for i in idx:self.voxels[tuple(key[i])]=points[i].copy()
        while len(self.voxels)>80000:self.voxels.popitem(last=False)

    def on_pair(self,transforms,commit=True):
        if self.scan is None:return
        points,lidar_origin,stamp=self.scan
        if any(abs(stamp-(img.header.stamp.sec+img.header.stamp.nanosec*1e-9))>.25 for _,img,*_ in transforms):return
        visible=[];occupancy=self.node.grid.occupancy()
        inferred=np.zeros(self.node.grid.log.shape,bool);visible_now=np.zeros(self.node.grid.log.shape,bool)
        for i,img,origin,R,K,info in transforms:
            measured=project_scan(points,origin,R,K,info.width,info.height)
            visible.append(measured)
            ground_visible=self.surface.camera_cells(self.node.grid,origin,R,K,info.width,info.height)
            visible_now |= ground_visible
            if commit:
                from near_field import coverage_components,body_from_view
                view=getattr(self.node,'views',{}).get(i)
                body_pose=body_from_view(origin,R,view) if view is not None else None
                model=coverage_components(self.node.grid,origin,R,K,info.width,info.height,body_pose,occupancy)
                sector,footprint=model['near'],model['footprint']
                if getattr(self.node.grid,'near_field_cfg',{}).get('enabled',False):
                    ground_visible=np.zeros(self.node.grid.log.shape,bool)
                    for x,y in model['far']:ground_visible[y,x]=True
                for x,y in sector|footprint|model['far']:
                    self.camera_seen[y,x]=True;self.camera_history[y,x]=0
                self.near_field_stats=dict(enabled=getattr(self.node.grid,'near_field_cfg',{}).get('enabled',False),**model['geometry'],sector_cells=len(sector),footprint_cells=len(footprint),far_cells=len(model['far']),image_stamp=img.header.stamp.sec+img.header.stamp.nanosec*1e-9,definition='analytic TF/height-band near-field bridge; same dense band coverage as NBV')
                self.camera_seen |= ground_visible
                # Actual visible occupied returns retain wall/object boundaries.
                cells=np.floor((measured[:,:2]-self.node.grid.origin)/self.node.grid.res).astype(int)
                inside=(cells>=0).all(axis=1)&(cells<self.node.grid.size).all(axis=1);cells=cells[inside]
                if len(cells):
                    occupied=occupancy[cells[:,1],cells[:,0]]==100
                    self.camera_seen[cells[occupied,1],cells[occupied,0]]=True
            self.frusta[i]=(origin.copy(),R.copy(),K.copy(),info.width,info.height)
        self.projected=np.concatenate(visible,axis=0)
        self.inferred=inferred&~visible_now&~self.camera_seen
        self.inferred_stamp=min(img.header.stamp.sec+img.header.stamp.nanosec*1e-9 for _,img,*_ in transforms)
        self.refresh_camera_history()

    def refresh_camera_history(self):
        g=self.node.grid;support=np.isfinite(self.surface.height)
        # Surface observation and collision clearance intentionally have
        # different semantics: support never writes geometry Free.
        fresh=self.camera_seen&(self.camera_history<0)
        self.camera_history[fresh&support]=0
        self.camera_history[self.camera_seen&(g.log>=2.8)]=100
        self.camera_history[self.camera_seen&support&(g.log<=-2.8)]=0

    def point(self,x,y,z):return Point(x=float(x),y=float(y),z=float(z))

    def publish_trajectory(self,now):
        # The main view is a 2D floor overlay. Raw odometry Z can fall below
        # the opaque BEV after LIO height drift; preserve it on the debug topic.
        path=Path();path.header.frame_id=self.node.frame;path.header.stamp=now
        if self.trajectory_3d.get_subscription_count():
            path.poses=self.trace;self.trajectory_3d.publish(path)
        planar=Path();planar.header=path.header
        height=self.node.grid.floor+.14;previous=getattr(self,'planar_cache',{});current={};poses=[]
        for source in self.trace:
            item=previous.get(id(source))
            if item is None or item[0] is not source or item[1]!=height:
                projected=copy.copy(source);projected.pose=copy.copy(source.pose)
                projected.pose.position=copy.copy(source.pose.position);projected.pose.position.z=height
                item=(source,height,projected)
            current[id(source)]=item;poses.append(item[2])
        self.planar_cache=current;planar.poses=poses
        self.trajectory.publish(planar)

    def publish_camera_map(self,stamp):
        """Publish accepted observations immediately, independently of debug IO."""
        begin=time.perf_counter();g=self.node.grid
        m=OccupancyGrid();m.header.frame_id=self.node.frame;m.header.stamp=stamp
        m.info.resolution=g.res;m.info.width=m.info.height=g.size
        m.info.origin.position.x=m.info.origin.position.y=g.origin;m.info.origin.position.z=g.floor+.015;m.info.origin.orientation.w=1.
        # Signed int8 buffer bypasses slow per-cell Python integer validation.
        m.data=array('b',self.camera_history.tobytes());self.camera_map.publish(m)
        self.camera_map_stats=dict(publish_ms=(time.perf_counter()-begin)*1000.,image_stamp=stamp.sec+stamp.nanosec*1e-9)
        if hasattr(self.node,'get_clock'):self.camera_map_stats['source_age_seconds']=self.node.get_clock().now().nanoseconds*1e-9-self.camera_map_stats['image_stamp']

    def publish_cloud(self,pub,points,header):
        if pub.get_subscription_count()==0:return
        xyz=np.asarray(points,dtype='<f4').reshape(-1,3)
        m=PointCloud2();m.header=header;m.height=1;m.width=len(xyz)
        m.fields=[PointField(name=k,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,k in enumerate(('x','y','z'))]
        m.point_step=12;m.row_step=12*m.width;m.is_dense=True;m.data=xyz.tobytes();pub.publish(m)

    def publish_rooms(self,now):
        manager=getattr(self.node.planner,'room_manager',None)
        if not self.room_debug.get_subscription_count():return
        current=getattr(self.node,'current',None)
        self.room_debug.publish(region_markers(self.node.grid,manager,now,self.node.frame,
            destination=None if current is None else current.cell,geometry=not getattr(self,'async_regions',False)))
        if getattr(self,'async_regions',False) and manager is not None and manager.topology.labels is not None:
            g=self.node.grid;image=Image();image.header.frame_id=self.node.frame;image.header.stamp=now
            image.height=image.width=g.size;image.encoding='32SC1';image.is_bigendian=False;image.step=4*g.size
            image.data=array('B',np.where(g.log<=-.8,manager.topology.labels,0).astype('<i4').tobytes());self.region_labels.publish(image)

    def publish(self):
        n=self.node;g=n.grid
        debug=self.markers.get_subscription_count()>0
        main_layers={'camera_observed_history','observed_history','candidates','selected','selected_orientation','selected_frontier'}
        msg=MarkerArray();ids=set();now=getattr(n,'publication_stamp',None) or n.get_clock().now().to_msg()
        self.publish_rooms(now)
        def marker(ns,kind,color,id=0):
            m=Marker();m.header.frame_id=n.frame;m.header.stamp=now;m.ns=ns;m.id=id
            m.type=kind;m.action=Marker.ADD;m.pose.orientation.w=1.
            m.color.r,m.color.g,m.color.b,m.color.a=map(float,(*color,1.))
            msg.markers.append(m);ids.add((ns,id));return m
        def points(ns,kind,cells,color,size,z):
            m=marker(ns,kind,color);m.scale.x=m.scale.y=m.scale.z=size
            if debug or ns in main_layers:
                m.points=cached_cell_points(self,g,ns,cells,z) if ns in ('camera_bev_grid','observed_history','camera_observed_history') else [self.point(*g.world(c),z) for c in cells]
            else:m.points=[]
            return m
        self.refresh_camera_history()
        background=marker('unknown_extent',Marker.CUBE,(.5,.5,.5))
        background.pose.position=self.point(0.,0.,g.floor-.05)
        background.scale.x=background.scale.y=g.size*g.res;background.scale.z=.004;background.color.a=.18
        hy,hx=np.where(self.camera_history>=0)
        raster=points('camera_bev_grid',Marker.CUBE_LIST,zip(hx.tolist(),hy.tolist()),(.9,.9,.9),g.res,g.floor+.015)
        raster.scale.z=.008
        if not hasattr(self,'history_colors'):self.history_colors=(ColorRGBA(r=.12,g=.12,b=.12,a=1.),ColorRGBA(r=.9,g=.9,b=.9,a=1.))
        raster.colors=[self.history_colors[0] if self.camera_history[y,x]==100 else self.history_colors[1] for x,y in zip(hx,hy)] if debug else []
        occ=g.occupancy();neighbor=cv2.dilate((occ<0).astype(np.uint8),np.ones((3,3),np.uint8))
        y,x=np.where((occ==0)&(neighbor>0));frontier=list(zip(x.tolist(),y.tolist()))
        points('raw_frontier_boundary',Marker.POINTS,frontier,(1.,.45,.1),g.res*.8,g.floor+.06)
        cy,cx=np.where(g.covered)
        observed=points('observed_history',Marker.CUBE_LIST,zip(cx.tolist(),cy.tolist()),(.15,.7,.35),g.res*.95,g.floor+.08)
        observed.scale.z=.012;observed.color.a=.32
        oy,ox=np.where(g.covered&(occ==100))
        obstacle=points('observed_live_obstacles',Marker.CUBE_LIST,list(zip(ox.tolist(),oy.tolist())),(1.,.15,.1),g.res*.95,g.floor+.12)
        obstacle.scale.z=.03
        sy,sx=np.where(self.camera_seen&(self.camera_history<0))
        uncertain_seen=points('camera_observed_history',Marker.CUBE_LIST,zip(sx.tolist(),sy.tolist()),(.15,.65,.65),g.res*.98,g.floor+.06)
        uncertain_seen.scale.z=.008;uncertain_seen.color.a=.22
        # on_pair already requires measured anchors and a supported surface or
        # a confident ground plane. Requiring a measured height here would erase
        # precisely the blind-zone cells this separate inference layer describes.
        active_inferred=self.inferred&~self.camera_seen&(occ!=100)
        if now.sec+now.nanosec*1e-9-self.inferred_stamp>.75:active_inferred[:]=False
        self.inferred_display_cells=int(active_inferred.sum())
        iy,ix=np.where(active_inferred)
        completion=points('near_field_inferred',Marker.CUBE_LIST,list(zip(ix.tolist(),iy.tolist())),(.25,.55,.85),g.res*.98,g.floor+.045)
        completion.scale.z=.008;completion.color.a=.45
        candidates=getattr(n.planner,'candidates',[])
        safe=g.safe(n.radius)
        main_cells=display_candidates(candidates,safe) if n.current else []
        main_views=[];per_cell={}
        if n.current:
            for v in sorted(candidates,key=lambda v:v.utility,reverse=True):
                if v.cell not in main_cells or per_cell.get(v.cell,0)>=2:continue
                if any(v.cell==old.cell and abs(math.atan2(math.sin(v.yaw-old.yaw),math.cos(v.yaw-old.yaw)))<.2 for old in main_views):continue
                main_views.append(v);per_cell[v.cell]=per_cell.get(v.cell,0)+1
                if len(main_views)>=10:break
        points('candidates',Marker.SPHERE_LIST,sorted(set(v.cell for v in candidates)),(.2,.8,1.),.18,g.floor+.16)
        for i,v in enumerate(n.planner.sequence):
            m=marker('viewpoint_sequence',Marker.ARROW,(.4,.65,1.),i);wx,wy=g.world(v.cell)
            m.scale.x=.035;m.scale.y=.09;m.scale.z=.13
            m.points=[self.point(wx,wy,g.floor+.23),self.point(wx+.5*math.cos(v.yaw),wy+.5*math.sin(v.yaw),g.floor+.23)]
        if n.current:
            v=n.current;wx,wy=g.world(v.cell)
            points('selected',Marker.SPHERE_LIST,[v.cell],(1.,.7,0.),.3,g.floor+.2)
            m=marker('selected_orientation',Marker.ARROW,(1.,.7,0.));m.scale.x=.06;m.scale.y=.15;m.scale.z=.2
            m.points=[self.point(wx,wy,g.floor+.3),self.point(wx+.8*math.cos(v.yaw),wy+.8*math.sin(v.yaw),g.floor+.3)]
            # Associate the chosen viewpoint with its nearest raw geometry frontier.
            if frontier:
                closest=min(frontier,key=lambda c:math.dist(c,v.cell))
                points('selected_frontier',Marker.SPHERE_LIST,[closest],(1.,.25,.05),.26,g.floor+.22)
        for i,(origin,R,K,w,h) in (self.frusta.items() if debug else []):
            m=marker('camera_frustum',Marker.LINE_LIST,(.1,1.,.3) if i==0 else (1.,.2,.8),i);m.scale.x=.025
            rays=[np.linalg.inv(K)@np.array([u,v,1.]) for u,v in [(0,0),(w,0),(w,h),(0,h)]]
            corners=[origin+R@ray/np.linalg.norm(ray)*7. for ray in rays]
            m.points=[]
            for j in range(4):
                m.points += [self.point(*origin),self.point(*corners[j]),self.point(*corners[j]),self.point(*corners[(j+1)%4])]
        if n.odom:
            p=n.odom.pose.pose.position;q=n.odom.pose.pose.orientation
            pose=PoseStamped();pose.header=copy.deepcopy(n.odom.header);pose.pose=copy.deepcopy(n.odom.pose.pose);self.orientation.publish(pose)
            if not self.trace or math.dist((p.x,p.y,p.z),(self.trace[-1].pose.position.x,self.trace[-1].pose.position.y,self.trace[-1].pose.position.z))>.05:self.trace.append(pose)
            self.trace=self.trace[-10000:]
            yaw=n.pose()[2];roll=math.atan2(2*(q.w*q.x+q.y*q.z),1-2*(q.x*q.x+q.y*q.y));pitch=math.asin(max(-1.,min(1.,2*(q.w*q.y-q.z*q.x))))
            m=marker('policy',Marker.TEXT_VIEW_FACING,(1.,1.,1.));m.scale.z=.24;m.pose.position=self.point(p.x,p.y,p.z+1.)
            m.text=f'{n.current.action if n.current else "IDLE"}  xyz=({p.x:.2f},{p.y:.2f},{p.z:.2f})\nRPY=({math.degrees(roll):.1f},{math.degrees(pitch):.1f},{math.degrees(yaw):.1f}) deg'
        for ns,id in self.old_ids-ids:
            m=Marker();m.header.frame_id=n.frame;m.ns=ns;m.id=id;m.action=Marker.DELETE;msg.markers.append(m)
        if debug:
            self.old_ids=ids;self.markers.publish(msg)
        # Dedicated small 2D overlay: debug output above remains unchanged.
        main=MarkerArray();main_ids=set()
        for source in msg.markers:
            if source.action!=Marker.ADD or source.ns not in ('camera_observed_history','observed_history','candidates','selected','selected_orientation','selected_frontier'):continue
            if source.ns.startswith('selected') and n.current is None:continue
            m=overlay_marker(source)
            m.lifetime.sec=3
            if m.ns=='candidates':
                m.points=[self.point(*g.world(c),g.floor+.16) for c in main_cells]
                m.color.r,m.color.g,m.color.b=0.,.25,1.
                m.scale.x=m.scale.y=.16;m.scale.z=.025
            if m.ns=='selected':m.scale.z=.04
            main.markers.append(m);main_ids.add((m.ns,m.id))
        for i,v in enumerate(main_views):
            m=Marker();m.header.frame_id=n.frame;m.header.stamp=now;m.ns='candidate_orientation';m.id=i
            m.type=Marker.ARROW;m.action=Marker.ADD;m.pose.orientation.w=1.;m.lifetime.sec=3
            wx,wy=g.world(v.cell);m.points=[self.point(wx,wy,g.floor+.20),self.point(wx+.4*math.cos(v.yaw),wy+.4*math.sin(v.yaw),g.floor+.20)]
            m.scale.x=.025;m.scale.y=.07;m.scale.z=.10;m.color.r,m.color.g,m.color.b,m.color.a=0.,.25,1.,.8
            main.markers.append(m);main_ids.add((m.ns,m.id))
        if n.odom:
            m=Marker();m.header.frame_id=n.frame;m.header.stamp=now
            m.ns='robot_heading';m.id=0;m.type=Marker.ARROW;m.action=Marker.ADD
            x,y,yaw,*_=n.pose();m.pose.position=self.point(x,y,g.floor+.24)
            m.pose.orientation.z=math.sin(yaw/2);m.pose.orientation.w=math.cos(yaw/2)
            m.scale.x=.65;m.scale.y=.16;m.scale.z=.08
            m.color.r,m.color.g,m.color.b,m.color.a=.9,.15,.1,1.;m.lifetime.sec=3
            main.markers.append(m);main_ids.add((m.ns,m.id))
            state=Marker();state.header=m.header;state.ns='exploration_state';state.id=0;state.type=Marker.TEXT_VIEW_FACING;state.action=Marker.ADD
            state.pose.position=self.point(x,y+.5,g.floor+.5);state.pose.orientation.w=1.;state.scale.z=.22;state.color.r,state.color.g,state.color.b,state.color.a=.08,.12,.3,1.;state.lifetime.sec=3
            state.text=(n.current.action if n.current else getattr(n.planner,'state','IDLE'))+' / '+getattr(getattr(n,'tracker',None),'phase','IDLE')
            main.markers.append(state);main_ids.add((state.ns,state.id))
        for ns,id in self.main_old_ids-main_ids:
            m=Marker();m.header.frame_id=n.frame;m.ns=ns;m.id=id;m.action=Marker.DELETE;main.markers.append(m)
        self.main_old_ids=main_ids;self.main_markers.publish(main)
        self.publish_trajectory(now)
        path=Path();path.header.frame_id=n.frame;path.header.stamp=now
        grid=OccupancyGrid();grid.header=path.header;grid.info.resolution=g.res;grid.info.width=grid.info.height=g.size
        grid.info.origin.position.x=grid.info.origin.position.y=g.origin;grid.info.origin.position.z=g.floor+.015;grid.info.origin.orientation.w=1.
        grid.data=array('b',self.camera_history.tobytes());self.camera_map.publish(grid)
        surface=np.full(g.log.shape,-1,np.int8);surface[np.isfinite(self.surface.height)]=0;surface[g.occupancy()==100]=100
        if self.surface_map.get_subscription_count():
            grid.data=array('b',surface.tobytes());self.surface_map.publish(grid)
        completion_grid=np.full(g.log.shape,-1,np.int8);completion_grid[active_inferred]=50
        if self.inferred_map.get_subscription_count():
            grid.data=array('b',completion_grid.tobytes());self.inferred_map.publish(grid)
        self.publish_cloud(self.cloud,list(self.voxels.values()),path.header)
        self.publish_cloud(self.camera_cloud,self.projected,path.header)
        for key,points in self.ground_points.items():self.publish_cloud(self.ground_clouds[key],points,self.scan_header if self.scan_header is not None else path.header)
        occupied=voxel_debug_points(g) if self.ground_clouds['obstacle_voxels'].get_subscription_count() else []
        self.publish_cloud(self.ground_clouds['obstacle_voxels'],occupied,path.header)
