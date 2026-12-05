#!/usr/bin/env python3
"""Read-only view adapter; consumes published maps/markers, never writes planning state."""
import json
from array import array as ByteArray
import numpy as np,rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from nav_msgs.msg import OccupancyGrid,Odometry,Path
from std_msgs.msg import String
from sensor_msgs.msg import Image
from visualization_msgs.msg import MarkerArray,Marker
from geometry_msgs.msg import Point
from cv_bridge import CvBridge
from bev_debug import geometry_debug,thermal_debug,crop_known


def search_overlay(message, baseline):
    """Keep the probability palette; let unchanged cells show the white BEV."""
    values=np.asarray(message.data,np.int8)
    visible=(values>0)&(values<99)&(values!=baseline)
    output=OccupancyGrid();output.header=message.header;output.info=message.info
    output.data=ByteArray('b',np.where(visible,values,0).astype(np.int8).tobytes())
    return output


def attach_search_overlays(node):
    """Display-only topics; raw search maps and planner inputs stay untouched."""
    retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    prior=[None]
    belief=[None]
    evidence_pub=node.create_publisher(OccupancyGrid,'/thermalnav/view/search_evidence',retained)
    belief_pub=node.create_publisher(OccupancyGrid,'/thermalnav/view/target_belief',retained)
    executed_pub=node.create_publisher(OccupancyGrid,'/thermalnav/view/executed_evidence',retained)
    def publish_belief(message):
        belief[0]=message
        if prior[0] is not None:belief_pub.publish(search_overlay(message,prior[0]))
    def status(message):
        value=json.loads(message.data).get('search_belief',{}).get('cell_prior')
        if value is not None:
            prior[0]=int(np.rint(1+97*value))
            if belief[0] is not None:publish_belief(belief[0])
    node.create_subscription(OccupancyGrid,'/thermalnav/search_evidence',lambda m:evidence_pub.publish(search_overlay(m,1)),retained)
    node.create_subscription(OccupancyGrid,'/thermalnav/executed_evidence',lambda m:executed_pub.publish(search_overlay(m,1)),retained)
    node.create_subscription(OccupancyGrid,'/thermalnav/target_belief',publish_belief,retained)
    node.create_subscription(String,'/thermalnav/active_status',status,retained)


def same_grid(a,b):
    if a is None or b is None:return False
    return (a.header.frame_id==b.header.frame_id and a.info.width==b.info.width and a.info.height==b.info.height
        and abs(a.info.resolution-b.info.resolution)<1e-8
        and abs(a.info.origin.position.x-b.info.origin.position.x)<1e-6
        and abs(a.info.origin.position.y-b.info.origin.position.y)<1e-6)


def region_snapshot(grid,markers):
    labels=np.zeros((grid.info.height,grid.info.width),np.int32);portals=[];active=None
    def cell(p):return (int(np.floor((p.x-grid.info.origin.position.x)/grid.info.resolution)),int(np.floor((p.y-grid.info.origin.position.y)/grid.info.resolution)))
    for m in markers:
        if m.action!=Marker.ADD or m.header.frame_id!=grid.header.frame_id:continue
        if m.ns=='region_fill':
            for p in m.points:
                x,y=cell(p)
                if 0<=x<grid.info.width and 0<=y<grid.info.height:labels[y,x]=m.id
        if m.ns=='region_active':active=m.id
        if m.ns in ('portal_measured','portal_logical','portal_blocked'):
            portals.append(dict(portal_id=m.text,cell=cell(m.pose.position),kind='measured_geometric_neck' if m.ns=='portal_measured' else 'logical_distance_boundary',traversable=m.ns!='portal_blocked'))
    return labels,portals,active


def coverage_markers(grid,observation):
    """Measured camera history only; no belief, inference or nav-map writes."""
    output=MarkerArray();clear=Marker();clear.header=grid.header;clear.action=Marker.DELETEALL;output.markers.append(clear)
    if not same_grid(grid,observation):return output
    values=np.asarray(observation.data,np.int8).reshape(grid.info.height,grid.info.width)
    for key,value,color in ((0,0,(.96,.65,.20)),(1,100,(.88,.88,.88))):
        yy,xx=np.where(values==value)
        if not len(xx):continue
        m=Marker();m.header=grid.header;m.ns='thermal_coverage';m.id=key;m.type=Marker.CUBE_LIST;m.action=Marker.ADD;m.pose.orientation.w=1.
        m.scale.x=m.scale.y=grid.info.resolution*.98;m.scale.z=.008
        m.color.r,m.color.g,m.color.b=color;m.color.a=1.
        m.points=[Point(x=float(grid.info.origin.position.x+(x+.5)*grid.info.resolution),y=float(grid.info.origin.position.y+(y+.5)*grid.info.resolution),z=float(grid.info.origin.position.z+.02)) for x,y in zip(xx,yy)]
        output.markers.append(m)
    return output



def robot_heading_marker(grid,odom):
    """Same live TF as RobotModel; avoid a one-Hz world-pose snapshot."""
    if odom is None or not odom.child_frame_id:return None
    m=Marker();m.header.frame_id=odom.child_frame_id;m.ns='robot_heading';m.id=0
    m.type=Marker.ARROW;m.action=Marker.ADD;m.frame_locked=True
    m.pose.orientation.w=1.;m.pose.position.z=grid.info.origin.position.z+.24-odom.pose.pose.position.z
    m.scale.x=.65;m.scale.y=.16;m.scale.z=.08
    m.color.r,m.color.g,m.color.b,m.color.a=.9,.15,.1,1.;m.lifetime.sec=3
    return m


class BEVDebug(Node):
    def __init__(self):
        super().__init__('thermalnav_bev_debug');self.grid=None;self.observation=None;self.markers=[];self.odom=None;self.path=None;self.trajectory=None;self.target_packet={};self.bridge=CvBridge();self.crop=self.declare_parameter('crop_unknown_border',True).value
        retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        attach_search_overlays(self)
        self.geometry=self.create_publisher(Image,'/thermalnav/lidar_bev_debug',retained);self.thermal=self.create_publisher(Image,'/thermalnav/thermal_bev_debug',retained)
        self.raw_geometry=self.create_publisher(Image,'/thermalnav/lidar_bev_raw_debug',retained)
        self.coverage=self.create_publisher(MarkerArray,'/thermalnav/thermal_coverage_markers',retained)
        self.create_subscription(OccupancyGrid,'/thermalnav/bev',lambda m:setattr(self,'grid',m),retained)
        self.create_subscription(OccupancyGrid,'/thermalnav/camera_bev',lambda m:setattr(self,'observation',m),retained)
        self.create_subscription(MarkerArray,'/thermalnav/room_debug',lambda m:setattr(self,'markers',m.markers),retained)
        self.create_subscription(Odometry,self.declare_parameter('odom_topic','/robot0/odom').value,lambda m:setattr(self,'odom',m),qos_profile_sensor_data)
        self.create_subscription(Path,'/thermalnav/path',lambda m:setattr(self,'path',m),retained);self.create_timer(1.,self.publish)
        self.create_subscription(Path,'/thermalnav/trajectory',lambda m:setattr(self,'trajectory',m),retained)
        self.create_subscription(String,'/thermalnav/thermal/targets',self.on_targets,10)
    def on_targets(self,message):
        try:
            packet=json.loads(message.data)
            if isinstance(packet,dict) and isinstance(packet.get('targets'),list):self.target_packet=packet
        except (ValueError,TypeError):pass
    def publish(self):
        g=self.grid
        if g is None:return
        if self.coverage.get_subscription_count():
            coverage=coverage_markers(g,self.observation);heading=robot_heading_marker(g,self.odom)
            if heading is not None:coverage.markers.append(heading)
            self.coverage.publish(coverage)
        if not any(p.get_subscription_count() for p in (self.geometry,self.raw_geometry,self.thermal)):return
        occ=np.asarray(g.data,np.int8).reshape(g.info.height,g.info.width);labels,portals,active=region_snapshot(g,self.markers)
        origin=np.array([g.info.origin.position.x,g.info.origin.position.y]);res=g.info.resolution
        def cell(p):return tuple(np.floor((np.array([p.x,p.y])-origin)/res).astype(int))
        robot=cell(self.odom.pose.pose.position) if self.odom is not None and self.odom.header.frame_id==g.header.frame_id else None
        def path_cells(message):
            if message is None or message.header.frame_id!=g.header.frame_id:return []
            return [((p.pose.position.x-origin[0])/res-.5,(p.pose.position.y-origin[1])/res-.5) for p in message.poses if np.isfinite([p.pose.position.x,p.pose.position.y]).all()]
        path=path_cells(self.path);trajectory=path_cells(self.trajectory)
        observed=np.asarray(self.observation.data,np.int8).reshape(occ.shape) if same_grid(g,self.observation) else np.full_like(occ,-1)
        images=[geometry_debug(occ,robot_cell=robot),geometry_debug(occ,labels,robot_cell=robot,annotations=False),thermal_debug(occ,np.zeros_like(occ,bool),self.target_packet.get('targets',[]) if self.target_packet.get('frame')==g.header.frame_id else [],origin,res,robot,camera_observation=observed,trajectory=trajectory,path=path)]
        if self.crop:
            extent=np.where((occ>=0)|(observed>=0),0,-1)
            images=crop_known(extent,*images)
        for pub,rgb,header in zip((self.raw_geometry,self.geometry,self.thermal),images,(g.header,g.header,self.observation.header if same_grid(g,self.observation) else g.header)):
            if not pub.get_subscription_count():continue
            msg=self.bridge.cv2_to_imgmsg(rgb,'rgb8');msg.header=header;pub.publish(msg)

def main():
    rclpy.init();n=BEVDebug()
    try:rclpy.spin(n)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
