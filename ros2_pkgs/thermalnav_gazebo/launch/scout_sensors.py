"""One mount configuration produces BOTH native SDF and the ROS TF URDF."""
import math
import xml.etree.ElementTree as E
import yaml


def add(p,tag,text=None,**attrs):
    n=E.SubElement(p,tag,attrs)
    if text is not None:n.text=str(text)
    return n


def pose(s):return [s['position'][k] for k in ('x','y','z')]+[s['orientation'][k] for k in ('roll','pitch','yaw')]
def fmt(v):return ' '.join(map(str,v))


def load_config(path):
    with open(path) as f:c=yaml.safe_load(f)
    r=c['robot']
    for k in ('length','width','height','mass','wheel_radius','wheel_width','wheel_separation','max_linear_velocity','max_angular_velocity','max_linear_acceleration','max_angular_acceleration'):
        if not math.isfinite(r[k]) or r[k]<=0:raise ValueError('Invalid robot.'+k)
    if r['type']!='scout_mini':raise ValueError('Only SCOUT MINI is maintained')
    names=[r['base_frame']]+[c[s]['frame_id'] for s in ('lidar','thermal_camera','imu')]+[c['thermal_camera']['optical_frame_id']]
    if len(set(names))!=len(names):raise ValueError('Duplicate sensor frames')
    if any(not math.isfinite(v) for s in ('lidar','thermal_camera','imu') for v in pose(c[s])):raise ValueError('Invalid mount pose')
    l=c['lidar']
    if not 0<l['min_range']<l['max_range'] or not 0<l.get('mapping_max_range',min(10.,l['max_range']))<=l['max_range']:raise ValueError('Invalid sensor/mapping range')
    if l['vertical_min_deg']>=l['vertical_max_deg'] or min(l['horizontal_samples'],l['vertical_samples'],l['frequency'])<=0:raise ValueError('Invalid LiDAR scan')
    t=c['thermal_camera']
    if not 10<t['horizontal_fov_deg']<150 or min(t['width'],t['height'],t['frequency'])<=0:raise ValueError('Invalid camera')
    return c


def model(c,spawn=(0,0,0)):
    r=c['robot'];base=r['base_frame']
    if r['type']!='scout_mini':raise ValueError('Only the SCOUT MINI model is maintained')
    from scout_model import scout_base
    sdf,urdf,chassis=scout_base(c,spawn)
    def sensor_link(key):
        s=c[key];p=pose(s);n=add(sdf,'link',name=s['frame_id']);add(n,'pose',fmt(p));j=add(sdf,'joint',name=key+'_mount',type='fixed');add(j,'parent',base);add(j,'child',s['frame_id'])
        E.SubElement(urdf,'link',name=s['frame_id']);j=E.SubElement(urdf,'joint',name=key+'_mount',type='fixed');E.SubElement(j,'parent',link=base);E.SubElement(j,'child',link=s['frame_id']);E.SubElement(j,'origin',xyz=fmt(p[:3]),rpy=fmt(p[3:]));return n
    for key,typ in (('lidar','gpu_lidar'),('thermal_camera','thermal'),('imu','imu')):
        s=c[key]
        if not s['enabled']:continue
        n=sensor_link(key);sensor=add(n,'sensor',name=key,type=typ);add(sensor,'always_on','true');add(sensor,'update_rate',s['frequency']);add(sensor,'topic','/sim/lidar' if key=='lidar' else s.get('topic',s.get('image_topic')))
        add(sensor,'ignition_frame_id',s.get('optical_frame_id',s['frame_id']))
        if key=='lidar':
            ray=add(sensor,'lidar');scan=add(ray,'scan')
            for dim,samples,lo,hi in (('horizontal',s['horizontal_samples'],-math.pi,math.pi),('vertical',s['vertical_samples'],math.radians(s['vertical_min_deg']),math.radians(s['vertical_max_deg']))):
                d=add(scan,dim);add(d,'samples',samples);add(d,'resolution',1);add(d,'min_angle',lo);add(d,'max_angle',hi)
            ran=add(ray,'range');add(ran,'min',s['min_range']);add(ran,'max',s['max_range']);add(ran,'resolution',.01)
        elif key=='thermal_camera':
            optical=s['optical_frame_id'];E.SubElement(urdf,'link',name=optical);j=E.SubElement(urdf,'joint',name='thermal_optical_joint',type='fixed');E.SubElement(j,'parent',link=s['frame_id']);E.SubElement(j,'child',link=optical);E.SubElement(j,'origin',xyz='0 0 0',rpy=fmt([-math.pi/2,0,-math.pi/2]))
            cam=add(sensor,'camera');add(cam,'camera_info_topic',s['camera_info_topic']);hf=math.radians(s['horizontal_fov_deg']);add(cam,'horizontal_fov',hf);image=add(cam,'image');add(image,'width',s['width']);add(image,'height',s['height']);add(image,'format','L16');clip=add(cam,'clip');add(clip,'near',.15);add(clip,'far',c['lidar']['max_range']);intr=add(add(cam,'lens'),'intrinsics');f=s['width']/(2*math.tan(hf/2))
            for k,v in dict(fx=f,fy=f,cx=s['width']/2,cy=s['height']/2,s=0).items():add(intr,k,v)
            plugin=add(sensor,'plugin',filename='ignition-gazebo-thermal-sensor-system',name='ignition::gazebo::systems::ThermalSensor')
            for k,v in dict(min_temp=250,max_temp=350,resolution=.01).items():add(plugin,k,v)
    drive=add(sdf,'plugin',filename='ignition-gazebo-diff-drive-system',name='ignition::gazebo::systems::DiffDrive')
    
    joints=r.get('drive_joints',dict(left=['left_joint'],right=['right_joint']))
    for side,names in joints.items():
        for name in names:add(drive,side+'_joint',name)
    params=dict(wheel_separation=r['wheel_separation'],wheel_radius=r['wheel_radius'],topic='/sim/cmd_vel',odom_topic=(r.get('wheel_odom_topic','/wheel/odom') if r.get('odometry_source')=='gazebo_model_pose_3d' else r['odom_topic']),tf_topic=('/sim/wheel_odom_tf' if r.get('odometry_source')=='gazebo_model_pose_3d' else '/sim/odom_tf'),frame_id=r['odom_frame'],child_frame_id=base,odom_publish_frequency=50,min_linear_velocity=0,max_linear_velocity=r['max_linear_velocity'],min_angular_velocity=-r['max_angular_velocity'],max_angular_velocity=r['max_angular_velocity'],min_linear_acceleration=-r['max_linear_acceleration'],max_linear_acceleration=r['max_linear_acceleration'],min_angular_acceleration=-r['max_angular_acceleration'],max_angular_acceleration=r['max_angular_acceleration'])
    for k,v in params.items():add(drive,k,v)
    if r.get('odometry_source')=='gazebo_model_pose_3d':
        od=add(sdf,'plugin',filename='ignition-gazebo-odometry-publisher-system',name='ignition::gazebo::systems::OdometryPublisher')
        for k,v in dict(odom_frame=r['odom_frame'],robot_base_frame=base,odom_publish_frequency=50,odom_topic=r['odom_topic'],tf_topic='/sim/odom_tf',dimensions=3).items():add(od,k,v)
    if r['type']=='scout_mini':
        jp=add(sdf,'plugin',filename='ignition-gazebo-joint-state-publisher-system',name='ignition::gazebo::systems::JointStatePublisher');add(jp,'topic','/sim/joint_states')
        for names in joints.values():
            for name in names:add(jp,'joint_name',name)
    contact=add(chassis,'sensor',name='chassis_contact',type='contact');add(contact,'always_on','true');add(contact,'update_rate',30);add(contact,'topic','/sim/chassis_contacts')
    detail=add(contact,'contact');add(detail,'collision',chassis.find('collision').get('name'))
    # Fortress Contact reads contact/topic, rather than the generic sensor/topic.
    add(detail,'topic','/sim/chassis_contacts')
    return sdf,E.tostring(urdf,encoding='unicode')
