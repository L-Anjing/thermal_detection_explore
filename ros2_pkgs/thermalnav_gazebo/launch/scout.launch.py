"""Fortress native DiffDrive + one thermal + 3-D LiDAR, without gait/RL."""
import os,sys,tempfile,xml.etree.ElementTree as E
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,OpaqueFunction,ExecuteProcess,RegisterEventHandler,EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
sys.path.insert(0,os.path.dirname(__file__))
from scout_sensors import load_config,model,add
from world_sensors import thermal_world


def setup(context):
    cfg=load_config(context.launch_configurations['robot_config']);r=cfg['robot'];l=cfg['lidar'];t=cfg['thermal_camera'];imu=cfg['imu'];sim_name=r.get('sim_model_name','thermalnav_scout')
    spawn=[float(v) for v in context.launch_configurations['spawn'].split(',')]
    robot,description=model(cfg,spawn)
    text=thermal_world(open(context.launch_configurations['world']).read(),context.launch_configurations['thermal_config'])
    root=E.fromstring(text);world=root.find('world');world.append(robot)
    factor=float(context.launch_configurations['real_time_factor'])
    if not 0.<factor<=1.:raise ValueError('real_time_factor must be in (0, 1]')
    physics=world.find('physics')
    if physics is None:physics=add(world,'physics',type='ignored')
    rate=physics.find('real_time_factor')
    if rate is None:rate=add(physics,'real_time_factor')
    rate.text=str(factor)
    for filename,name in [('physics','Physics'),('scene-broadcaster','SceneBroadcaster'),('user-commands','UserCommands'),('imu','Imu'),('sensors','Sensors'),('contact','Contact')]:
        if not any(p.get('filename')=='ignition-gazebo-'+filename+'-system' for p in world.findall('plugin')):
            p=add(world,'plugin',filename='ignition-gazebo-'+filename+'-system',name='ignition::gazebo::systems::'+name)
            if filename=='sensors':add(p,'render_engine','ogre2')
    for p in list(world.findall('plugin')):
        if 'forcetorque' in p.get('filename',''):world.remove(p)
    if context.launch_configurations['diagnostics']=='true':
        p=add(robot,'plugin',filename='ignition-gazebo-pose-publisher-system',name='ignition::gazebo::systems::PosePublisher')
        for k,v in dict(publish_link_pose='true',publish_sensor_pose='true',publish_model_pose='true',use_pose_vector_msg='true',static_publisher='true',static_update_frequency=5,update_frequency=20).items():add(p,k,v)
    folder=tempfile.mkdtemp(prefix='thermalnav_scout_');path=folder+'/world.sdf';E.ElementTree(root).write(path)
    cmd=['ign','gazebo','-r','-v','2']
    if context.launch_configurations['headless']=='true':cmd+=['-s','--headless-rendering']
    cmd+=[path]
    sim=ExecuteProcess(cmd=cmd,output='screen')
    # Fortress may omit global /clock when it detects another publisher. The
    # world-scoped clock is always the authoritative source for this session.
    clock_topic='/world/'+world.get('name','default')+'/clock'
    bridges=[clock_topic+'@rosgraph_msgs/msg/Clock[ignition.msgs.Clock','/sim/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',r['odom_topic']+'@nav_msgs/msg/Odometry[ignition.msgs.Odometry','/sim/odom_tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',t['image_topic']+'@sensor_msgs/msg/Image[ignition.msgs.Image',t['camera_info_topic']+'@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo','/sim/lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked','/sim/chassis_contacts@ros_gz_interfaces/msg/Contacts[ignition.msgs.Contacts']
    if r.get('odometry_source')=='gazebo_model_pose_3d':bridges+=[r.get('wheel_odom_topic','/wheel/odom')+'@nav_msgs/msg/Odometry[ignition.msgs.Odometry']
    if r['type']=='scout_mini':
        bridges+=['/sim/joint_states@sensor_msgs/msg/JointState[ignition.msgs.Model'];remap_joints=[('/sim/joint_states','/joint_states')]
    else:remap_joints=[]
    if imu['enabled']:bridges+=[imu['topic']+'@sensor_msgs/msg/Imu[ignition.msgs.IMU']
    remap=[(clock_topic,'/clock'),('/sim/odom_tf','/tf'),('/sim/lidar/points',l['topic'])]
    remap+=remap_joints
    if context.launch_configurations['diagnostics']=='true':
        bridges+=['/world/default/dynamic_pose/info@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V'];remap+=[('/world/default/dynamic_pose/info','/evaluation/world_pose')]
        for suffix in ('pose','pose_static'):
            topic='/model/'+sim_name+'/'+suffix;bridges+=[topic+'@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V'];remap+=[(topic,'/evaluation/'+suffix)]
    # Source launch can reuse an existing Fortress image without rebuilding it.
    adapter_path=os.path.normpath(os.path.join(os.path.dirname(__file__),'..','scripts','scout_command.py'))
    adapter=(ExecuteProcess(cmd=['python3',adapter_path,'--ros-args','-p','use_sim_time:=true','-p','config:='+context.launch_configurations['robot_config']],output='screen')
             if os.path.isfile(adapter_path) else Node(package='thermalnav_gazebo',executable='scout_command.py',parameters=[{'use_sim_time':True,'config':context.launch_configurations['robot_config']}],output='screen'))
    return [sim,RegisterEventHandler(OnProcessExit(target_action=sim,on_exit=[EmitEvent(event=Shutdown(reason='Gazebo exited'))])),Node(package='robot_state_publisher',executable='robot_state_publisher',parameters=[{'robot_description':description,'use_sim_time':True}],output='screen'),Node(package='ros_gz_bridge',executable='parameter_bridge',arguments=bridges,remappings=remap,output='screen'),adapter]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('robot_config'),DeclareLaunchArgument('world'),DeclareLaunchArgument('thermal_config',default_value=get_package_share_directory('thermalnav_active')+'/config/thermal.yaml'),DeclareLaunchArgument('headless',default_value='true'),DeclareLaunchArgument('spawn',default_value='0,0,0'),DeclareLaunchArgument('diagnostics',default_value='false'),DeclareLaunchArgument('real_time_factor',default_value='1.0'),OpaqueFunction(function=setup)])
