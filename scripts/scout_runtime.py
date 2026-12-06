#!/usr/bin/env python3
"""Shared algorithms: owned Gazebo or subscribe-only external Isaac Sim."""
import os,sys,json,subprocess,signal,time,fcntl,math,uuid
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
from console_events import ConsoleEvents,ExplorationConsole
class StartupReadiness:
    """Sensor presence plus a recent, advancing simulation clock."""
    def __init__(self,topics,clock=time.monotonic):
        self.topics=set(topics);self.seen=set();self.clock=clock;self.stamp=None;self.progress_wall=None
    def sensor(self,topic):self.seen.add(topic)
    def observe_clock(self,value):
        if not math.isfinite(value) or value<0:return
        if self.stamp is not None:
            if value>self.stamp:self.progress_wall=self.clock()
            elif value<self.stamp:self.progress_wall=None
        self.stamp=value
    def clock_ready(self):return self.progress_wall is not None and self.clock()-self.progress_wall<=2.
    def ready(self):return self.topics<=self.seen and self.clock_ready()
    def diagnostic(self):return dict(received=sorted(self.seen),missing=sorted(self.topics-self.seen),clock='advancing' if self.clock_ready() else 'missing or stalled')


def wait_rose2_ready(process, folder, token, timeout, stopping, progress):
    """Session-bound readiness; stale markers cannot start robot exploration."""
    deadline=time.monotonic()+timeout
    while not stopping():
        if process.poll() is not None:
            raise RuntimeError(f'ROSE2 failed before readiness (exit {process.returncode}); see rose2.log; rebuild with bash config/docker/build.sh rose2')
        try:
            if json.loads((folder/'results/service_ready.json').read_text()).get('token')==token:return True
        except (OSError,ValueError):pass
        if time.monotonic()>=deadline:raise RuntimeError('ROSE2 service readiness timed out; exploration was not started; see rose2.log')
        progress()
        time.sleep(.1)
    return False


def wait_sensor_ready(config, external, stopping, progress, processes, timeout=100.):
    """Gate algorithm startup on received ROS messages, advancing clock and TF.

    Only subscriptions are created here. External simulation is never owned.
    """
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image,PointCloud2,CameraInfo,Imu
    from rosgraph_msgs.msg import Clock
    from tf2_ros import Buffer,TransformListener
    rclpy.init();node=rclpy.create_node('scout_readiness');subs=[]
    try:
        r=config['robot'];t=config['thermal_camera'];l=config['lidar']
        required=[(Odometry,r['odom_topic']),(Image,t['image_topic']),(PointCloud2,l['topic']),
                  (CameraInfo,t['camera_info_topic']),(Imu,config['imu']['topic'])]
        readiness=StartupReadiness(topic for _,topic in required)
        def clock_cb(message):readiness.observe_clock(message.clock.sec+message.clock.nanosec*1e-9)
        subs.append(node.create_subscription(Clock,'/clock',clock_cb,qos_profile_sensor_data))
        for typ,topic in required:
            subs.append(node.create_subscription(typ,topic,lambda m,t=topic:readiness.sensor(t),qos_profile_sensor_data))
        tf_buffer=Buffer();tf_listener=TransformListener(tf_buffer,node)
        frames=tuple(dict.fromkeys((r['base_frame'],l['frame_id'],t.get('optical_frame_id',t['frame_id']))))
        def diagnostic():
            return dict(readiness.diagnostic(),missing_tf=[f"{r.get('odom_frame','odom')} <- {frame}" for frame in frames
                if not tf_buffer.can_transform(r.get('odom_frame','odom'),frame,Time())])
        deadline=time.monotonic()+timeout
        while not stopping():
            state=diagnostic()
            if readiness.ready() and not state['missing_tf']:
                progress('READY: 已实际收到 '+', '.join(sorted(readiness.seen))+'；/clock 推进，TF 连通')
                return True
            if any(p.poll() is not None for p in processes):raise RuntimeError('Owned simulator process exited before sensor readiness; see gazebo.log')
            if time.monotonic()>=deadline:
                hint='检查外部仿真是否播放、ROS_DOMAIN_ID / DDS、话题配置和 TF' if external else '检查 gazebo.log、传感器与 /world/<name>/clock -> /clock 桥接'
                raise RuntimeError(f'Sensor readiness timed out after {timeout:g}s: {state}; {hint}; algorithms were not started')
            progress('等待实际传感器消息：'+str(state))
            rclpy.spin_once(node,timeout_sec=.1)
        return False
    finally:
        node.destroy_node();rclpy.shutdown()


def rviz_configuration(platform, target, external, folder):
    """Derive the Isaac 3D view from the one maintained RViz configuration."""
    source=ROOT/'ros2_pkgs/thermalnav_active/config/pipeline.rviz'
    if not external:return source
    view=yaml.safe_load(source.read_text());manager=view['Visualization Manager']
    hybrid=target.get('hybrid_world',{});enabled=hybrid.get('enabled',False)
    for display in manager['Displays']:
        topic=display.get('Topic',{}).get('Value')
        if display.get('Name')=='Raw LiDAR 3D':display['Topic']['Value']=platform['lidar']['topic']
        if topic=='/thermalnav/hybrid/occupancy':display['Enabled']=bool(enabled)
        if topic=='/thermalnav/hybrid/thermal':display['Enabled']=bool(enabled and hybrid.get('thermal',True))
    if enabled:
        manager['Views']['Current']=dict(Class='rviz_default_plugins/Orbit',Name='3D Thermal World',
            Distance=18.,Pitch=.65,Yaw=.785398)
        manager['Views']['Current']['Focal Point']=dict(X=0.,Y=0.,Z=.5)
        manager['Views']['Current']['Target Frame']=platform['robot']['base_frame']
    destination=folder/'rviz.rviz';destination.write_text(yaml.safe_dump(view,sort_keys=False,allow_unicode=True))
    return destination


def main():
    events=ConsoleEvents();display=ExplorationConsole(events,float(os.environ.get('THERMALNAV_CONSOLE_INTERVAL','10')))
    external=os.environ.get('THERMALNAV_SIMULATOR','gazebo')=='external'
    events.emit('BOOT','Isaac Sim：仅订阅已有仿真消息；不启动或停止仿真器' if external else 'Gazebo：拉起仿真，收到传感器消息后启动算法')
    lock=open(os.environ.get('THERMALNAV_LOCK_FILE','/tmp/thermalnav_start_%s.lock'%os.getuid()),'w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Another ThermalNav algorithm session is running; stop its terminal first.')
    config=Path(os.environ.get('ROBOT_CONFIG_FILE',ROOT/'config/robot_scout_mini.yaml')).resolve()
    with config.open() as f:c=yaml.safe_load(f)
    if c['robot']['type']!='scout_mini':raise SystemExit('Only SCOUT MINI is maintained')
    if external and c['robot'].get('odom_frame','odom')!='odom':raise SystemExit('External navigation currently requires the existing odom world frame contract')
    if external and os.environ.get('MOCK_SEARCH_SENSOR_CONFIG'):raise SystemExit('External simulator mode prohibits simulator-ground-truth mock sensor configuration')
    stage=os.environ.get('ACTIVE_STAGE','exploration');headless=os.environ.get('HEADLESS','false')
    image=os.environ.get('SCOUT_IMAGE','thermal_dete_explore-scout:local');container=os.environ.get('SCOUT_CONTAINER','thermal_dete_explore_sim')
    def run(args,**kw):return subprocess.run(args,check=True,**kw)
    if not external:
        try:expected=subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],stderr=subprocess.DEVNULL,text=True).strip()
        except subprocess.CalledProcessError:raise SystemExit('Build first: bash config/docker/build.sh scout')
        old=subprocess.run(['docker','inspect',container,'--format','{{.Image}}'],capture_output=True,text=True)
        if old.returncode==0 and old.stdout.strip()!=expected:
            if subprocess.run(['docker','exec',container,'pgrep','-f','ign gazebo|ros2 launch'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:raise SystemExit('The simulation container has active processes; stop its owning terminal.')
            owner=subprocess.check_output(['docker','inspect',container,'--format','{{index .Config.Labels "thermalnav.simulation"}}'],text=True).strip()
            if owner!='true':raise SystemExit('Refusing to replace a container not owned by this simulation launcher')
            run(['docker','stop',container],stdout=subprocess.DEVNULL);run(['docker','rm',container],stdout=subprocess.DEVNULL)
            old.returncode=1
        if old.returncode:
            args=['docker','run','-d','--name',container,'--label','thermalnav.simulation=true','--network','host','--ipc','host','--mount',f'type=bind,source={ROOT},target={ROOT},readonly']
            runtimes=subprocess.check_output(['docker','info','--format','{{json .Runtimes}}'],text=True)
            if 'nvidia' in runtimes:args+=['--gpus','all','-e','NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute']
            elif Path('/dev/dri').exists():args+=['--device','/dev/dri']
            if Path('/tmp/.X11-unix').exists():args+=['-v','/tmp/.X11-unix:/tmp/.X11-unix']
            args+=[image,'sleep','infinity'];run(args,stdout=subprocess.DEVNULL)
        else:run(['docker','start',container],stdout=subprocess.DEVNULL)
    scene=os.environ.get('THERMALNAV_SCENE','small_house');world=os.environ.get('ACTIVE_WORLD')
    simulation_context='Isaac Sim / external，场景与倍率由外部仿真器管理' if external else f"Gazebo 场景={scene} 仿真倍率={os.environ.get('SIM_REAL_TIME_FACTOR','1.0')}"
    events.emit('CONFIG',f"{simulation_context} 机器人={c['robot']['type']} 阶段={stage} NBV={os.environ.get('NBV_MODE','geometry_only')} 分割={os.environ.get('REGION_SEGMENTATION_BACKEND','baseline')}")
    if not world and not external:
        if scene=='small_house':world=subprocess.check_output([sys.executable,str(ROOT/'scripts/prepare_small_house.py')],text=True).strip()
        else:world=str(ROOT/'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world')
    spawn=os.environ.get('SCOUT_SPAWN','4,-1,3.141592653589793' if scene=='small_house' else '0,-1.5,0')
    folder=Path(os.environ.get('THERMALNAV_RUN_DIR',ROOT/'log/scout_latest'));folder.mkdir(parents=True,exist_ok=True)
    events.emit('LOG',f'本轮日志：{folder}；终端每 {display.interval:g} 秒输出进度，动作/分割/检测/异常变化即时输出')
    env=os.environ.copy();env.setdefault('ROS_DOMAIN_ID','0');env.setdefault('IGN_PARTITION','thermalnav_scout_'+env['ROS_DOMAIN_ID']);env['GZ_PARTITION']=env['IGN_PARTITION']
    (folder/'session.json').write_text(json.dumps(dict(pid=os.getpid(),domain=env['ROS_DOMAIN_ID'],partition=None if external else env['IGN_PARTITION'],container=None if external else container,simulator='isaacsim' if external else 'gazebo')))
    simenv=[]
    for name in ('ROS_DOMAIN_ID','IGN_PARTITION','GZ_PARTITION','RMW_IMPLEMENTATION','FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE','DISPLAY','XAUTHORITY'):
        if name in env:simenv+=['-e',name+'='+env[name]]
    if not external and headless=='false' and env.get('XAUTHORITY'):
        # GUI authentication belongs to this session; no broad xhost permission changes.
        run(['docker','cp',env['XAUTHORITY'],container+':/tmp/thermalnav-session.xauth']);simenv+=['-e','XAUTHORITY=/tmp/thermalnav-session.xauth']
    env['PYTHONUNBUFFERED']='1'
    procs=[];streams=[];process_names={};token='/tmp/thermalnav_scout_'+str(os.getpid())+'.pid'
    def launch(name,args):
        stream=(folder/(name+'.log')).open('w');streams.append(stream);p=subprocess.Popen(args,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True);procs.append(p);process_names[p.pid]=name;return p
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    try:
        if not external:launch('gazebo',['docker','exec',*simenv,container,'setsid','--wait','bash','-c','echo $$ > "$1"; shift; source /opt/ros/humble/setup.bash; source /workspace/thermalnav/install/setup.bash; exec "$@"','owned',token,'ros2','launch',str(ROOT/'ros2_pkgs/thermalnav_gazebo/launch/scout.launch.py'),'robot_config:='+str(config),'world:='+world,'thermal_config:='+str(ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml'),'headless:='+headless,'spawn:='+spawn,'diagnostics:='+os.environ.get('SCOUT_DIAGNOSTICS','false'),'real_time_factor:='+os.environ.get('SIM_REAL_TIME_FACTOR','1.0')])
        import rclpy
        if not wait_sensor_ready(c,external,lambda:stopping,
            lambda message:events.emit('SENSORS',message,key='sensor_wait',interval=5. if not message.startswith('READY:') else 0.),procs):return
        print('READY: '+c['robot']['type']+'; simulator='+('isaacsim (external)' if external else 'gazebo')+
              '; odometry='+('external_ros2' if external else c['robot'].get('odometry_source','gazebo_wheel_encoder')+' (not SLAM)'),flush=True)
        if stage!='sensors' and not stopping:
            lib=ROOT/'install/thermalnav_active/lib/thermalnav_active';thermal=ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml';target=os.environ.get('TARGET_CONFIG_FILE',str(ROOT/'ros2_pkgs/thermalnav_active/config/target_aware.yaml'))
            common=['--ros-args','-p','use_sim_time:=true'];r=c['robot'];t=c['thermal_camera'];l=c['lidar'];imu=c['imu']
            with open(target) as stream:target_cfg=yaml.safe_load(stream)
            if os.environ.get('NBV_MODE','geometry_only')=='target_aware' and target_cfg.get('region_segmentation_backend')=='rose2':
                bridge=Path(target_cfg['rose2_bridge_directory']);(bridge/'inputs').mkdir(parents=True,exist_ok=True);(bridge/'results').mkdir(parents=True,exist_ok=True)
                env['ROSE2_DATA']=str(bridge);env['ROSE2_TEST_CONTAINER']='thermalnav_rose2_online_'+str(os.getpid())
                env['ROSE2_READY_TOKEN']=uuid.uuid4().hex
                service=launch('rose2',['bash',str(ROOT/'config/docker/rose2/run.sh'),'--serve'])
                ready=wait_rose2_ready(service,bridge,env['ROSE2_READY_TOKEN'],float(env.get('ROSE2_READY_TIMEOUT_SECONDS','60')),lambda:stopping,
                    lambda:events.emit('ROSE2','等待预装分割服务就绪；探索尚未启动',key='rose2_ready',interval=5.))
                if not ready:return
                events.emit('ROSE2','分割服务已就绪，开始启动探索节点')
            if not external:launch('thermal',[sys.executable,str(lib/'thermal_node.py'),*common,'-p','camera_topic:='+t['image_topic'].rsplit('/',1)[0],'-p','image_topic:='+t['image_topic'],'-p','info_topic:='+t['camera_info_topic']])
            mock_cli=[]
            if os.environ.get('MOCK_SEARCH_SENSOR_CONFIG'):
                if not target_cfg.get('search_belief',{}).get('mock_enabled',False):raise ValueError('mock sensor requires explicit mock observations enabled')
                mock_cli=['-p','mock_search_sensor_config:='+os.environ['MOCK_SEARCH_SENSOR_CONFIG'],'-p','mock_world_file:='+world,'-p','mock_sensor_log:='+str(folder/'mock_sensor_evaluation.jsonl')]
            launch('targets',[sys.executable,str(lib/'thermal_lidar_node.py'),*common,'-p','robot_config:='+str(config),'-p','target_config:='+target,'-p','target_log:='+str(folder/'targets.jsonl'),*mock_cli])
            radius=math.hypot(r['length']/2,r['wheel_separation']/2+r['wheel_width']/2)+.02
            params=dict(geometry_backend=os.environ.get('GEOMETRY_BACKEND','cpp' if target_cfg.get('nbv_backend')=='cpp' else 'python'),frame=r.get('odom_frame','odom'),robot_config=str(config),cmd_topic=r['cmd_topic'],odom_topic=r['odom_topic'],imu_topic=imu['topic'],scan_topic=l['topic'],mapping_max_range=l.get('mapping_max_range',min(10.,l['max_range'])),observation_modality='thermal_monocular_lidar',body_frame=r['base_frame'],lidar_frame=l['frame_id'],thermal_image_topic=t['image_topic'],thermal_info_topic=t['camera_info_topic'],max_speed=r['max_linear_velocity'],max_yaw_rate=r['max_angular_velocity'],footprint_radius=radius,rotation_radius=radius,floor_height=r.get('navigation_floor_height',-r['base_height']),odometry_source='external_ros2' if external else r.get('odometry_source','gazebo_wheel_encoder'),autostart=stage=='exploration',execution_clock='simulation',nbv_mode=os.environ.get('NBV_MODE','geometry_only'),target_config_file=target,nbv_action_log=str(folder/'actions.jsonl'))
            if target_cfg.get('nbv_async',False):
                # This process is the sole final velocity publisher. A stamped
                # lease expires on wall time even if the Python owner hangs.
                launch('region_visual',['nice','-n','10',str(lib/'thermalnav_region_visual'),*common])
                params['cmd_topic']='/thermalnav/checked_command'
                params['command_lease_enabled']=True
                launch('command_guard',[str(lib/'thermalnav_command_guard'),*common,'-p','input_topic:=/thermalnav/checked_command','-p','output_topic:='+r['cmd_topic'],'-p','odom_topic:='+r['odom_topic'],'-p','scan_topic:='+l['topic'],'-p','max_speed:='+str(r['max_linear_velocity']),'-p','max_yaw_rate:='+str(r['max_angular_velocity'])])
            cli=[]
            for k,v in params.items():cli+=['-p',k+':='+str(v).lower() if isinstance(v,bool) else k+':='+str(v)]
            remaps=[]
            for a,b in [('/robot0/robot_description','/robot_description')]:remaps+=['-r',a+':='+b]
            launch('bev_debug',[sys.executable,str(lib/'bev_debug_node.py'),*common,'-p','odom_topic:='+r['odom_topic']])
            launch('active',[sys.executable,str(lib/'scout_active.py'),*common,*cli,*remaps])
        if headless=='false' and os.environ.get('SCOUT_RVIZ','true')=='true':
            rviz_path=rviz_configuration(c,target_cfg if stage!='sensors' else {},external,folder)
            launch('rviz',['rviz2','-d',str(rviz_path),'--ros-args','-r','__node:=rviz_thermalnav','-p','use_sim_time:=true'])
            events.emit('VIEW','单窗口：3D Orbit视角；Occupancy / 彩色热表面按Hybrid开关显示，LiDAR分割BEV与导航保持二维' if external and stage!='sensors' and target_cfg.get('hybrid_world',{}).get('enabled',False) else '单窗口：LiDAR BEV / Region BEV / 当前热图；主视图为 Thermal coverage + 青色实际轨迹 + 紫色规划路径')
        monitor=None;last_status={};last_status_wall=[time.monotonic()];idle_since=None;idle_limit=float(os.environ.get('THERMALNAV_IDLE_SECONDS','60'))
        if stage!='sensors':
            from std_msgs.msg import String
            rclpy.init();monitor=rclpy.create_node('scout_liveness')
            def status_cb(m):
                try:
                    packet=json.loads(m.data)
                    if not isinstance(packet,dict):raise ValueError('status_mapping')
                except (ValueError,TypeError):
                    events.emit('STATUS','状态暂不可解析',key='bad_status',interval=15.);return
                last_status.clear();last_status.update(packet);last_status_wall[0]=time.monotonic()
                try:display.update(last_status,last_status.get('valid_pair_stamp'))
                except Exception as error:events.emit('STATUS','摘要格式化失败：'+type(error).__name__,key='bad_summary',interval=15.)
            monitor_sub=monitor.create_subscription(String,'/thermalnav/active_status',status_cb,10)
        while not stopping:
            if monitor:
                rclpy.spin_once(monitor,timeout_sec=.02)
                if time.monotonic()-last_status_wall[0]>10.:
                    events.emit('STATUS_WAIT','探索状态超过 10 秒未更新；检查 /clock 是否推进及 active.log，节点存活不等于探索正常',key='status_heartbeat',interval=10.)
                if last_status:
                    now=monitor.get_clock().now().nanoseconds*1e-9
                    # This node uses wall time; timeout is a bounded liveness exit, never a search-complete claim.
                    if stage=='exploration' and last_status.get('state')=='IDLE':
                        if idle_since is None:idle_since=now
                        if idle_limit>0 and now-idle_since>idle_limit:
                            (folder/'blocked_status.json').write_text(json.dumps(last_status,indent=2))
                            raise RuntimeError('No executable NBV within liveness limit; stopped with incomplete exploration, see active.log')
                    else:idle_since=None
            exited=[(process_names[p.pid],p.returncode) for p in procs if p.poll() is not None]
            if exited:raise RuntimeError('Pipeline process exited: '+str(exited)+'; logs: '+str(folder))
            time.sleep(.2)
    finally:
        events.emit('STOP',f'正在停止本轮进程；日志保留在 {folder}')
        if 'monitor' in locals() and monitor is not None:monitor.destroy_node();rclpy.try_shutdown()
        if not external:subprocess.run(['docker','exec',container,'bash','-c','if [[ -f "$1" ]]; then read -r pid < "$1"; kill -INT -- "-$pid" 2>/dev/null || true; fi','stop',token],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for p in procs:
            try:os.killpg(p.pid,signal.SIGINT)
            except ProcessLookupError:pass
        for p in procs:
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        if not external:subprocess.run(['docker','exec',container,'bash','-c','if [[ -f "$1" ]]; then read -r pid < "$1"; kill -TERM -- "-$pid" 2>/dev/null || true; rm -f "$1"; fi','stop',token],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for f in streams:f.close()
if __name__=='__main__':main()
