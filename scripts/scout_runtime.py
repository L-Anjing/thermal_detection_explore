#!/usr/bin/env python3
"""Default branch of start.sh; one owned Fortress session, no real robot interfaces."""
import os,sys,json,subprocess,signal,time,fcntl,math
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
from console_events import ConsoleEvents,ExplorationConsole
def main():
    events=ConsoleEvents();display=ExplorationConsole(events,float(os.environ.get('THERMALNAV_CONSOLE_INTERVAL','10')))
    events.emit('BOOT','正在检查配置和复用 Docker 镜像；启动阶段报告传感器就绪状态')
    lock=open(os.environ.get('THERMALNAV_LOCK_FILE','/tmp/thermalnav_start_%s.lock'%os.getuid()),'w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Another ThermalNav session owns the simulation; stop its terminal first.')
    config=Path(os.environ.get('ROBOT_CONFIG_FILE',ROOT/'config/robot_scout_mini.yaml')).resolve()
    with config.open() as f:c=yaml.safe_load(f)
    if c['robot']['type']!='scout_mini':raise SystemExit('Only SCOUT MINI is maintained')
    stage=os.environ.get('ACTIVE_STAGE','exploration');headless=os.environ.get('HEADLESS','false')
    image=os.environ.get('SCOUT_IMAGE','thermal_dete_explore-scout:local');container=os.environ.get('SCOUT_CONTAINER','thermal_dete_explore_sim')
    def run(args,**kw):return subprocess.run(args,check=True,**kw)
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
    target_path=Path(os.environ.get('TARGET_CONFIG_FILE',ROOT/'ros2_pkgs/thermalnav_active/config/target_aware.yaml'))
    with target_path.open() as stream:startup_cfg=yaml.safe_load(stream)
    vlm_backend=startup_cfg.get('event_vlm_backend','http') if startup_cfg.get('event_vlm_enabled') and stage!='sensors' and os.environ.get('NBV_MODE')=='target_aware' else '未启用'
    events.emit('CONFIG',f"场景={scene} 机器人={c['robot']['type']} 阶段={stage} NBV={os.environ.get('NBV_MODE','geometry_only')} 分割={os.environ.get('REGION_SEGMENTATION_BACKEND','baseline')} VLM={vlm_backend} 模型={os.environ.get('VLM_MODEL','默认')} 仿真倍率={os.environ.get('SIM_REAL_TIME_FACTOR','1.0')}")
    if not world:
        if scene=='small_house':world=subprocess.check_output([sys.executable,str(ROOT/'scripts/prepare_small_house.py')],text=True).strip()
        else:world=str(ROOT/'ros2_pkgs/thermalnav_active/worlds/teaching_building_people.world')
    spawn=os.environ.get('SCOUT_SPAWN','4,-1,3.141592653589793' if scene=='small_house' else '0,-1.5,0')
    folder=Path(os.environ.get('THERMALNAV_RUN_DIR',ROOT/'log/scout_latest'));folder.mkdir(parents=True,exist_ok=True)
    events.emit('LOG',f'本轮日志：{folder}；终端每 {display.interval:g} 秒输出进度，动作/分割/VLM/异常变化即时输出')
    env=os.environ.copy();env.setdefault('ROS_DOMAIN_ID','0');env.setdefault('IGN_PARTITION','thermalnav_scout_'+env['ROS_DOMAIN_ID']);env['GZ_PARTITION']=env['IGN_PARTITION']
    (folder/'session.json').write_text(json.dumps(dict(pid=os.getpid(),domain=env['ROS_DOMAIN_ID'],partition=env['IGN_PARTITION'],container=container)))
    simenv=[]
    for name in ('ROS_DOMAIN_ID','IGN_PARTITION','GZ_PARTITION','RMW_IMPLEMENTATION','FASTRTPS_DEFAULT_PROFILES_FILE','FASTDDS_DEFAULT_PROFILES_FILE','DISPLAY','XAUTHORITY'):
        if name in env:simenv+=['-e',name+'='+env[name]]
    if headless=='false' and env.get('XAUTHORITY'):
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
        launch('gazebo',['docker','exec',*simenv,container,'setsid','--wait','bash','-c','echo $$ > "$1"; shift; source /opt/ros/humble/setup.bash; source /workspace/thermalnav/install/setup.bash; exec "$@"','owned',token,'ros2','launch',str(ROOT/'ros2_pkgs/thermalnav_gazebo/launch/scout.launch.py'),'robot_config:='+str(config),'world:='+world,'thermal_config:='+str(ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml'),'headless:='+headless,'spawn:='+spawn,'diagnostics:='+os.environ.get('SCOUT_DIAGNOSTICS','false'),'real_time_factor:='+os.environ.get('SIM_REAL_TIME_FACTOR','1.0')])
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image,PointCloud2
        rclpy.init();node=rclpy.create_node('scout_readiness');seen=set();subs=[]
        for typ,topic in ((Odometry,c['robot']['odom_topic']),(Image,c['thermal_camera']['image_topic']),(PointCloud2,c['lidar']['topic'])):
            subs.append(node.create_subscription(typ,topic,lambda m,t=topic:seen.add(t),qos_profile_sensor_data))
        deadline=time.monotonic()+100
        while len(seen)<3 and not stopping and time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.1)
            events.emit('SENSORS',f"等待传感器：已收到 {sorted(seen)}，需要 odom / LiDAR / Thermal",key='sensor_wait',interval=5.)
            if any(p.poll() is not None for p in procs):raise RuntimeError('Gazebo exited; see '+str(folder/'gazebo.log'))
        node.destroy_node();rclpy.shutdown()
        if len(seen)<3:raise RuntimeError('Sensor readiness timed out: '+str(seen))
        print('READY: '+c['robot']['type']+' / native monocular thermal / '+c['lidar'].get('model','GPU LiDAR')+'; odometry='+c['robot'].get('odometry_source','gazebo_wheel_encoder')+' (not SLAM)',flush=True)
        if stage!='sensors' and not stopping:
            lib=ROOT/'install/thermalnav_active/lib/thermalnav_active';thermal=ROOT/'ros2_pkgs/thermalnav_active/config/thermal.yaml';target=os.environ.get('TARGET_CONFIG_FILE',str(ROOT/'ros2_pkgs/thermalnav_active/config/target_aware.yaml'))
            common=['--ros-args','-p','use_sim_time:=true'];r=c['robot'];t=c['thermal_camera'];l=c['lidar'];imu=c['imu']
            with open(target) as stream:target_cfg=yaml.safe_load(stream)
            if os.environ.get('NBV_MODE','geometry_only')=='target_aware' and target_cfg.get('region_segmentation_backend')=='rose2':
                bridge=Path(target_cfg['rose2_bridge_directory']);(bridge/'inputs').mkdir(parents=True,exist_ok=True);(bridge/'results').mkdir(parents=True,exist_ok=True)
                env['ROSE2_DATA']=str(bridge);env['ROSE2_TEST_CONTAINER']='thermalnav_rose2_online_'+str(os.getpid())
                launch('rose2',['bash',str(ROOT/'config/docker/rose2/run.sh'),'--serve'])
            launch('thermal',[sys.executable,str(lib/'thermal_node.py'),*common,'-p','camera_topic:='+t['image_topic'].rsplit('/',1)[0],'-p','image_topic:='+t['image_topic'],'-p','info_topic:='+t['camera_info_topic']])
            launch('targets',[sys.executable,str(lib/'thermal_lidar_node.py'),*common,'-p','robot_config:='+str(config),'-p','target_config:='+target,'-p','target_log:='+str(folder/'targets.jsonl')])
            radius=math.hypot(r['length']/2,r['wheel_separation']/2+r['wheel_width']/2)+.02
            params=dict(robot_config=str(config),cmd_topic=r['cmd_topic'],odom_topic=r['odom_topic'],imu_topic=imu['topic'],scan_topic=l['topic'],mapping_max_range=l.get('mapping_max_range',min(10.,l['max_range'])),observation_modality='thermal_monocular_lidar',body_frame=r['base_frame'],lidar_frame=l['frame_id'],thermal_image_topic=t['image_topic'],thermal_info_topic=t['camera_info_topic'],max_speed=r['max_linear_velocity'],max_yaw_rate=r['max_angular_velocity'],footprint_radius=radius,rotation_radius=radius,floor_height=r.get('navigation_floor_height',-r['base_height']),odometry_source=r.get('odometry_source','gazebo_wheel_encoder'),autostart=stage=='exploration',execution_clock='simulation',nbv_mode=os.environ.get('NBV_MODE','geometry_only'),target_config_file=target,nbv_action_log=str(folder/'actions.jsonl'))
            cli=[]
            for k,v in params.items():cli+=['-p',k+':='+str(v).lower() if isinstance(v,bool) else k+':='+str(v)]
            remaps=[]
            for a,b in [('/robot0/robot_description','/robot_description')]:remaps+=['-r',a+':='+b]
            launch('bev_debug',[sys.executable,str(lib/'bev_debug_node.py'),*common,'-p','odom_topic:='+r['odom_topic']])
            launch('active',[sys.executable,str(lib/'scout_active.py'),*common,*cli,*remaps])
        if headless=='false' and os.environ.get('SCOUT_RVIZ','true')=='true':
            launch('rviz',['rviz2','-d',str(ROOT/'ros2_pkgs/thermalnav_active/config/pipeline.rviz'),'--ros-args','-r','__node:=rviz_thermalnav','-p','use_sim_time:=true'])
            events.emit('VIEW','单窗口：LiDAR BEV / Region BEV / 当前热图；主视图为 Thermal coverage + 青色实际轨迹 + 紫色规划路径')
        monitor=None;last_status={};idle_since=None;idle_limit=float(os.environ.get('THERMALNAV_IDLE_SECONDS','60'))
        if stage!='sensors':
            from std_msgs.msg import String
            rclpy.init();monitor=rclpy.create_node('scout_liveness')
            def status_cb(m):
                try:
                    packet=json.loads(m.data)
                    if not isinstance(packet,dict):raise ValueError('status_mapping')
                except (ValueError,TypeError):
                    events.emit('STATUS','状态暂不可解析',key='bad_status',interval=15.);return
                last_status.clear();last_status.update(packet)
                try:display.update(last_status,last_status.get('valid_pair_stamp'))
                except Exception as error:events.emit('STATUS','摘要格式化失败：'+type(error).__name__,key='bad_summary',interval=15.)
            monitor_sub=monitor.create_subscription(String,'/thermalnav/active_status',status_cb,10)
        while not stopping:
            if monitor:
                rclpy.spin_once(monitor,timeout_sec=.02)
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
        subprocess.run(['docker','exec',container,'bash','-c','if [[ -f "$1" ]]; then read -r pid < "$1"; kill -INT -- "-$pid" 2>/dev/null || true; fi','stop',token],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for p in procs:
            try:os.killpg(p.pid,signal.SIGINT)
            except ProcessLookupError:pass
        for p in procs:
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
        subprocess.run(['docker','exec',container,'bash','-c','if [[ -f "$1" ]]; then read -r pid < "$1"; kill -TERM -- "-$pid" 2>/dev/null || true; rm -f "$1"; fi','stop',token],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        for f in streams:f.close()
if __name__=='__main__':main()
