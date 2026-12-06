"""Run real startup control flow with in-memory ROS transport and passive children.

No simulator, Docker daemon, DDS socket or remote server is accessed by these tests.
"""
import json
import signal
import sys
import types
from pathlib import Path
from types import SimpleNamespace as S
import pytest
import yaml
from test_rose2_startup import runtime
ROOT=Path(__file__).resolve().parents[3]


def clock(value):return S(clock=S(sec=value,nanosec=0))


def fake_ros(monkeypatch,config,omit=None,stalled=False):
    state=S(events=[],trace=[],connected=False,stop=False,destroyed=False,handlers={})
    topics=[config['robot']['odom_topic'],config['thermal_camera']['image_topic'],config['lidar']['topic'],config['thermal_camera']['camera_info_topic'],config['imu']['topic']]
    state.events=[(t,S()) for t in topics if t!=omit]
    state.events += [('/clock',clock(1)),('/clock',clock(1 if stalled else 2))]
    if omit!='tf':state.events += [('tf',None)]
    class Node:
        def __init__(self,name):self.name=name;self.callbacks={};state.trace.append(('node',name))
        def create_subscription(self,typ,topic,callback,qos):self.callbacks[topic]=callback;return callback
        def destroy_node(self):
            if self.name=='scout_readiness':state.destroyed=True
            state.trace.append(('destroy',self.name))
    def spin_once(node,timeout_sec):
        if node.name!='scout_readiness':state.handlers[signal.SIGINT](None,None);return
        if not state.events:
            state.stop=True
            if state.handlers:state.handlers[signal.SIGINT](None,None)
            return
        topic,message=state.events.pop(0);state.trace.append(('received',topic))
        if topic=='tf':state.connected=True
        else:node.callbacks[topic](message)
    def module(name,**members):
        m=types.ModuleType(name);m.__dict__.update(members);monkeypatch.setitem(sys.modules,name,m);return m
    ros=module('rclpy',init=lambda:None,shutdown=lambda:None,try_shutdown=lambda:None,create_node=Node,spin_once=spin_once)
    ros.qos=module('rclpy.qos',qos_profile_sensor_data=object())
    ros.time=module('rclpy.time',Time=type('Time',(),{}))
    for parent,members in [('nav_msgs',{'Odometry':object}),('sensor_msgs',dict.fromkeys(('Image','PointCloud2','CameraInfo','Imu'),object)),('rosgraph_msgs',{'Clock':object}),('std_msgs',{'String':object})]:
        m=module(parent);m.msg=module(parent+'.msg',**members)
    class Buffer:
        def can_transform(self,*args):return state.connected
    module('tf2_ros',Buffer=Buffer,TransformListener=lambda *args:object())
    return state


def config():return yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text())


def test_received_messages_clock_and_tf_gate_readiness(monkeypatch):
    c=config();state=fake_ros(monkeypatch,c);messages=[]
    assert runtime.wait_sensor_ready(c,True,lambda:state.stop,messages.append,[])
    assert state.destroyed and messages[-1].startswith('READY:')
    assert state.trace[-2:]==[('received','tf'),('destroy','scout_readiness')]
    assert all(t in messages[-1] for t in (c['robot']['odom_topic'],c['thermal_camera']['camera_info_topic'],c['imu']['topic']))


@pytest.mark.parametrize('missing',['camera_info','tf','clock'])
def test_partial_inputs_do_not_pass_readiness(monkeypatch,missing):
    c=config();omit=c['thermal_camera']['camera_info_topic'] if missing=='camera_info' else ('tf' if missing=='tf' else None)
    state=fake_ros(monkeypatch,c,omit=omit,stalled=missing=='clock');messages=[]
    assert not runtime.wait_sensor_ready(c,True,lambda:state.stop,messages.append,[])
    assert state.destroyed and not any(m.startswith('READY:') for m in messages)
    if missing=='camera_info':assert c['thermal_camera']['camera_info_topic'] in messages[-1]
    if missing=='tf':assert 'odom <-' in messages[-1]
    if missing=='clock':assert 'missing or stalled' in messages[-1]


def test_external_timeout_reports_inputs_without_gazebo_bridge_advice(monkeypatch):
    c=config();state=fake_ros(monkeypatch,c)
    with pytest.raises(RuntimeError,match='algorithms were not started') as error:
        runtime.wait_sensor_ready(c,True,lambda:False,lambda m:None,[],timeout=0)
    assert 'ROS_DOMAIN_ID / DDS' in str(error.value) and '/world/' not in str(error.value)
    assert state.destroyed


@pytest.mark.parametrize('external,headless',[(False,True),(True,True),(True,False)])
def test_runtime_owns_only_gazebo_and_starts_algorithms_after_messages(monkeypatch,tmp_path,external,headless):
    c=config();state=fake_ros(monkeypatch,c);calls=[];killed=[]
    for key in list(runtime.os.environ):
        if key.startswith(('THERMALNAV_','MOCK_','ACTIVE_','SCOUT_','TARGET_CONFIG','NBV_','HEADLESS')):monkeypatch.delenv(key,raising=False)
    target=tmp_path/'target.yaml';target.write_text(yaml.safe_dump(dict(region_segmentation_backend='baseline',nbv_backend='cpp',nbv_async=True,hybrid_world=dict(enabled=external,thermal=True))))
    monkeypatch.setenv('THERMALNAV_SIMULATOR','external' if external else 'gazebo')
    monkeypatch.setenv('THERMALNAV_SCENE','teaching_building');monkeypatch.setenv('HEADLESS','true' if headless else 'false')
    monkeypatch.setenv('ROBOT_CONFIG_FILE',str(ROOT/'config/robot_scout_mini.yaml'))
    monkeypatch.setenv('TARGET_CONFIG_FILE',str(target));monkeypatch.setenv('NBV_MODE','target_aware')
    monkeypatch.setenv('THERMALNAV_RUN_DIR',str(tmp_path/'run'));monkeypatch.setenv('THERMALNAV_LOCK_FILE',str(tmp_path/'lock'))
    monkeypatch.setattr(runtime.signal,'signal',lambda sig,handler:state.handlers.__setitem__(sig,handler))
    monkeypatch.setattr(runtime.os,'killpg',lambda pid,sig:killed.append(pid))
    monkeypatch.setattr(runtime.time,'sleep',lambda value:None)
    def run(args,**kwargs):
        calls.append(args)
        if external:raise AssertionError('external startup attempted a simulator subprocess: '+str(args))
        return S(returncode=0,stdout='image-id\n')
    monkeypatch.setattr(runtime.subprocess,'run',run)
    monkeypatch.setattr(runtime.subprocess,'check_output',lambda args,**kw: 'image-id\n')
    class Process:
        def __init__(self,args,**kwargs):
            is_sim='docker'==args[0]
            if is_sim:assert not external and not state.destroyed
            else:assert state.destroyed,'algorithm started before the input gate completed'
            self.pid=100+len(calls);self.returncode=None;calls.append(args);state.trace.append(('process',args[0]))
        def poll(self):return None
        def wait(self,timeout):return 0
    monkeypatch.setattr(runtime.subprocess,'Popen',Process)
    runtime.main()
    session=json.loads((tmp_path/'run/session.json').read_text())
    if external:
        assert not any(args[0]=='docker' for args in calls)
        assert session['simulator']=='isaacsim' and session['container'] is None
        assert not (tmp_path/'run/gazebo.log').exists()
    else:
        sim=next(args for args in calls if 'setsid' in args)
        assert 'scout.launch.py' in ' '.join(sim)
        assert state.trace.index(('process','docker'))<state.trace.index(('node','scout_readiness'))
        assert session['simulator']=='gazebo'
    assert any('scout_active.py' in ' '.join(args) for args in calls)
    assert any('thermalnav_command_guard' in ' '.join(args) for args in calls)
    rviz=[args for args in calls if args[0]=='rviz2']
    assert bool(rviz)==(not headless)
    if rviz:
        profile=yaml.safe_load(Path(rviz[0][2]).read_text());manager=profile['Visualization Manager']
        assert manager['Views']['Current']['Class']=='rviz_default_plugins/Orbit'
        for topic in ('/thermalnav/hybrid/occupancy','/thermalnav/hybrid/thermal'):
            assert next(d for d in manager['Displays'] if d.get('Topic',{}).get('Value')==topic)['Enabled']
    assert killed and all(pid>=100 for pid in killed)


def test_external_cancellation_before_inputs_starts_no_children(monkeypatch,tmp_path):
    c=config();state=fake_ros(monkeypatch,c,omit='tf')
    monkeypatch.setenv('THERMALNAV_SIMULATOR','external');monkeypatch.delenv('MOCK_SEARCH_SENSOR_CONFIG',raising=False)
    monkeypatch.setenv('ROBOT_CONFIG_FILE',str(ROOT/'config/robot_scout_mini.yaml'))
    monkeypatch.setenv('THERMALNAV_RUN_DIR',str(tmp_path/'run'));monkeypatch.setenv('THERMALNAV_LOCK_FILE',str(tmp_path/'lock'));monkeypatch.setenv('HEADLESS','true')
    monkeypatch.setattr(runtime.signal,'signal',lambda sig,handler:state.handlers.__setitem__(sig,handler))
    def forbidden(*args,**kwargs):raise AssertionError('a child was launched before external messages/TF were ready')
    monkeypatch.setattr(runtime.subprocess,'Popen',forbidden);monkeypatch.setattr(runtime.subprocess,'run',forbidden);monkeypatch.setattr(runtime.subprocess,'check_output',forbidden)
    runtime.main();assert state.destroyed


def test_rviz_preserves_gazebo_and_respects_explicit_3d_opt_out(tmp_path):
    platform=config();source=runtime.ROOT/'ros2_pkgs/thermalnav_active/config/pipeline.rviz';before=source.read_bytes()
    assert runtime.rviz_configuration(platform,{},False,tmp_path)==source
    platform['lidar']['topic']='/test/isaac_lidar'
    path=runtime.rviz_configuration(platform,{'hybrid_world':{'enabled':False}},True,tmp_path)
    cfg=yaml.safe_load(path.read_text());manager=cfg['Visualization Manager']
    assert manager['Views']['Current']['Class']=='rviz_default_plugins/TopDownOrtho'
    assert not next(d for d in manager['Displays'] if d['Name']=='Thermal Surface / raw L16')['Enabled']
    assert next(d for d in manager['Displays'] if d['Name']=='Raw LiDAR 3D')['Topic']['Value']=='/test/isaac_lidar'
    assert source.read_bytes()==before
