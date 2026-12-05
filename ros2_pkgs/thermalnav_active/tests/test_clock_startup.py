"""The world clock must drive ROS timers even if Gazebo omits global /clock."""
import ast,sys,os,tempfile,xml.etree.ElementTree as E
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch
import pytest,yaml
from test_rose2_startup import runtime
ROOT=Path(__file__).resolve().parents[3]


def test_sensor_messages_alone_and_repeated_clock_cannot_start_exploration():
    now=[0.];r=runtime.StartupReadiness(['/odom','/thermal','/scan'],lambda:now[0])
    for topic in r.topics:r.sensor(topic)
    assert not r.ready();r.observe_clock(10.);r.observe_clock(10.);assert not r.ready()
    r.observe_clock(10.02);assert r.ready()
    now[0]=2.1;assert not r.ready() # An early clock packet cannot mask a later stall.
    r.observe_clock(10.04);assert r.ready()
    r.observe_clock(.1);assert not r.ready() # Epoch reset needs new advancing data.
    r.observe_clock(.12);assert r.ready()


@pytest.mark.parametrize('world_name',['default','renamed_house'])
def test_actual_launch_uses_one_way_world_clock_remapped_to_ros_clock(tmp_path,world_name):
    # Execute the shipped launch setup with passive launch-action constructors.
    # Only Gazebo/ROS process execution is replaced; actual bridge/remap generation runs.
    path=ROOT/'ros2_pkgs/thermalnav_gazebo/launch/scout.launch.py'
    setup=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='setup')
    cfg=yaml.safe_load((ROOT/'config/robot_scout_mini.yaml').read_text())
    world=tmp_path/'input.sdf';world.write_text(f'<sdf version="1.8"><world name="{world_name}"/></sdf>')
    def add(parent,tag,text=None,**attrs):
        node=E.SubElement(parent,tag,attrs)
        if text is not None:node.text=str(text)
        return node
    def action(*args,**kwargs):return S(args=args,**kwargs)
    namespace=dict(os=os,sys=sys,tempfile=tempfile,E=E,__file__=str(path),load_config=lambda p:cfg,
        model=lambda cfg,spawn:(E.Element('model',name='robot'),'robot'),thermal_world=lambda text,cfg:text,
        add=add,ExecuteProcess=action,RegisterEventHandler=action,OnProcessExit=action,EmitEvent=action,Shutdown=action,Node=action)
    exec(compile(ast.Module(body=[setup],type_ignores=[]),str(path),'exec'),namespace)
    context=S(launch_configurations=dict(robot_config='robot.yaml',world=str(world),thermal_config='thermal.yaml',spawn='4,-1,3.14',real_time_factor='0.6',headless='true',diagnostics='false'))
    with patch.object(tempfile,'mkdtemp',return_value=str(tmp_path)):
        actions=namespace['setup'](context)
    bridge=next(a for a in actions if getattr(a,'package',None)=='ros_gz_bridge')
    clocks=[a for a in bridge.arguments if 'rosgraph_msgs/msg/Clock' in a]
    assert clocks==[f'/world/{world_name}/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock']
    assert (f'/world/{world_name}/clock','/clock') in bridge.remappings
    assert '/sim/chassis_contacts@ros_gz_interfaces/msg/Contacts[ignition.msgs.Contacts' in bridge.arguments
    # Exactly the topic set observed in the user's failed run: no global /clock.
    advertised={f'/world/{world_name}/clock','/odom','/thermal/image_raw'}
    assert clocks[0].split('@')[0] in advertised
