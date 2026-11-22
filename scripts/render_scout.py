#!/usr/bin/env python3
"""Expand the pinned official MINI Xacro; change only simulator integration."""
import os,json,subprocess,tempfile,math
from pathlib import Path
import xml.etree.ElementTree as E
ROOT=Path(__file__).resolve().parents[1];pkg=ROOT/'ros2_pkgs/third_party/scout_description'
with tempfile.TemporaryDirectory(prefix='thermalnav_scout_index_') as temp:
 p=Path(temp);resource=p/'share/ament_index/resource_index/packages';resource.mkdir(parents=True);(resource/'scout_description').touch();(p/'share/scout_description').symlink_to(pkg,target_is_directory=True)
 env=os.environ.copy();env['AMENT_PREFIX_PATH']=str(p)+':'+env.get('AMENT_PREFIX_PATH','')
 raw=subprocess.check_output(['/opt/ros/humble/bin/xacro',str(pkg/'urdf/scout_mini.xacro'),'urdf_extras:='+str(pkg/'urdf/empty.urdf')],env=env)
r=E.fromstring(raw);keep={'base_link','inertial_link'}|{side+'_wheel_link' for side in ('front_left','rear_left','front_right','rear_right')}
for n in list(r):
 if n.tag=='link' and n.get('name') not in keep:r.remove(n)
 if n.tag=='joint' and (n.find('parent').get('link') not in keep or n.find('child').get('link') not in keep):r.remove(n)
 if n.tag=='gazebo':
  if n.get('reference') not in keep:r.remove(n);continue
  for child in list(n):
   if child.tag in ('plugin','sensor'):n.remove(child)
# The upstream STL's long axis is Y; MINI wheelbase is along X. Preserve the
# mesh and its CAD offset, register it to the actual four-wheel chassis frame.
for tag in ('visual','collision'):
 n=r.find("link[@name='base_link']/"+tag+'/origin');n.set('rpy','0 0 '+str(math.pi/2))
E.indent(r);E.ElementTree(r).write(pkg/'urdf/scout_thermalnav.urdf',encoding='unicode',xml_declaration=True)
header=(pkg/'urdf/scout_mini_wheel_1.xacro').read_text().split('<!--',1)[1].split('-->',1)[0]
(pkg/'LICENSE').write_text(header.strip()+'\n')
meta=dict(repository='https://github.com/agilexrobotics/ugv_gazebo_sim',commit='27633a956c845903ee630538afeb17fe70afdd84',source='scout/scout_description',adaptations=['ROS2 ament installation only; original source retained','Remove Classic plugins and extra cameras/lidar; use native Fortress systems','Register chassis STL long axis to wheelbase X with +90 degree yaw','Keep official masses, inertia, wheel joints and cylinder collisions'],wheel_radius_m=.08,wheelbase_m=.3132556,track_m=.4563536,base_height_m=.157,hardware_parameter_calibration=False)
(pkg/'upstream/provenance.json').write_text(json.dumps(meta,indent=2))
print('Expanded official MINI: four driven wheels; radius 0.08 m; no Classic plugin or extra sensor')
