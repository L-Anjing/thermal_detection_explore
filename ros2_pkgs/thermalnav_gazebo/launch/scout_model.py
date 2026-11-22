"""Use the expanded AgileX MINI links/collisions/inertia, not a proxy chassis."""
import copy,tempfile,subprocess,xml.etree.ElementTree as E
from pathlib import Path

def scout_base(c,spawn):
    pkg=Path(__file__).resolve().parents[2]/'third_party/scout_description'
    if not pkg.exists():
        from ament_index_python.packages import get_package_share_directory
        pkg=Path(get_package_share_directory('scout_description'))
    urdf=E.parse(pkg/'urdf/scout_thermalnav.urdf').getroot();source=copy.deepcopy(urdf)
    for mesh in source.findall('.//mesh'):
        value=mesh.get('filename','')
        if value.startswith('package://scout_description/'):
            mesh.set('filename','file://'+str(pkg/value.split('package://scout_description/',1)[1]))
    with tempfile.TemporaryDirectory(prefix='thermalnav_scout_') as temp:
        p=Path(temp)/'robot.urdf';E.ElementTree(source).write(p)
        result=subprocess.run(['ign','sdf','-p',str(p)],check=True,capture_output=True,text=True)
    sdf=E.fromstring(result.stdout[result.stdout.index('<sdf'):]).find('model')
    sdf.set('name',c['robot'].get('sim_model_name','thermalnav_scout_mini'))
    pose=sdf.find('pose')
    if pose is None:pose=E.SubElement(sdf,'pose')
    pose.text=' '.join(map(str,[spawn[0],spawn[1],c['robot']['base_height'],0,0,spawn[2]]))
    chassis=sdf.find("link[@name='base_link']")
    if chassis is None:raise ValueError('SCOUT base lost during URDF conversion')
    return sdf,urdf,chassis
