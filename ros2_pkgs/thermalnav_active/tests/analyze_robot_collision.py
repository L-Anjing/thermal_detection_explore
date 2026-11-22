#!/usr/bin/env python3
"""Offline measured-joint collision projection; never a complete gait guarantee."""
import itertools,json,sqlite3,xml.etree.ElementTree as E
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull


def origin(el):
    m=np.eye(4)
    if el is not None:
        m[:3,3]=[float(x) for x in el.get('xyz','0 0 0').split()]
        m[:3,:3]=Rotation.from_euler('xyz',[float(x) for x in el.get('rpy','0 0 0').split()]).as_matrix()
    return m

@lru_cache(maxsize=2)
def description(xml):
    root=E.fromstring(xml);joints=root.findall('joint');links={e.get('name'):e for e in root.findall('link')};children={j.find('child').get('link') for j in joints}
    return joints,links,(set(links)-children).pop()


def collision_points(xml,angles,quaternion):
    joints,links,root=description(xml);trans={root:np.eye(4)}
    for _ in range(len(joints)+1):
        for j in joints:
            parent=j.find('parent').get('link');child=j.find('child').get('link')
            if parent not in trans or child in trans:continue
            mat=origin(j.find('origin'));axis=j.find('axis')
            if j.get('type') in ('revolute','continuous'):
                rot=np.eye(4);rot[:3,:3]=Rotation.from_rotvec(np.array([float(x) for x in axis.get('xyz','1 0 0').split()])*angles[j.get('name')]).as_matrix();mat=mat@rot
            trans[child]=trans[parent]@mat
    points=[];shapes=[]
    for name,link in links.items():
        if name not in trans:continue
        for collision in link.findall('collision'):
            geom=collision.find('geometry');p=[];kind=None
            if geom.find('box') is not None:
                size=np.array([float(x) for x in geom.find('box').get('size').split()]);p=np.array(list(itertools.product([-1,1],repeat=3)))*size/2;kind='box'
            elif geom.find('cylinder') is not None:
                c=geom.find('cylinder');rad=float(c.get('radius'));h=float(c.get('length'))/2;p=np.array([[rad*np.cos(a),rad*np.sin(a),z] for a in np.linspace(0,2*np.pi,65)[:-1] for z in [-h,h]]);kind='cylinder'
            elif geom.find('sphere') is not None:
                rad=float(geom.find('sphere').get('radius'));p=np.array([[rad*np.cos(a)*np.cos(b),rad*np.sin(a)*np.cos(b),rad*np.sin(b)] for a in np.linspace(0,2*np.pi,65)[:-1] for b in np.linspace(-np.pi/2,np.pi/2,9)]);kind='sphere'
            if kind:
                mat=trans[name]@origin(collision.find('origin'));points.extend((np.c_[p,np.ones(len(p))]@mat.T)[:,:3]);shapes.append(dict(link=name,kind=kind))
    points=np.asarray(points)@Rotation.from_quat(quaternion).as_matrix().T
    return points,shapes,root


def main():
    f=Path(__file__).resolve().parents[3]/'log/footprint_v351';db=sqlite3.connect(f/'scans.sqlite');xml=next(json.loads(x[0])['xml'] for x in db.execute('select meta from frames where stamp is null') if json.loads(x[0]).get('event')=='robot_description');samples=[]
    for target in (273.5,310.8):
        t,m=db.execute('select stamp,meta from frames where stamp is not null order by abs(stamp-?) limit 1',(target,)).fetchone();m=json.loads(m);points,shapes,root=collision_points(xml,dict(zip(m['joints']['names'],m['joints']['position'])),m['tf']['odom<-robot0/base']['quaternion']);xy=points[:,:2];hull=xy[ConvexHull(xy).vertices]
        samples.append(dict(stamp=t,target_stamp=target,joint_stamp=m['joints']['stamp'],body_pose=m['tf']['odom<-robot0/base'],root=root,collision_shapes=shapes,projected_collision_hull_relative_xy=hull.tolist(),max_fixed_articulation_sweep_radius=float(np.linalg.norm(xy,axis=1).max()),planning_radius=m['footprint_radius'],planning_rotation_radius=m['rotation_radius'],limits='Sampled URDF primitive surface projection at measured joints; not historical V3.5 joints, not all possible gait poses and not contact evidence.'))
    (f/'collision_outline.json').write_text(json.dumps(samples));print([(s['stamp'],s['max_fixed_articulation_sweep_radius']) for s in samples]);db.close()
if __name__=='__main__':main()
