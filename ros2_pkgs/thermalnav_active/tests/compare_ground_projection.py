#!/usr/bin/env python3
"""Replay one captured current-scan dataset; prints metrics, writes no report.

Input NPZ frames: points (odom), raw (lidar), origin, R, t, base_R, state.
The evaluation plane is frozen from the first stationary raw scan, independent
of subsequent online ground estimates. It is a flat-scene reference, not GT.
Optional --linefit-library is a C ABI adapter of the upstream reference library:
classify_ground(float* sensor_centered_gravity_aligned_xyz,int n,double height,int* labels).
The upstream algorithm is used unchanged; its visualization is disabled.
"""
import argparse,ctypes,importlib.util,sys,time,subprocess,tempfile,shutil
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid,astar
from ground_projection import GroundReference

def build_linefit_reference(source):
 """Compile upstream computational sources unchanged, with POD XYZ storage.

 PCL is only the point container/viewer dependency in these three kernels.
 Replacing that storage with vector<XYZ> and disabling the unused viewer keeps
 this offline comparison independent from production PCL/ROS installations.
 Reference: https://github.com/baiyeweiguang/linefit_ground_segmentation_ros2
 """
 temp=tempfile.TemporaryDirectory(prefix='thermalnav_linefit_');root=Path(temp.name)
 source=Path(source)/'linefit_ground_segmentation'
 shutil.copytree(source,root/'upstream')
 stub=root/'stubs/pcl';stub.mkdir(parents=True)
 (stub/'point_types.h').write_text('#pragma once\nnamespace pcl {struct PointXYZ {float x=0,y=0,z=0;};}\n')
 (stub/'point_cloud.h').write_text('#pragma once\n#include <vector>\n#include <memory>\n#include <iostream>\nnamespace pcl {template<class T> struct PointCloud:public std::vector<T> {using Ptr=std::shared_ptr<PointCloud<T>>;using ConstPtr=std::shared_ptr<const PointCloud<T>>;};}\n')
 (root/'upstream/include/ground_segmentation/viewer.h').write_text('#pragma once\n#include <list>\n#include "ground_segmentation/typedefs.h"\nstruct Viewer {void visualize(const std::list<PointLine>&,PointCloud::ConstPtr,PointCloud::ConstPtr,PointCloud::ConstPtr) {}};\n')
 wrapper=root/'adapter.cc'
 wrapper.write_text('''#include "ground_segmentation/ground_segmentation.h"
#include <sstream>
extern "C" void classify_ground(const float* xyz,int n,double height,int* labels){
 GroundSegmentationParams p;p.sensor_height=height;p.r_min_square=.25*.25;p.r_max_square=400.;p.n_bins=120;p.n_segments=180;p.max_dist_to_line=.065;p.max_slope=.15;p.max_error_square=.025*.025;p.max_start_height=.12;p.max_long_height=.08;p.n_threads=1;
 GroundSegmentation segmentation(p);PointCloud points;points.resize(n);
 for(int i=0;i<n;i++){points[i].x=xyz[3*i];points[i].y=xyz[3*i+1];points[i].z=xyz[3*i+2];}
 std::vector<int> result;std::ostringstream sink;auto previous=std::cout.rdbuf(sink.rdbuf());segmentation.segment(points,&result);std::cout.rdbuf(previous);
 for(int i=0;i<n;i++)labels[i]=result[i];
}
''')
 library=root/'comparison.so'
 command=['g++','-O3','-shared','-fPIC','-std=c++17','-pthread','-include','limits','-include','cmath','-include','Eigen/Dense','-I'+str(root/'stubs'),'-I'+str(root/'upstream/include'),'-I/usr/include/eigen3']
 command += [str(root/'upstream/src'/name) for name in ('ground_segmentation.cc','segment.cc','bin.cc')]
 subprocess.run(command+[str(wrapper),'-o',str(library)],check=True)
 return temp,library


p=argparse.ArgumentParser();p.add_argument('capture');p.add_argument('--legacy-core');p.add_argument('--linefit-library');p.add_argument('--linefit-source',help='clone of the upstream ROS2 reference; builds offline adapter in /tmp');p.add_argument('--stride',type=int,default=1);a=p.parse_args()
D=np.load(a.capture,allow_pickle=True)['frames'][::a.stride]
first=next(d for d in D if d['raw'] is not None)
raw=first['raw'];raw=raw[np.isfinite(raw).all(axis=1)]
reference=GroundReference();reference.update(raw@first['R'].T+first['origin'],first['origin'])
assert reference.ready
print('REFERENCE frozen first raw scan plane',reference.normal,reference.offset,flush=True)
legacy=None
if a.legacy_core:
 spec=importlib.util.spec_from_file_location('legacy_core',a.legacy_core);legacy=importlib.util.module_from_spec(spec);sys.modules['legacy_core']=legacy;spec.loader.exec_module(legacy)
lib=None
if a.linefit_source:
 linefit_temp,a.linefit_library=build_linefit_reference(a.linefit_source)
if a.linefit_library:
 lib=ctypes.CDLL(a.linefit_library);lib.classify_ground.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.c_int,ctypes.c_double,ctypes.POINTER(ctypes.c_int)]
class LinefitReference(GroundReference):
 def classify(self,points,origin,max_height=1.7,update=True):
  pg,po,uncertain,diagnostic=super().classify(points,origin,max_height,update)
  n=self.normal;axis=np.cross([0.,0.,1.],n)
  if np.linalg.norm(axis)<1e-8:axis=np.array([1.,0.,0.])
  axis/=np.linalg.norm(axis);second=np.cross(n,axis)
  xyz=np.ascontiguousarray(np.c_[(points-origin)@axis,(points-origin)@second,(points-origin)@n],dtype=np.float32)
  labels=np.zeros(len(xyz),np.int32)
  lib.classify_ground(xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),len(xyz),float(self.heights(origin)),labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
  pg=(labels==1)&self.ready;po&=~pg
  return pg,po,~(pg|po),diagnostic

methods=['legacy','corrected']+(['linefit'] if lib else [])
for method in methods:
 g=legacy.Grid(size=140) if method=='legacy' and legacy else Grid(size=140,ground_method='legacy_height_threshold' if method=='legacy' else 'height_threshold')
 if method=='linefit':g.ground=LinefitReference()
 # Real obstacles may be occluded in a later scan: a current-scan absence is
 # not evidence that their persistent occupied cells are false positives.
 measured_obstacle_columns=set()
 for d in D:
  pts=d['points'];pts=pts[np.isfinite(pts).all(axis=1)];h=reference.heights(pts)
  local=(pts-d['base'])@d['base_R'];body=np.all((local>[-.45,-.22,-.2])&(local<[.4,.22,.2]),axis=1)
  measured_obstacle_columns.update(g.cell(p) for p in pts[(h>=.09)&(h<=1.7)&~body])
 fp=[];miss=[];recall=[];duration=[];integration=[];bev_fp=[];fragments=[];states=set();routes=0;tested=0
 for i,d in enumerate(D):
  pts=d['points'];o=d['origin'];pts=pts[np.isfinite(pts).all(axis=1)];r=np.linalg.norm(pts-o,axis=1);pts=pts[(r>.55)&(r<100)]
  # Match online calibrated body self filter.
  local=(pts-d['base'])@d['base_R'];pts=pts[~np.all((local>[-.45,-.22,-.2])&(local<[.4,.22,.2]),axis=1)]
  truth=reference.heights(pts);within=np.linalg.norm(pts-o,axis=1)<=10.;ground=(np.abs(truth)<.035)&within;obstacle=(truth>.18)&(truth<1.6)&within
  start=time.perf_counter()
  if method=='legacy':h=pts[:,2]+.33;pg=np.abs(h)<.08;po=(h>=.12)&(h<=1.7)
  else:
   pg,po,_,_=g.ground.classify(pts,o)
  duration.append((time.perf_counter()-start)*1000)
  fp.append(int(np.sum(ground&po)));miss.append(int(np.sum(obstacle&~po)));recall.append(float(np.mean(pg[ground])) if ground.any() else 0.)
  tick=time.perf_counter();g.integrate(pts[::2],o,d['t']);integration.append((time.perf_counter()-tick)*1000)
  ground_cells={g.cell(x) for x in pts[ground]}
  occ=g.occupancy();bev_fp.append(sum(g.inside(c) and occ[c[1],c[0]]==100 for c in ground_cells-measured_obstacle_columns))
  fragments.append(cv2.connectedComponents((occ==100).astype(np.uint8))[0]-1)
  if i%12==0:
   safe=g.safe();startcell=g.cell(d['base']);targets=[g.cell(x) for x in pts[ground] if 1<np.linalg.norm(x[:2]-d['base'][:2])<2]
   targets=sorted(set(c for c in targets if g.inside(c) and safe[c[1],c[0]]))
   if targets:tested+=1;routes+=bool(astar(startcell,targets[len(targets)//2],safe))
  states.add(d['state'].get('state','STAND'))
 print('METRIC',method,dict(frames=len(D),states=sorted(states),false_ground_points_mean=round(float(np.mean(fp)),2),false_ground_points_max=max(fp),obstacle_missed_total=sum(miss),ground_recall=round(float(np.mean(recall)),4),segmentation_ms_mean=round(float(np.mean(duration)),3),segmentation_ms_p95=round(float(np.percentile(duration,95)),3),integration_ms_mean=round(float(np.mean(integration)),3),integration_ms_p95=round(float(np.percentile(integration,95)),3),false_occupied_ground_cells_mean=round(float(np.mean(bev_fp)),2) if bev_fp else None,false_occupied_ground_cells_max=max(bev_fp) if bev_fp else None,occupied_components_mean=round(float(np.mean(fragments)),2) if fragments else None,safe_astar_success=f'{routes}/{tested}'),flush=True)
