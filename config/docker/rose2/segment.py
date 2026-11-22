#!/usr/bin/env python3
"""Frozen file input -> upstream ROSE -> upstream ROSE2. No planner/ROS2 input."""
import argparse,json,time,traceback,random,sys,os
from pathlib import Path
import numpy as np,cv2
sys.path.insert(0,os.environ.get('ROSE2_SOURCE_ROOT','/opt/ROSE2')+'/src')
from rose_v1_repo.fft_structure_extraction import FFTStructureExtraction
from rose_v2_repo import minibatch,parameters
p=argparse.ArgumentParser();p.add_argument('--data',default='/rose_data');p.add_argument('--frame',required=True);p.add_argument('--inputs',type=Path);p.add_argument('--results',type=Path);a=p.parse_args();root=Path(a.data);folder=(a.inputs or root/'inputs')/a.frame
meta=json.loads((folder/'metadata.json').read_text());occ=np.load(folder/'snapshot.npz')['occ'];original=occ.copy()
if not set(np.unique(occ)).issubset({-1,0,100}):raise ValueError('Trinary LiDAR occupancy required')
# Same encoding as upstream MsgUtils.fromOccupancyGridToImg: unknown 200, not Free 255.
image=np.where(occ==0,255,np.where(occ==100,0,200)).astype(np.uint8)
yy,xx=np.where(occ>=0)
if len(xx):
    x0=max(0,int(xx.min())-5);x1=min(occ.shape[1],int(xx.max())+6);y0=max(0,int(yy.min())-5);y1=min(occ.shape[0],int(yy.max())+6)
else:x0=y0=0;x1=occ.shape[1];y1=occ.shape[0]
roi=image[y0:y1,x0:x1].copy();side=2*((max(roi.shape)+1)//2)
image=np.full((side,side),200,np.uint8);image[:roi.shape[0],:roi.shape[1]]=roi
offset=np.array([x0,y0],float)
result=dict(frame=a.frame,source='upstream_ROSE_then_ROSE2',commit='3a010b9e6bb2477de3b5b46208ebfccd71dfafbf',resolution=meta['resolution'],origin=meta['origin'],frame_id=meta['frame_id'],shape=list(occ.shape),encoding=dict(free=255,occupied=0,unknown=200),rooms_voronoi=False,compatibility=['DBSCAN keyword arguments','lazy unused Voronoi import'],success=False,parameters='upstream ParameterObj defaults; ROSE peak_height=.2, par=50, filter=.18',seed=0)
raw=np.zeros(occ.shape,np.int32);clean=np.zeros(occ.shape,np.uint8);started=time.perf_counter();random.seed(0);np.random.seed(0)
try:
    rose=FFTStructureExtraction(image,peak_height=.2,par=50);rose.process_map();result['main_directions']=list(map(float,rose.main_directions))
    rose.simple_filter_map(.18);rose.generate_initial_hypothesis_simple();rose.find_walls_flood_filing();structure=rose.analysed_map.astype(np.uint8);clean[y0:y1,x0:x1]=structure[:y1-y0,:x1-x0]
    params=parameters.ParameterObj();params.comp=list(rose.main_directions)
    algorithm=minibatch.Minibatch();algorithm.start_main(parameters,params,structure,image,None,False)
    rooms=algorithm.rooms_th1 or [];polygons=[]
    for i,room in enumerate(rooms,1):
        exterior=np.asarray(room.exterior.coords,float)+offset;cv2.fillPoly(raw,[np.round(exterior).astype(np.int32)],i)
        for hole in room.interiors:cv2.fillPoly(raw,[np.round(np.asarray(hole.coords)+offset).astype(np.int32)],0)
        polygons.append(exterior.tolist())
    result.update(success=bool(rooms),raw_rooms=len(rooms),polygons_pixels=polygons)
    if not rooms:result['error']='Upstream ROSE2 returned no rooms'
except Exception as e:
    result['error']=type(e).__name__+': '+str(e);traceback.print_exc()
labels=np.where(occ==0,raw,0).astype(np.int32)
result['processing_roi_cells']=[x0,y0,x1,y1]
result['input_adapter']='crop measured ROI, pad bottom/right Unknown to square, no resampling; labels padded back to original grid'
result.update(seconds=time.perf_counter()-started,raw_unknown_intrusion=int(np.count_nonzero((raw>0)&(occ<0))),raw_occupied_intrusion=int(np.count_nonzero((raw>0)&(occ==100))),masked_unknown_intrusion=int(np.count_nonzero((labels>0)&(occ<0))),unassigned_free=int(np.count_nonzero((occ==0)&(labels==0))),free_cells=int(np.count_nonzero(occ==0)),regions=len(np.unique(labels[labels>0])))
if not np.array_equal(original,occ):raise AssertionError('Source occupancy changed')
out=(a.results or root/'results')/a.frame;out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(out/'rose2.npz',labels=labels,raw_labels=raw,clean_structure=clean,occ=occ,resolution=meta['resolution'],origin=np.asarray(meta['origin']),frame_id=meta['frame_id'])
(out/'rose2.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('polygons_pixels',)}),flush=True)

if not result["success"]:sys.exit(2)
