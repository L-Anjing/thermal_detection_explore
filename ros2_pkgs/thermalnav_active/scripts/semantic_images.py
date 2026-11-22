"""Bind actual safe region IDs to synchronized thermal and the planning BEV."""
import base64
import copy
import hashlib
import zlib
import cv2
import numpy as np
from active_core import ray


def annotate(rgb,context,K,origin,R):
    meta=context['grid'];size=int(meta['size'])
    if not 1<=size<=2048:raise ValueError('grid_size')
    raw=zlib.decompressobj().decompress(base64.b64decode(meta['data']),size*size+1)
    if len(raw)!=size*size:raise ValueError('grid_data')
    occ=np.frombuffer(raw,np.int8).reshape(size,size)
    if hashlib.sha256(raw).hexdigest()[:20]!=context['map_version']:raise ValueError('map_version')
    res=float(meta['resolution']);offset=float(meta['origin'])
    def cell(x,y):return int((x-offset)/res),int((y-offset)/res)
    start=cell(*origin[:2]);height,width=rgb.shape[:2]
    image=rgb.copy();bev=np.full((size,size,3),128,np.uint8)
    bev[occ==0]=245;bev[occ==100]=0
    if meta.get('covered'):
        raw_covered=zlib.decompressobj().decompress(base64.b64decode(meta['covered']),size*size+1)
        if len(raw_covered)!=size*size:raise ValueError('covered_data')
        covered=np.frombuffer(raw_covered,np.uint8).reshape(size,size)>0
        bev[covered&(occ==0)]=(170,215,170)
    trail=context.get('trajectory',[])
    if len(trail)>1:cv2.polylines(bev,[np.array([cell(*p[:2]) for p in trail],np.int32)],False,(220,200,0),1)
    regions=copy.deepcopy(context['regions'])
    for region in regions:
        region['visible_in_rgb']=False
        for anchor in region['anchors']:
            point=np.array([anchor['x'],anchor['y'],anchor['z']]);local=R.T@(point-origin)
            if local[2]<=.1:continue
            pixel=K@local;u,v=pixel[:2]/pixel[2]
            if not (8<=u<width-8 and 12<=v<height-8):continue
            end=cell(*point[:2]);cells=list(ray(start,end))
            if any(not(0<=x<size and 0<=y<size) or occ[y,x]!=0 for x,y in cells):continue
            region.update(visible_in_rgb=True,rgb_anchor=[round(float(u/width),3),round(float(v/height),3)])
            cv2.circle(image,(int(u),int(v)),4,(0,255,255),-1)
            cv2.putText(image,region['id'],(int(u)+4,int(v)),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,255),1)
            break
        if region['anchors']:
            a=region['anchors'][0];x,y=cell(a['x'],a['y'])
            cv2.circle(bev,(x,y),3,(0,0,255),-1)
            cv2.putText(bev,region['id'],(x+3,y),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,255),1)
    cv2.circle(bev,start,3,(0,180,0),-1)
    pose=context.get('robot_pose')
    if pose:cv2.arrowedLine(bev,cell(*pose[:2]),cell(pose[0]+.8*np.cos(pose[2]),pose[1]+.8*np.sin(pose[2])),(0,180,0),2)
    ys,xs=np.where(occ!=-1)
    if len(xs):
        x0,x1=max(0,int(xs.min())-8),min(size,int(xs.max())+9)
        y0,y1=max(0,int(ys.min())-8),min(size,int(ys.max())+9)
        bev=bev[y0:y1,x0:x1]
    return image,bev,regions
