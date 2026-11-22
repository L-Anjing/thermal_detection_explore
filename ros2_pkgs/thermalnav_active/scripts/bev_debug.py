"""Two read-only raster views. Thermal renderer has no Region/Portal input."""
import colorsys
import math
import cv2
import numpy as np


def geometry_debug(occ,labels=None,portals=(),robot_cell=None,path=(),active_region=None,robot_yaw=None,annotations=True):
    occ=np.asarray(occ);rgb=np.full((*occ.shape,3),70,np.uint8);rgb[occ==0]=(235,235,235);rgb[occ==100]=(18,18,18)
    if labels is not None:
        labels=np.asarray(labels)
        if labels.shape!=occ.shape:raise ValueError('Geometry labels shape mismatch')
        for key in np.unique(labels[labels>0]):
            mask=(labels==key)&(occ==0);yy,xx=np.where(mask)
            if not len(xx):continue
            color=np.array(colorsys.hsv_to_rgb((int(key)*.61803398875)%1,.60,.95))*255
            rgb[mask]=(.35*rgb[mask]+.65*color).astype(np.uint8)
            if not annotations:continue
            boundary=mask&~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            rgb[boundary]=(20,20,20) if key!=active_region else (255,90,20)
            # Put IDs on an actual cell of that region, not an unknown centroid.
            center=np.array([np.median(xx),np.median(yy)]);idx=np.argmin((xx-center[0])**2+(yy-center[1])**2)
            cv2.putText(rgb,f'T{int(key):04d}',(int(xx[idx]),int(yy[idx])),cv2.FONT_HERSHEY_SIMPLEX,.32,(255,255,255),1,cv2.LINE_AA)
    if not annotations:
        if robot_cell is not None:cv2.circle(rgb,tuple(map(int,robot_cell)),2,(20,190,70),-1)
        return np.flipud(rgb).copy()
    for portal in portals:
        x,y=map(int,portal['cell']);color=(0,220,220) if portal.get('kind')=='measured_geometric_neck' else (200,70,240)
        if not portal.get('traversable',True):color=(255,50,30)
        if 0<=y<occ.shape[0] and 0<=x<occ.shape[1] and occ[y,x]==0:
            cv2.circle(rgb,(x,y),2,color,-1)
            if portal.get('portal_id'):cv2.putText(rgb,portal['portal_id'],(x+2,y-2),cv2.FONT_HERSHEY_SIMPLEX,.28,color,1,cv2.LINE_AA)
    if len(path)>1:
        cv2.polylines(rgb,[np.round(path).astype(np.int32)],False,(250,250,250),3)
        cv2.polylines(rgb,[np.round(path).astype(np.int32)],False,(180,35,220),1)
    if robot_cell is not None:
        cv2.circle(rgb,tuple(map(int,robot_cell)),2,(20,190,70),-1)
        if robot_yaw is not None:cv2.arrowedLine(rgb,tuple(map(int,robot_cell)),tuple(np.round(np.asarray(robot_cell)+5*np.array([math.cos(robot_yaw),math.sin(robot_yaw)])).astype(int)),(255,240,20),1,tipLength=.4)
    return np.flipud(rgb).copy()


def thermal_debug(occ,covered,targets=(),origin=0.,resolution=.2,robot_cell=None,camera_observation=None,trajectory=(),path=()):
    occ=np.asarray(occ);covered=np.asarray(covered,bool)
    if covered.shape!=occ.shape:raise ValueError('Thermal coverage shape mismatch')
    rgb=np.full((*occ.shape,3),50,np.uint8)
    if camera_observation is not None:
        # Existing measured surface-observation history is the Thermal BEV.
        # Navigation clearance and sparse NBV scoring samples must not clip it.
        observed=np.asarray(camera_observation)
        if observed.shape!=occ.shape:raise ValueError('Camera observation shape mismatch')
        rgb[observed==0]=(245,165,50)
        rgb[observed==100]=(225,225,225)
    else:
        # Legacy offline snapshots provide only the scoring coverage raster.
        rgb[occ==0]=(100,100,100);rgb[occ==100]=(25,25,25);rgb[covered&(occ==0)]=(245,165,50)
    for target in targets:
        p=target.get('position')
        if p is None:continue
        p=np.asarray(p,float)
        if p.shape!=(3,) or not np.isfinite(p).all():continue
        x,y=np.floor((np.asarray(p[:2])-origin)/resolution).astype(int)
        if 0<=x<occ.shape[1] and 0<=y<occ.shape[0]:
            covariance=np.asarray(target.get('covariance'),float)
            reliable=(target.get('state')=='localized_candidate' and covariance.shape==(3,3) and np.isfinite(covariance).all() and 0<=np.linalg.eigvalsh(covariance).min() and np.linalg.eigvalsh(covariance).max()<.8**2)
            color=(50,220,80) if reliable else (255,220,40)
            cv2.circle(rgb,(int(x),int(y)),2,color,-1)
            if target.get('target_id'):cv2.putText(rgb,target['target_id'],(int(x)+3,int(y)+3),cv2.FONT_HERSHEY_SIMPLEX,.28,color,1,cv2.LINE_AA)
    if len(trajectory)>1:cv2.polylines(rgb,[np.round(trajectory).astype(np.int32)],False,(30,180,65),1)
    if len(path)>1:cv2.polylines(rgb,[np.round(path).astype(np.int32)],False,(180,35,220),1)
    if robot_cell is not None:cv2.circle(rgb,tuple(map(int,robot_cell)),2,(220,220,220),-1)
    return np.flipud(rgb).copy()


def crop_known(occ,*images,padding=5):
    """Common debug-only crop; native OccupancyGrid coordinates remain untouched."""
    yy,xx=np.where(np.asarray(occ)>=0)
    if not len(xx):return list(images)
    h,w=occ.shape;x0=max(0,int(xx.min())-padding);x1=min(w,int(xx.max())+padding+1)
    y0=max(0,int(yy.min())-padding);y1=min(h,int(yy.max())+padding+1)
    return [image[h-y1:h-y0,x0:x1].copy() for image in images]
