"""Measured 3-D LiDAR association to radiometric candidates; no GT or stereo input."""
import numpy as np
import cv2
from thermal_core import detect_hot_regions


def localize(kelvin,points,K,distortion,cfg):
    detections,mask=detect_hot_regions(kelvin,cfg.get('threshold_kelvin',300.15),cfg.get('min_area',18),cfg.get('min_height',6))
    points=np.asarray(points,float);valid=np.isfinite(points).all(axis=1)&(points[:,2]>.15)&(np.linalg.norm(points,axis=1)<cfg.get('max_range',15.))
    points=points[valid];h,w=kelvin.shape
    if len(points):
        uv=cv2.projectPoints(points,np.zeros(3),np.zeros(3),K,np.asarray(distortion,float))[0][:,0]
        good=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);points=points[good];uv=uv[good]
        # Pixel Z-buffer keeps visible front surfaces, not an arbitrary nearest bbox point.
        px=np.floor(uv).astype(int);key=px[:,1]*w+px[:,0];order=np.argsort(points[:,2],kind='stable');_,first=np.unique(key[order],return_index=True);keep=order[first];points=points[keep];uv=uv[keep];px=px[keep]
    else:uv=np.empty((0,2));px=np.empty((0,2),int)
    out=[]
    for d in detections:
        x,y,bw,bh=[d[k] for k in ('x','y','width','height')];center=np.array([x+bw/2,y+bh/2,1.]);ray=np.linalg.solve(K,center);ray/=np.linalg.norm(ray)
        obs=dict(position=None,covariance=None,bearing=ray.tolist(),bbox=[x,y,bw,bh],confidence=float(d['score']),support=0,state='BEARING_ONLY',detector='radiometric_upright_hot_component',classification='suspected_person',human_confirmed=False,reason='insufficient_lidar_support',localization_method='lidar_projection')
        inset=cfg.get('bbox_inset',.08);inside=(uv[:,0]>=x+bw*inset)&(uv[:,0]<x+bw*(1-inset))&(uv[:,1]>=y+bh*inset)&(uv[:,1]<y+bh*(1-inset))
        hot=mask[px[:,1],px[:,0]]>0;ids=np.where(inside&hot)[0];candidates=[];minimum=cfg.get('min_valid_points',8)
        if len(ids)>=minimum:
            ids=ids[np.argsort(points[ids,2])];splits=np.where(np.diff(points[ids,2])>cfg.get('depth_cluster_gap',.3))[0]+1
            for group in np.split(ids,splits):
                if len(group)<minimum:continue
                z=points[group,2];depth=np.median(z);mad=float(np.median(np.abs(z-depth)));span=np.ptp(uv[group],axis=0)
                if mad>cfg.get('max_depth_mad',.2) or span[1]<min(4.,bh*.12) or span[0]<min(3.,bw*.10):continue
                # A broad background plane extending around the hot silhouette is not a person.
                nearby=(uv[:,0]>=x-bw)&(uv[:,0]<x+2*bw)&(uv[:,1]>=y)&(uv[:,1]<y+bh)
                exterior=nearby&~((uv[:,0]>=x)&(uv[:,0]<x+bw))&(np.abs(points[:,2]-depth)<max(.12,3*mad))
                if exterior.sum()>max(12,3*len(group)):continue
                # Reject isolated 3-D scatter even if it shares depth.
                xyz=points[group];p=np.median(xyz,axis=0);dist=np.linalg.norm(xyz-p,axis=1);keep=dist<max(.18,min(1.,np.median(dist)*3))
                if keep.sum()<minimum:continue
                xyz=xyz[keep];group=group[keep];score=len(group)*min(1.,np.ptp(uv[group,1])/max(1.,bh*.6))
                candidates.append((score,xyz,group,mad))
        candidates.sort(key=lambda a:a[0],reverse=True)
        if candidates:
            score,xyz,group,mad=candidates[0]
            if len(candidates)>1 and candidates[1][0]>.65*score:
                obs['reason']='ambiguous_depth_clusters'
            else:
                point=np.median(xyz,axis=0);scatter=np.median(np.abs(xyz-point),axis=0)*1.4826
                # Surface centroid uncertainty; never collapse correlated multi-frame samples to zero.
                sigma=np.maximum(scatter,np.array([.06,.12,cfg.get('range_noise_m',.04)]));cov=np.diag(sigma**2+cfg.get('range_noise_m',.04)**2)
                obs.update(position=point.tolist(),covariance=cov.tolist(),support=len(xyz),depth_m=float(point[2]),depth_mad_m=mad,state='POSITION_ESTIMATED',reason='zbuffer_hot_mask_coherent_depth_cluster')
        out.append(obs)
    return out
