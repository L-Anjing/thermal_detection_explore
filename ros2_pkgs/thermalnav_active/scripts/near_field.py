"""Shared TF/intrinsics/height-band visibility and analytic near-field bridge.

All outputs are Free-only coverage hypotheses; geometry is never written.
The old baseline is retained when forward_near_fill_enabled is false.
"""
import math
import numpy as np


def coverage_geometry(grid,origin,rotation,K,width,height):
    cfg=getattr(grid,'near_field_cfg',{});bands=np.asarray(cfg.get('z_bands',[.4,.9,1.4]),float)
    aggregation=cfg.get('aggregation','AND').upper();minimum=float(cfg.get('min_range_m',.5))
    if aggregation not in ('AND','OR') or bands.ndim!=1 or not len(bands) or not np.isfinite(bands).all():raise ValueError('invalid thermal coverage height bands/aggregation')
    ground=float(grid.ground.ground_z(*np.asarray(origin)[:2]));zcam=float(origin[2]-ground)
    pitch=math.asin(float(np.clip(rotation[2,2],-1.,1.)));vfov=2*math.atan2(height,2*K[1,1]);hfov=2*math.atan2(width,2*K[0,0])
    top=pitch+vfov/2;bottom=pitch-vfov/2;entries=[]
    for z in bands:
        delta=float(z-zcam)
        if abs(delta)<1e-10:entry=0. if bottom<=0<=top else math.inf
        elif delta<0:entry=-delta/math.tan(-bottom) if bottom<0 else math.inf
        else:entry=delta/math.tan(top) if top>0 else math.inf
        entries.append(entry if entry>=0 else math.inf)
    start=max(minimum,(max(entries) if aggregation=='AND' else min(entries)))
    return dict(camera_origin=np.asarray(origin).tolist(),camera_rotation=np.asarray(rotation).tolist(),K=np.asarray(K).tolist(),width=int(width),height=int(height),ground_normal=np.asarray(grid.ground.normal).tolist(),ground_offset=float(grid.ground.offset),z_cam=zcam,pitch=pitch,vfov_rad=vfov,hfov_rad=hfov,alpha_top=top,alpha_bot=bottom,z_bands=bands.tolist(),aggregation=aggregation,min_range_m=minimum,d_min_m=[float(d) if math.isfinite(d) else None for d in entries],d_start_m=float(start) if math.isfinite(start) else None,radius_m=float(start+grid.res) if math.isfinite(start) else None)


def ray_entry_distance(grid,origin,rotation,K,width,height,angles):
    """Exact linear frustum inequalities along each world-horizontal ray.

    Includes actual roll, principal point, measured ground-plane slope and
    optical near clipping. At off-axis yaw the entry is farther than the
    center formula (1/cos(delta_yaw) for a level camera). No fitted radius.
    """
    cfg=grid.near_field_cfg;angles=np.asarray(angles,float);cs=np.cos(angles);sn=np.sin(angles)
    n=np.asarray(grid.ground.normal);slope=-(n[0]*cs+n[1]*sn)/n[2]
    a=np.c_[cs,sn,slope]@rotation;ground=float(grid.ground.ground_z(*np.asarray(origin)[:2]));all_lower=[];all_upper=[]
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    coefficients=np.stack([a[:,2],fx*a[:,0]+cx*a[:,2],(width-cx)*a[:,2]-fx*a[:,0],fy*a[:,1]+cy*a[:,2],(height-cy)*a[:,2]-fy*a[:,1]],axis=1)
    for band in cfg.get('z_bands',[.4,.9,1.4]):
        b=np.array([0.,0.,ground+band-origin[2]])@rotation
        constants=np.array([b[2]-.1,fx*b[0]+cx*b[2],(width-cx)*b[2]-fx*b[0],fy*b[1]+cy*b[2],(height-cy)*b[2]-fy*b[1]])
        lower=np.full(len(angles),cfg.get('min_range_m',.5),float);upper=np.full(len(angles),np.inf);valid=np.ones(len(angles),bool)
        for i in range(5):
            aa=coefficients[:,i];bb=constants[i];positive=aa>1e-12;negative=aa<-1e-12
            bound=np.divide(-bb,aa,out=np.zeros_like(aa),where=np.abs(aa)>1e-12)
            lower=np.where(positive,np.maximum(lower,bound),lower);upper=np.where(negative,np.minimum(upper,bound),upper)
            valid &= (np.abs(aa)>1e-12)|(bb>=-1e-10)
        all_lower.append(np.where(valid&(upper>=lower)&(lower>=0),lower,np.inf));all_upper.append(upper)
    values=np.stack(all_lower)
    if cfg.get('aggregation','AND').upper()=='AND':
        # All bands must enter simultaneously; direct projection below remains
        # the final authority for finite upper clipping intervals.
        result=np.max(values,axis=0);result=np.where(result<=np.min(np.stack(all_upper),axis=0),result,np.inf)
    else:result=np.min(values,axis=0)
    return result


def free_ray_mask(grid,origin,cells,occ,endpoints=None):
    """Vectorized continuous supercover DDA, including diagonal wall corners."""
    cells=np.asarray(cells,int).reshape(-1,2);count=len(cells)
    if not count:return np.zeros(0,bool)
    p=(np.asarray(origin)[:2]-grid.origin)/grid.res;end=cells+.5 if endpoints is None else (np.asarray(endpoints)-grid.origin)/grid.res;delta=end-p
    current=np.tile(np.floor(p).astype(int),(count,1));step=np.sign(delta).astype(int)
    stride=np.divide(1.,np.abs(delta),out=np.full_like(delta,np.inf),where=np.abs(delta)>1e-12)
    border=np.where(step>0,current+1,current);cross=np.divide(border-p,delta,out=np.full_like(delta,np.inf),where=np.abs(delta)>1e-12)
    alive=np.ones(count,bool);active=np.ones(count,bool)
    def free(x,y):
        inside=(x>=0)&(y>=0)&(x<grid.size)&(y<grid.size);ok=np.zeros(count,bool);ok[inside]=occ[y[inside],x[inside]]==0;return ok
    limit=int(np.abs(cells-current).sum(axis=1).max())+4
    for _ in range(limit):
        alive &= ~active|free(current[:,0],current[:,1]);active &= alive
        for axis in range(2):
            if abs(p[axis]-round(p[axis]))<1e-10:
                on_line=(step[:,axis]==0)&active
                neighbor=current.copy();neighbor[:,axis]-=1
                alive &= ~on_line|free(neighbor[:,0],neighbor[:,1]);active &= alive
        done=np.all(current==cells,axis=1);active &= ~done
        if not active.any():break
        tie=(np.abs(cross[:,0]-cross[:,1])<1e-10)&active
        alive &= ~tie|(free(current[:,0]+step[:,0],current[:,1])&free(current[:,0],current[:,1]+step[:,1]));active &= alive
        advance_x=active&(tie|(cross[:,0]<cross[:,1]));advance_y=active&(tie|(cross[:,1]<cross[:,0]))
        current[:,0]+=advance_x*step[:,0];current[:,1]+=advance_y*step[:,1]
        cross[advance_x,0]+=stride[advance_x,0];cross[advance_y,1]+=stride[advance_y,1]
    return alive&np.all(current==cells,axis=1)


def coverage_components(grid,origin,rotation,K,width,height,body_pose=None,occ=None,max_range=7.):
    cfg=getattr(grid,'near_field_cfg',{});empty=dict(near=set(),footprint=set(),far=set(),geometry={})
    if not cfg.get('enabled',False):return empty
    if occ is None:occ=grid.occupancy()
    max_range=min(float(max_range),float(cfg.get('observation_range_m',7.)))
    origin=np.asarray(origin,float);rotation=np.asarray(rotation,float);K=np.asarray(K,float)
    if K[0,0]<=0 or K[1,1]<=0 or width<=0 or height<=0:return empty
    geometry=coverage_geometry(grid,origin,rotation,K,width,height);forward=rotation[:2,2]
    if np.linalg.norm(forward)<1e-6:return dict(empty,geometry=geometry)
    yaw=math.atan2(forward[1],forward[0]);half=geometry['hfov_rad']/2
    limit=float(cfg.get('observation_range_m',7.));near_extent=limit
    geometry.update(camera_yaw=yaw,body_pose=[float(v) for v in body_pose[:3]] if body_pose is not None else None)
    body_offset=math.dist(origin[:2],body_pose[:2]) if body_pose is not None else 0.
    extent=max(max_range,near_extent,body_offset+cfg.get('body_extent_m',.6))+grid.res
    sx,sy=grid.cell(origin);r=math.ceil(extent/grid.res)
    xx,yy=np.meshgrid(np.arange(max(0,sx-r),min(grid.size,sx+r+1)),np.arange(max(0,sy-r),min(grid.size,sy+r+1)))
    cells=np.c_[xx.ravel(),yy.ravel()];cells=cells[occ[cells[:,1],cells[:,0]]==0]
    if not len(cells):return dict(empty,geometry=geometry)
    xy=grid.origin+(cells+.5)*grid.res;delta=xy-origin[:2];dist=np.linalg.norm(delta,axis=1);angles=np.arctan2(delta[:,1],delta[:,0])
    offset=(angles-yaw+np.pi)%(2*np.pi)-np.pi
    forward_xy=np.array([math.cos(yaw),math.sin(yaw)]);left=np.array([-math.sin(yaw),math.cos(yaw)])
    along=delta@forward_xy;across=delta@left;near_points=xy.copy();center_inside=(np.abs(offset)<=half+1e-10)&(along>=0)
    # Rasterize the forward cone by actual square/cone intersection. Merely
    # testing centers leaves one-cell holes next to the lens and at FOV edges.
    normals=[forward_xy,math.sin(half)*forward_xy-math.cos(half)*left,math.sin(half)*forward_xy+math.cos(half)*left]
    possible=(along>=-1e-10)&(dist<=limit+grid.res)
    for normal in normals:possible &= delta@normal+grid.res*.5*np.abs(normal).sum()>=-1e-10
    intersects=center_inside.copy()
    for i in np.flatnonzero(possible&~center_inside):
        poly=[delta[i]+grid.res*np.array(q) for q in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))]
        for normal in normals:
            clipped=[]
            for first,second in zip(poly,poly[1:]+poly[:1]):
                aa=float(first@normal);bb=float(second@normal)
                if aa>=0:clipped.append(first)
                if (aa>=0)!=(bb>=0):clipped.append(first+(second-first)*aa/(aa-bb))
            poly=clipped
            if not poly:break
        area=abs(sum(first[0]*second[1]-first[1]*second[0] for first,second in zip(poly,poly[1:]+poly[:1]))) if len(poly)>=3 else 0.
        if area>1e-12:
            representative=np.mean(poly,axis=0);near_points[i]=origin[:2]+representative;intersects[i]=True
    offsets=np.array([[0.,0.],[-.499999,-.499999],[.499999,-.499999],[.499999,.499999],[-.499999,.499999]])*grid.res
    sample_xy=xy[:,None,:]+offsets
    near_candidates=np.concatenate((sample_xy,near_points[:,None,:]),axis=1);near_delta=near_candidates-origin[:2]
    candidate_angles=np.arctan2(near_delta[:,:,1],near_delta[:,:,0]);candidate_offset=(candidate_angles-yaw+np.pi)%(2*np.pi)-np.pi
    entries=np.full(candidate_angles.shape,np.inf)
    entries[possible]=ray_entry_distance(grid,origin,rotation,K,width,height,candidate_angles[possible].ravel()).reshape(-1,candidate_angles.shape[1])
    candidate_valid=(np.abs(candidate_offset)<=half+1e-10)&np.isfinite(entries)&(entries<=limit)&(np.linalg.norm(near_delta,axis=2)<=entries+grid.res+1e-9)
    candidate_valid &= possible[:,None]
    near=np.any(candidate_valid,axis=1);choice=np.argmax(candidate_valid,axis=1);near_points=near_candidates[np.arange(len(cells)),choice]
    selected_entries=entries[np.arange(len(cells)),choice][near]
    geometry['edge_radius_max_m']=float(np.max(selected_entries)+grid.res) if len(selected_entries) else 0.
    # Five subcell samples rasterize the SAME calibrated band frustum. Every
    # accepted cell has one concrete in-frustum column/ray, not an invented
    # outside-FOV observation. This removes stride-2 and edge aliasing seams.
    floor=grid.ground.ground_z(sample_xy[:,:,0],sample_xy[:,:,1]);bands=np.asarray(geometry['z_bands'])
    samples=np.empty((len(cells),len(offsets),len(bands),3));samples[:,:,:,:2]=sample_xy[:,:,None,:];samples[:,:,:,2]=floor[:,:,None]+bands
    optical=(samples-origin)@rotation;uv=optical@K.T;uv=uv[:,:,:,:2]/np.maximum(optical[:,:,:,2,None],1e-9)
    projected=(optical[:,:,:,2]>.1)&(uv[:,:,:,0]>=0)&(uv[:,:,:,0]<width)&(uv[:,:,:,1]>=0)&(uv[:,:,:,1]<height)
    projected=np.all(projected,axis=2) if geometry['aggregation']=='AND' else np.any(projected,axis=2)
    sample_dist=np.linalg.norm(sample_xy-origin[:2],axis=2);projected &= (sample_dist>geometry['min_range_m'])&(sample_dist<=max_range)
    far=np.any(projected,axis=1)&(along>=-1e-10);far_points=sample_xy[np.arange(len(cells)),np.argmax(projected,axis=1)]
    footprint=np.zeros(len(cells),bool)
    if body_pose is not None:
        bx,by,heading=body_pose[:3];c,s=math.cos(heading),math.sin(heading);local=np.c_[c*(xy[:,0]-bx)+s*(xy[:,1]-by),-s*(xy[:,0]-bx)+c*(xy[:,1]-by)]
        for rx,ry,hx,hy in cfg.get('rectangles',[]):footprint |= (np.abs(local[:,0]-rx)<=hx+1e-10)&(np.abs(local[:,1]-ry)<=hy+1e-10)
    near_indices=np.flatnonzero(near);far_indices=np.flatnonzero(far)
    near_visible=np.zeros(len(cells),bool);far_visible=np.zeros(len(cells),bool)
    near_visible[near_indices]=free_ray_mask(grid,origin,cells[near_indices],occ,near_points[near_indices])
    far_visible[far_indices]=free_ray_mask(grid,origin,cells[far_indices],occ,far_points[far_indices])
    def values(mask):return set(map(tuple,cells[mask].tolist()))
    return dict(near=values(near_visible),footprint=values(footprint),far=values(far_visible),geometry=geometry)



def near_field_cells(grid,origin,rotation,K,width,body_pose=None,occ=None,height=None):
    # Height is supplied by all production callers; infer only for old direct
    # callers whose calibrated principal point is centered.
    height=int(round(2*K[1,2])) if height is None else height
    model=coverage_components(grid,origin,rotation,K,width,height,body_pose,occ,max_range=0.)
    return model['near'],model['footprint']


def body_from_view(origin,rotation,view):
    offset,body_camera_rotation,*_=view;body_rotation=np.asarray(rotation)@np.asarray(body_camera_rotation).T
    position=np.asarray(origin)-body_rotation@np.asarray(offset)
    return position[0],position[1],math.atan2(body_rotation[1,0],body_rotation[0,0])


def platform_near_field_config(platform,enabled,thermal=None,observation_range=7.):
    thermal=thermal or {};r=platform['robot'];rectangles=[(0.,0.,r['length']/2,r['width']/2)]
    for x in (-r['wheelbase']/2,r['wheelbase']/2):
        for y in (-r['wheel_separation']/2,r['wheel_separation']/2):rectangles.append((x,y,r['wheel_radius'],r['wheel_width']/2))
    return dict(enabled=bool(enabled),z_bands=thermal.get('coverage_height_bands_m',[.4,.9,1.4]),aggregation=thermal.get('coverage_height_aggregation','AND'),min_range_m=thermal.get('coverage_min_horizontal_range_m',.5),observation_range_m=observation_range,rectangles=rectangles,body_extent_m=max(r['length'],r['wheel_separation']+r['wheel_width'])/2)
