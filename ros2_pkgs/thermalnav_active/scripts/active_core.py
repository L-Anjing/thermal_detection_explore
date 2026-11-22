"""Original lightweight geometry/visibility/navigation primitives; no ROS or GT.

Coverage means frame-evidenced visibility of a configured height band, never
person detection. BEV is a conservative 2D occlusion approximation: any obstacle
or unknown cell blocks a ray, including low obstacles. Flat-floor navigation
uses measured LiDAR rays only. No synthetic no-return/deskew timestamps.
"""
import heapq
import math
from dataclasses import dataclass
import cv2
import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def ray(a, b):
    x, y = a; ex, ey = b
    dx, dy = abs(ex-x), abs(ey-y)
    sx, sy = (1 if x < ex else -1), (1 if y < ey else -1)
    err = dx-dy
    while True:
        yield x, y
        if (x, y) == (ex, ey):
            break
        e = 2*err
        if e > -dy:
            err -= dy; x += sx
        if e < dx:
            err += dx; y += sy


from ground_projection import GroundReference


class Grid:
    def __init__(self, resolution=.2, size=240, floor=-.33, height=1.7, ground_method="height_threshold"):
        self.res = resolution; self.size = size; self.floor = floor; self.height = height
        self.origin = -size*resolution/2
        self.log = np.zeros((size, size), np.float32)
        self.covered = np.zeros((size, size), bool)
        self.camera_mask = np.zeros((size, size), np.uint8)
        self.last_seen = np.full((size, size), -1., np.float64)
        self.angle = np.zeros((size, size), np.float32)
        self.quality = np.zeros((size, size), np.float32)
        self.distance = np.zeros((size, size), np.float32)
        self.last_scan = -1.; self.frames = 0
        self.visual_samples = 0; self.visual_new = 0
        self.ground=GroundReference(floor,ground_method)
        self.ground_support=np.zeros((size,size),bool)
        self.clearance=np.zeros((size,size),np.uint8)
        # Measured non-ground height-bin evidence; kept independently of support.
        self.obstacle_voxels={}

    def cell(self, p):
        return int(math.floor((p[0]-self.origin)/self.res)), int(math.floor((p[1]-self.origin)/self.res))

    def world(self, c):
        return self.origin+(c[0]+.5)*self.res, self.origin+(c[1]+.5)*self.res

    def inside(self, c):
        return 0 <= c[0] < self.size and 0 <= c[1] < self.size

    def occupancy(self):
        out = np.full(self.log.shape, -1, np.int8)
        out[self.log <= -.8] = 0; out[self.log >= .8] = 100
        return out

    def integrate(self, points, origin, stamp, max_range=10., update_ground=True):
        if stamp <= self.last_scan:
            return {'rejected': 'non-increasing scan stamp'}
        start = self.cell(origin)
        if not self.inside(start):return {'rejected':'sensor outside bounded map'}
        points=np.asarray(points)
        valid=np.isfinite(points).all(axis=1)
        lengths=np.linalg.norm(points-origin,axis=1)
        points=points[valid&(lengths>=.25)&(lengths<=100.)]
        ground,obstacle,uncertain,diagnostic=self.ground.classify(points,origin,self.height,update_ground)
        heights=self.ground.heights(points);sensor_height=float(self.ground.heights(origin))
        hit=set();free=set();rays=0;free_voxels=set();hit_voxels=set()
        for p,is_ground,is_obstacle,h in zip(points,ground,obstacle,heights):
            if not (is_ground or is_obstacle or h>self.height):continue
            length=np.linalg.norm(p-origin);within=length<=max_range
            endpoint=p if within else origin+(p-origin)*(max_range/length)
            ray_height=h if within else sensor_height+(h-sensor_height)*(max_range/length)
            end=self.cell(endpoint)
            if not self.inside(end):continue
            if is_ground and within:self.ground_support[end[1],end[0]]=True
            if is_obstacle and within:
                hit.add(end);hit_voxels.add((*end,int(h/.1)))
            cells=list(ray(start,end))
            # Intersect the 3D beam with each XY cell, rather than sampling one
            # height per cell. A near-vertical ground beam can cross both
            # clearance bands inside the sensor cell; a center-only sample
            # loses that real evidence and leaves an artificial Unknown hole.
            indices=np.asarray(cells);lower=indices*self.res+self.origin
            delta=endpoint[:2]-origin[:2]
            enter=np.zeros(len(cells));leave=np.ones(len(cells))
            for axis in (0,1):
                if abs(delta[axis])<1e-10:continue
                ta=(lower[:,axis]-origin[axis])/delta[axis]
                tb=(lower[:,axis]+self.res-origin[axis])/delta[axis]
                enter=np.maximum(enter,np.minimum(ta,tb));leave=np.minimum(leave,np.maximum(ta,tb))
            ha=sensor_height+(ray_height-sensor_height)*enter
            hb=sensor_height+(ray_height-sensor_height)*leave
            for c,t0,t1,lo,hi in zip(cells,enter,leave,np.minimum(ha,hb),np.maximum(ha,hb)):
                if t1<=t0 or (c==end and is_obstacle and within):continue
                lo=max(.12,float(lo));hi=min(self.height,float(hi))
                if lo>hi:continue
                stopped=False
                for zbin in range(int(lo/.1),int(hi/.1)+1):
                    voxel=(*c,zbin);free_voxels.add(voxel)
                    if self.obstacle_voxels.get(voxel,0.)>=.8:
                        stopped=True;break
                if stopped:break
                if lo<=.65 and self.ground.ready:
                    free.add(c)
                    if lo<.35:self.clearance[c[1],c[0]]|=1
                    if hi>=.35:self.clearance[c[1],c[0]]|=2
            rays+=1
        for voxel in free_voxels-hit_voxels:
            if voxel in self.obstacle_voxels:
                evidence=self.obstacle_voxels[voxel]-.4
                if evidence<=0:self.obstacle_voxels.pop(voxel)
                else:self.obstacle_voxels[voxel]=evidence
        for voxel in hit_voxels:self.obstacle_voxels[voxel]=min(3.,self.obstacle_voxels.get(voxel,0.)+1.)
        occupied_columns={v[:2] for v,e in self.obstacle_voxels.items() if e>=.8}
        for x,y in free-hit-occupied_columns:
            # A support return alone does not verify a whole collision column.
            if self.clearance[y,x]==3:self.log[y,x]=max(-3.,self.log[y,x]-.4)
        for x,y in hit:self.log[y,x]=min(3.,self.log[y,x]+1.)
        self.last_scan=stamp;self.frames+=1
        return {'rays':rays,'hits':len(hit),'ground_returns':int(ground.sum()),
                'uncertain_returns':int(uncertain.sum()),'bounded_map_m':self.size*self.res,
                'ground_reference':diagnostic,'obstacle_voxels':len(self.obstacle_voxels)}

    def safe(self, radius=.38):
        # Unknown counts as blocked, including at footprint edges and map border.
        blocked = (self.occupancy() != 0).astype(np.uint8)
        r = math.ceil(radius/self.res)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        return cv2.dilate(blocked, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1) == 0

    def visible(self, origin, rotation, K, width, height, max_range=7.):
        """Return safe lower-bound 2D visibility at three search-height samples.

        All heights must project into calibrated image bounds. Unknown and
        occupied columns occlude. No claim about full 3D human detectability.
        """
        occ = self.occupancy(); start = self.cell(origin)
        if not self.inside(start):
            return set()
        out = set(); r = math.ceil(max_range/self.res)
        for y in range(max(0,start[1]-r), min(self.size,start[1]+r+1), 2):
            for x in range(max(0,start[0]-r), min(self.size,start[0]+r+1), 2):
                if occ[y,x] != 0:
                    continue
                wx, wy = self.world((x,y)); distance = math.hypot(wx-origin[0],wy-origin[1])
                if not .5 < distance <= max_range:
                    continue
                samples = np.array([[wx,wy,self.ground.ground_z(wx,wy)+h] for h in (.4,.9,1.4)])
                optical = (samples-origin) @ rotation
                if np.any(optical[:,2] <= .1):
                    continue
                uv = optical @ K.T; uv = uv[:,:2]/uv[:,2,None]
                if not np.all((uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)):
                    continue
                if all(occ[cy,cx] == 0 for cx,cy in ray(start,(x,y))):
                    out.add((x,y))
        return out

    def observe(self, cells, camera, stamp, origin):
        new = 0
        for x,y in cells:
            if stamp <= self.last_seen[y,x] and self.camera_mask[y,x] & (1<<camera):
                continue
            wx,wy = self.world((x,y)); distance=math.hypot(wx-origin[0],wy-origin[1])
            new += not self.covered[y,x]
            self.covered[y,x] = True; self.camera_mask[y,x] |= 1<<camera
            self.last_seen[y,x] = max(stamp,self.last_seen[y,x])
            self.angle[y,x] = math.atan2(wy-origin[1],wx-origin[0])
            self.distance[y,x] = distance; self.quality[y,x] = max(self.quality[y,x],1-distance/8.)
        self.visual_samples += len(cells); self.visual_new += new
        return new*self.res**2


def line_safe(a,b,safe):
    cells=list(ray(a,b))
    def valid(c):
        x,y=c
        return 0<=x<safe.shape[1] and 0<=y<safe.shape[0] and safe[y,x]
    if not all(valid(c) for c in cells):return False
    # Supercover at diagonal steps: smoothing must not squeeze across corners.
    return all(a[0]==b[0] or a[1]==b[1] or (valid((a[0],b[1])) and valid((b[0],a[1]))) for a,b in zip(cells,cells[1:]))


def astar(start, goal, safe):
    if not all(0<=x<safe.shape[1] and 0<=y<safe.shape[0] and safe[y,x] for x,y in (start,goal)):
        return []
    queue=[(0.,start)]; costs={start:0.}; parents={}
    while queue:
        _, a=heapq.heappop(queue)
        if a==goal:
            path=[a]
            while a in parents:
                a=parents[a];path.append(a)
            path.reverse()
            # Greedy collision-aware smoothing. Recheck every output segment.
            smooth=[path[0]]; i=0
            while i<len(path)-1:
                j=len(path)-1
                while j>i+1 and not line_safe(path[i],path[j],safe): j-=1
                smooth.append(path[j]);i=j
            return smooth
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            b=(a[0]+dx,a[1]+dy)
            if not line_safe(a,b,safe): continue
            if dx and dy and (not safe[a[1],b[0]] or not safe[b[1],a[0]]): continue
            cost=costs[a]+math.hypot(dx,dy)
            if cost<costs.get(b,float('inf')):
                costs[b]=cost;parents[b]=a
                heapq.heappush(queue,(cost+math.dist(b,goal),b))
    return []


@dataclass
class Viewpoint:
    cell: tuple
    yaw: float
    cells: set
    path: list
    action: str
    geo: float=0.
    utility: float=0.


class Regions:
    """Incremental metric regions; IDs/history stable, no semantic room claim.

    Cells are assigned to persistent 4m bins. Local distance-to-obstacle and
    free directional branches provide provisional corridor/door/junction tags.
    This deliberately reports PARTIAL rather than claiming room completion.
    """
    def __init__(self):
        self.history={};self.current=None;self.switches=0

    def update(self, grid, position):
        occ=grid.occupancy();free=occ==0
        ids=np.indices(occ.shape)
        bins=np.floor((ids*grid.res+grid.origin+2)/4).astype(int)
        current=tuple(int(math.floor((v+2)/4)) for v in position[:2])
        changed=current!=self.current
        if self.current is not None and changed:self.switches+=1
        self.current=current
        for ry,rx in set(zip(bins[0][free].tolist(),bins[1][free].tolist())):
            key=(rx,ry);mask=free&(bins[0]==ry)&(bins[1]==rx)
            observed=int(np.count_nonzero(grid.covered&mask));n=int(mask.sum())
            record=self.history.setdefault(key,{'visits':0,'state':'UNSEEN','kind':'provisional_metric_region'})
            record.update(cells=n,coverage=observed/max(n,1))
            record['state']='OBSERVED' if record['coverage']>.8 else ('OBSERVING' if key==current else 'PARTIAL')
        if current in self.history:
            if changed:self.history[current]['visits']+=1
            for key,record in self.history.items():
                record['adjacent']=[list(other) for other in self.history if abs(key[0]-other[0])+abs(key[1]-other[1])==1]
            c=grid.cell(position);distance=cv2.distanceTransform(free.astype(np.uint8),cv2.DIST_L2,3)
            width=2*distance[c[1],c[0]]*grid.res if grid.inside(c) else 0
            branches=sum(line_safe(c,(c[0]+dx,c[1]+dy),free) for dx,dy in ((5,0),(-5,0),(0,5),(0,-5)))
            self.history[current]['kind']='junction' if branches>=3 else ('corridor_or_door' if width<2 else 'open')
        return current


class Planner:
    def __init__(self):
        self.attempts={};self.sequence=[];self.candidates=[];self.reason='waiting';self.regions=Regions();self.look_streak=0


