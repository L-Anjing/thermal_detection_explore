#!/usr/bin/env python3
"""Identical-frame comparison; no inferred region may overwrite input occupancy."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
from bev_debug import geometry_debug,crop_known
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'log/rose2_offline');a=p.parse_args();root=a.data
rows=[];summary=[]
for folder in sorted((root/'inputs').iterdir()):
    if not (folder/'snapshot.npz').exists():continue
    meta=json.loads((folder/'metadata.json').read_text());data=np.load(folder/'snapshot.npz');occ=data['occ'];current=data['current_labels'];rose=np.load(root/'results'/folder.name/'rose2.npz');stats=json.loads((root/'results'/folder.name/'rose2.json').read_text())
    if hashlib.sha256(occ.tobytes()).hexdigest()!=meta['occupancy_sha256']:raise AssertionError('Frozen input changed')
    for key in ('resolution','origin','frame_id'):
        if stats[key]!=meta[key]:raise AssertionError('Coordinate metadata changed: '+key)
    if not np.array_equal(rose['occ'],occ):raise AssertionError('ROSE input raster differs')
    labels=rose['labels'];free=occ==0
    components,_,sizes,_=cv2.connectedComponentsWithStats((labels>0).astype(np.uint8),8)
    large_components=int(np.count_nonzero(sizes[1:,cv2.CC_STAT_AREA]*meta['resolution']**2>=.8))
    if np.any(labels[~free]):raise AssertionError('Region enters Occupied/Unknown')
    panels=[geometry_debug(occ),geometry_debug(occ,current,meta.get('current_portals',[])),geometry_debug(occ,labels)]
    panels=crop_known(occ,*panels);tiles=[]
    titles=['LiDAR geometry',f'Current ({len(np.unique(current[current>0]))} regions)',f'ROSE2 ({stats["regions"]} region)']
    for panel,title in zip(panels,titles):
        factor=min(4.,380/max(panel.shape[:2]));image=cv2.resize(panel,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST);tile=np.full((440,410,3),245,np.uint8)
        hh,ww=image.shape[:2];tile[50:50+hh,(410-ww)//2:(410-ww)//2+ww]=image
        cv2.putText(tile,title,(12,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA);cv2.putText(tile,folder.name,(12,42),cv2.FONT_HERSHEY_SIMPLEX,.44,(50,50,50),1,cv2.LINE_AA);tiles.append(tile)
    rows.append(np.hstack(tiles));summary.append(dict(frame=folder.name,current_regions=len(np.unique(current[current>0])),rose2_regions=stats['regions'],clipped_components=components-1,large_clipped_components=large_components,rose2_seconds=stats['seconds'],raw_unknown_intrusion=stats['raw_unknown_intrusion'],raw_occupied_intrusion=stats['raw_occupied_intrusion'],clipped_nonfree_cells=int(np.count_nonzero(labels[~free])),rose2_known_free_coverage=float(np.count_nonzero(labels)/max(1,free.sum())),current_portal_kinds={k:sum(p.get('kind')==k for p in meta.get('current_portals',[])) for k in sorted({p.get('kind') for p in meta.get('current_portals',[])})}))
output=np.vstack(rows);cv2.imwrite(str(root/'comparison.png'),cv2.cvtColor(output,cv2.COLOR_RGB2BGR))
(root/'comparison.json').write_text(json.dumps(dict(frames=summary,conclusion=f'Tested {len(summary)} frozen LiDAR map(s); per-frame region counts and clipping metrics are listed above. Offline results do not establish room correctness or justify automatic online replacement.',limitations=[f'{len(summary)} partially observed map(s), no semantic room ground truth','No resolution-specific parameter calibration','Clipped Region ID Map excludes raw inferred Unknown/Occupied; not persistent online IDs']),indent=2))
print(json.dumps(summary,indent=2))
