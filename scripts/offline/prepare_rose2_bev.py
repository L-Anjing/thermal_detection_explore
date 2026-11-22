#!/usr/bin/env python3
"""Export measured frozen BEVs directly; no dependency on the removed IPA branch."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'log/scout_900');p.add_argument('--output',type=Path,default=ROOT/'log/rose2_offline');p.add_argument('--frames',nargs='+',default=['frame_000','frame_001','frame_002']);a=p.parse_args()
for frame in a.frames:
 source=a.source/(frame+'.npz');data=np.load(source);occ=data['occ'];labels=data['labels'] if 'labels' in data else np.zeros_like(occ,np.int32);folder=a.output/'inputs'/frame;folder.mkdir(parents=True,exist_ok=True)
 available='covered' in data;covered=data['covered'].astype(bool) if available else np.zeros_like(occ,bool)
 meta=dict(source=str(source),resolution=float(data['resolution']),origin=np.asarray(data['origin']).tolist(),frame_id=str(data['frame_id'].item()),occupancy_sha256=hashlib.sha256(occ.tobytes()).hexdigest(),thermal_coverage_available=available,current_portals=[])
 np.savez_compressed(folder/'snapshot.npz',occ=occ,current_labels=labels,covered=covered);(folder/'metadata.json').write_text(json.dumps(meta,indent=2))
print('Measured LiDAR BEVs exported:',', '.join(a.frames))
