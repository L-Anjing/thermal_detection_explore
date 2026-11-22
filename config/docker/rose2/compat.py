#!/usr/bin/env python3
"""API/import compatibility only; preserve the fixed upstream algorithm and parameters."""
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
f=a.root/'src/util/layout.py';s=f.read_text();old='DBSCAN(eps, min_samples, metric="precomputed")';new='DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed")'
if old in s:
    if s.count(old)!=1:raise RuntimeError('Unexpected DBSCAN call count')
    f.write_text(s.replace(old,new))
elif new not in s:raise RuntimeError('Upstream DBSCAN source differs from pinned commit')
f=a.root/'src/rose_v2_repo/minibatch.py';s=f.read_text()
if '\nimport util.voronoi as vr\n' in s:
    s=s.replace('\nimport util.voronoi as vr\n','\n')
    needle='        start_time_main = time.time()'
    if s.count(needle)!=1:raise RuntimeError('Unexpected ROSE2 entry point')
    s=s.replace(needle,'        if rooms_voronoi:\n            import util.voronoi as vr\n'+needle);f.write_text(s)
print('Applied: DBSCAN keyword arguments; lazy unused Voronoi import. Algorithm parameters unchanged.')
