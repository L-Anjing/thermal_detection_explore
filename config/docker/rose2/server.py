#!/usr/bin/env python3
"""Bounded shared-file service around the unmodified upstream ROSE->ROSE2 CLI."""
import os,time,sys,json,subprocess,tempfile,hashlib
from pathlib import Path
import numpy as np
# Import the actual algorithm before advertising readiness, not just the file loop.
sys.path.insert(0,os.environ.get('ROSE2_SOURCE_ROOT','/opt/rose2/upstream')+'/src')
from rose_v1_repo.fft_structure_extraction import FFTStructureExtraction
from rose_v2_repo import minibatch,parameters
inputs=Path('/rose_inputs');results=Path('/rose_results');seen=None
ready=results/'service_ready.tmp.json'
ready.write_text(json.dumps(dict(token=os.environ.get('ROSE2_READY_TOKEN',''),pid=os.getpid())))
os.replace(ready,results/'service_ready.json')
print('ROSE2_READY: pinned upstream algorithms; shared raster input; no ROS1 navigation',flush=True)
while True:
 request=inputs/'request.npz'
 if not request.exists():time.sleep(.15);continue
 try:
  with np.load(request,allow_pickle=False) as a:
   session=str(a['session'].item());version=int(a['version']);token=(session,version)
   if token==seen:time.sleep(.15);continue
   occ=a['occ'].copy();res=float(a['resolution']);origin=a['origin'].tolist();frame=str(a['frame_id'].item());stamp=float(a['stamp']);map_version=int(a['map_version']) if 'map_version' in a else version;map_hash=str(a['map_hash'].item()) if 'map_hash' in a else hashlib.sha256(occ.tobytes()).hexdigest()
  seen=token;start=time.perf_counter()
  with tempfile.TemporaryDirectory(dir='/rose_work',prefix='request_') as temp:
   base=Path(temp);folder=base/'inputs/live';folder.mkdir(parents=True)
   np.savez_compressed(folder/'snapshot.npz',occ=occ)
   (folder/'metadata.json').write_text(json.dumps(dict(frame_id=frame,resolution=res,origin=origin,stamp=stamp)))
   run=subprocess.run([sys.executable,'/rose_tools/segment.py','--frame','live','--inputs',str(base/'inputs'),'--results',str(base/'results')],capture_output=True,text=True,timeout=20)
   info=base/'results/live/rose2.json';r=json.loads(info.read_text()) if info.exists() else dict(success=False,error='upstream subprocess failed')
   data=base/'results/live/rose2.npz';labels=np.load(data)['labels'] if data.exists() else np.zeros_like(occ,np.int32)
   assert labels.shape==occ.shape and not np.any(labels[occ!=0])
   tmp=results/'response.tmp.npz';np.savez_compressed(tmp,session=session,version=version,map_version=map_version,map_hash=map_hash,labels=labels,success=bool(r['success']),error=r.get('error',''),resolution=res,origin=origin,frame_id=frame,stamp=stamp,seconds=time.perf_counter()-start,raw_rooms=r.get('raw_rooms',0),nonfree_labels=int(np.count_nonzero(labels[occ!=0])))
   os.replace(tmp,results/'response.npz')
   print(json.dumps(dict(version=version,success=r['success'],regions=r.get('regions',0),error=r.get('error',''),seconds=time.perf_counter()-start)),flush=True)
 except Exception as e:
  if 'session' in locals() and seen==(session,version):
   tmp=results/'response.tmp.npz';np.savez_compressed(tmp,session=session,version=version,map_version=map_version,map_hash=map_hash,labels=np.zeros_like(occ,np.int32),success=False,error=type(e).__name__,resolution=res,origin=origin,frame_id=frame,stamp=stamp,seconds=time.perf_counter()-start,raw_rooms=0);os.replace(tmp,results/'response.npz')
  print('ROSE2 service error: '+type(e).__name__+': '+str(e),flush=True);time.sleep(.3)
