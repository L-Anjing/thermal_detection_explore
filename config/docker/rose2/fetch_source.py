#!/usr/bin/env python3
"""Fetch the exact upstream commit without carrying Git/build dependencies."""
import io,tarfile,time,urllib.request,sys
from pathlib import Path,PurePosixPath
commit='3a010b9e6bb2477de3b5b46208ebfccd71dfafbf';destination=Path(sys.argv[1]);destination.mkdir(parents=True,exist_ok=True)
for attempt in range(3):
 try:
  with urllib.request.urlopen('https://codeload.github.com/aislabunimi/ROSE2/tar.gz/'+commit,timeout=45) as response:raw=response.read(80*1024*1024+1)
  if len(raw)>80*1024*1024:raise ValueError('upstream archive too large')
  with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
   for member in archive.getmembers():
    parts=PurePosixPath(member.name).parts[1:]
    if not parts:continue
    if '..' in parts or member.issym() or member.islnk() or not (member.isfile() or member.isdir()):raise ValueError('unsupported archive entry')
    member.name=str(PurePosixPath(*parts));archive.extract(member,str(destination))
  break
 except Exception:
  if attempt==2:raise
  time.sleep(1)
print('ROSE2 pinned source ready: '+commit,flush=True)
