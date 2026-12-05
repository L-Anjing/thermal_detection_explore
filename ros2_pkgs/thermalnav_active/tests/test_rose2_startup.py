"""Service readiness blocks exploration until this run's algorithm has loaded."""
import importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch
import pytest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'ros2_pkgs/thermalnav_active/scripts'))
spec=importlib.util.spec_from_file_location('scout_runtime',ROOT/'scripts/scout_runtime.py')
runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)


def test_readiness_ignores_stale_marker_then_accepts_current_service(tmp_path):
 results=tmp_path/'results';results.mkdir();marker=results/'service_ready.json'
 marker.write_text(json.dumps(dict(token='old-run')));waits=[]
 def service_started(_):
  waits.append(True);marker.write_text(json.dumps(dict(token='this-run')))
 process=S(poll=lambda:None)
 with patch.object(runtime.time,'sleep',side_effect=service_started):
  assert runtime.wait_rose2_ready(process,tmp_path,'this-run',10,lambda:False,lambda:None)
 assert len(waits)==1


def test_failed_service_and_readiness_timeout_do_not_start_exploration(tmp_path):
 process=S(poll=lambda:124,returncode=124)
 with pytest.raises(RuntimeError,match='exit 124'):
  runtime.wait_rose2_ready(process,tmp_path,'run',10,lambda:False,lambda:None)
 process=S(poll=lambda:None)
 with patch.object(runtime.time,'monotonic',side_effect=[0.,2.]):
  with pytest.raises(RuntimeError,match='exploration was not started'):
   runtime.wait_rose2_ready(process,tmp_path,'run',1,lambda:False,lambda:None)
 assert not runtime.wait_rose2_ready(process,tmp_path,'run',1,lambda:True,lambda:None)
