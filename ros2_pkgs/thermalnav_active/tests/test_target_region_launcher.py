"""Exercise the real wrapper with an isolated start.sh; never launch a robot."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import yaml

ROOT = Path(__file__).resolve().parents[3]


class TargetRegionLauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='target launcher ')
        self.root = Path(self.directory.name)
        self.script = self.root/'start_target_region_vlm.sh'
        shutil.copyfile(ROOT/'start_target_region_vlm.sh', self.script)
        self.config = self.root/'ros2_pkgs/thermalnav_active/config/target_aware.yaml'
        self.config.parent.mkdir(parents=True)
        shutil.copyfile(ROOT/'ros2_pkgs/thermalnav_active/config/target_aware.yaml', self.config)
        self.before = self.config.read_bytes()
        self.output = self.root/'launch.json'
        (self.root/'start.sh').write_text('''#!/usr/bin/env bash
/usr/bin/python3 - "$@" <<'PY'
import json,os,sys,hashlib
from pathlib import Path
import yaml
Path(os.environ['TEST_LAUNCH_OUTPUT']).write_text(json.dumps(dict(
    args=sys.argv[1:],mode=os.environ['NBV_MODE'],semantic=os.environ['SEMANTIC_MODE'],
    key_present=bool(os.getenv('DASHSCOPE_API_KEY')),key_digest=hashlib.sha256(os.getenv('DASHSCOPE_API_KEY','').encode()).hexdigest(),idle=os.environ['THERMALNAV_IDLE_SECONDS'],
    scene=os.environ['THERMALNAV_SCENE'],robot=os.environ['ROBOT_TYPE'],sim_rate=os.environ['SIM_REAL_TIME_FACTOR'],model=os.getenv('VLM_MODEL'),
    config=yaml.safe_load(Path(os.environ['TARGET_CONFIG_FILE']).read_text()))))
PY
''')
        self.env = {k:v for k,v in os.environ.items() if k not in ('DASHSCOPE_API_KEY','TARGET_CONFIG_FILE','EVENT_VLM_BACKEND','THERMALNAV_IDLE_SECONDS','SMOOTH_NAVIGATION','THERMALNAV_SCENE','ROBOT_TYPE','SIM_REAL_TIME_FACTOR','REGION_SEGMENTATION_BACKEND','VLM_MAX_REQUESTS','ROSE2_DATA','VLM_MODEL','VLM_BASE_URL','VLM_API_STYLE')}
        self.env['TEST_LAUNCH_OUTPUT'] = str(self.output)
        for key in ('STABLE_REGION_TRACKING','VLM_MULTIMODAL','VLM_REGION_SHADOW_MODE'):self.env.pop(key,None)

    def tearDown(self):
        self.assertEqual(self.config.read_bytes(), self.before)
        self.directory.cleanup()

    def run_script(self, *args):
        return subprocess.run(['bash', str(self.script), *args], env=self.env, text=True, capture_output=True, timeout=10)

    def test_real_launch_requires_environment_key_before_starting(self):
        result=self.run_script('--headless')
        self.assertEqual(result.returncode,2);self.assertIn('DASHSCOPE_API_KEY',result.stderr)
        self.assertFalse(self.output.exists());self.assertFalse((self.root/'.runtime').exists())

    def test_real_launch_enables_all_layers_forwards_arguments_and_never_saves_key(self):
        key='test-only-key-$() with spaces'
        self.env.update(DASHSCOPE_API_KEY=key,NBV_MODE='geometry_only')
        result=self.run_script('--scene','teaching_building','--headless','--console','verbose')
        self.assertEqual(result.returncode,0,result.stderr)
        actual=json.loads(self.output.read_text());cfg=actual['config']
        self.assertEqual(actual['args'],['--scene','teaching_building','--headless','--console','verbose'])
        self.assertEqual(actual['mode'],'target_aware');self.assertEqual(actual['semantic'],'geometry_only')
        self.assertTrue(actual['key_present']);self.assertEqual(actual['idle'],'0')
        self.assertTrue(cfg['region_by_region_enabled']);self.assertTrue(cfg['event_vlm_enabled'])
        self.assertEqual(cfg['event_vlm_backend'],'http');self.assertEqual(cfg['inspection_weight'],2.5)
        self.assertTrue(cfg['smooth_navigation_enabled'])
        self.assertEqual(cfg['region_segmentation_backend'],'rose2');self.assertEqual(cfg['max_requests_per_run'],-1)
        self.assertEqual(actual['scene'],'teaching_building');self.assertEqual(actual['robot'],'scout_mini');self.assertEqual(actual['sim_rate'],'0.6')
        self.assertNotIn(key,result.stdout+result.stderr)
        configs=list((self.root/'.runtime').glob('*.yaml'));self.assertEqual(len(configs),1)
        self.assertNotIn(key,configs[0].read_text())
        self.assertEqual(self.run_script('--headless').returncode,0)
        self.assertEqual(len(list((self.root/'.runtime').glob('*.yaml'))),1)

    def test_local_key_loads_automatically_and_environment_takes_priority(self):
        import hashlib,shlex
        local_key='local-test-key-$() with spaces'
        path=self.root/'config/vlm_local.sh';path.parent.mkdir()
        path.write_text('if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then\nexport DASHSCOPE_API_KEY='+shlex.quote(local_key)+'\nfi\n')
        result=self.run_script('--headless');self.assertEqual(result.returncode,0,result.stderr)
        actual=json.loads(self.output.read_text())
        self.assertEqual(actual['key_digest'],hashlib.sha256(local_key.encode()).hexdigest())
        self.assertNotIn(local_key,result.stdout+result.stderr)
        self.env['DASHSCOPE_API_KEY']='environment-test-key'
        result=self.run_script('--headless');self.assertEqual(result.returncode,0,result.stderr)
        actual=json.loads(self.output.read_text())
        self.assertEqual(actual['key_digest'],hashlib.sha256(b'environment-test-key').hexdigest())
        for config in (self.root/'.runtime').glob('*.yaml'):
            self.assertNotIn(local_key,config.read_text());self.assertNotIn('environment-test-key',config.read_text())

    def test_mock_needs_no_key_and_preserves_explicit_idle_preference(self):
        self.env['THERMALNAV_IDLE_SECONDS']='20'
        result=self.run_script('--mock-vlm','--headless')
        self.assertEqual(result.returncode,0,result.stderr)
        actual=json.loads(self.output.read_text())
        self.assertEqual(actual['config']['event_vlm_backend'],'mock')
        self.assertEqual(actual['idle'],'20');self.assertFalse(actual['key_present'])

    def test_original_navigation_can_be_selected_without_changing_region_events(self):
        for enabled in (False,True):
            self.env['SMOOTH_NAVIGATION']=str(enabled).lower()
            result=self.run_script('--mock-vlm')
            self.assertEqual(result.returncode,0,result.stderr)
            cfg=json.loads(self.output.read_text())['config']
            self.assertEqual(cfg['smooth_navigation_enabled'],enabled);self.assertTrue(cfg['region_by_region_enabled'])
            self.assertTrue(cfg['event_vlm_enabled'])

    def test_upgrade_defaults_and_independent_rollbacks(self):
        result=self.run_script('--mock-vlm');self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(self.output.read_text())['scene'],'small_house')
        result=self.run_script('--mock-vlm','--scene','teaching_building')
        self.assertEqual(result.returncode,0,result.stderr)
        actual=json.loads(self.output.read_text());self.assertEqual(actual['scene'],'teaching_building')
        self.assertIn('scene=teaching_building',result.stdout)
        keys={'STABLE_REGION_TRACKING':'stable_region_tracking_enabled','VLM_MULTIMODAL':'vlm_multimodal_enabled','VLM_REGION_SHADOW_MODE':'vlm_region_shadow_mode'}
        self.assertTrue(all(actual['config'][key] for key in keys.values()))
        for variable,key in keys.items():
            self.env[variable]='false';result=self.run_script('--mock-vlm');self.assertEqual(result.returncode,0,result.stderr)
            self.assertFalse(json.loads(self.output.read_text())['config'][key]);self.env.pop(variable)

    def test_preview_and_help_never_start_runtime(self):
        for args in (('--help',),('--dry-run',)):
            result=self.run_script(*args);self.assertEqual(result.returncode,0,result.stderr)
            self.assertFalse(self.output.exists())

    def test_conflicting_mode_and_invalid_backend_are_rejected(self):
        self.assertEqual(self.run_script('--nbv-mode','geometry_only').returncode,2)
        self.env['EVENT_VLM_BACKEND']='invalid'
        self.assertEqual(self.run_script('--dry-run').returncode,2)
        self.assertFalse(self.output.exists())


if __name__=='__main__':unittest.main()
