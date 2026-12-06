"""Canonical launcher contracts; isolated config and no ROS/Docker/provider calls."""
import json,os,shutil,subprocess,tempfile,unittest
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[3]
class TargetRegionLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='thermalnav launcher ');self.root=Path(self.tmp.name)
        (self.root/'scripts').mkdir()
        shutil.copyfile(ROOT/'scripts/start_common.sh',self.root/'scripts/start_common.sh')
        for entry in ('start_gazebo.sh','start_isaacsim.sh'):shutil.copyfile(ROOT/entry,self.root/entry)
        self.config=self.root/'ros2_pkgs/thermalnav_active/config/target_aware.yaml';self.config.parent.mkdir(parents=True)
        shutil.copyfile(ROOT/'ros2_pkgs/thermalnav_active/config/target_aware.yaml',self.config);self.before=self.config.read_bytes()
        self.output=self.root/'launch.json'
        (self.root/'scripts/launch_scout.sh').write_text('''#!/usr/bin/env bash
/usr/bin/python3 - "$@" <<'END'
import os,sys,json,yaml
from pathlib import Path
Path(os.environ['TEST_LAUNCH_OUTPUT']).write_text(json.dumps(dict(args=sys.argv[1:],simulator=os.environ.get('THERMALNAV_SIMULATOR'),headless=os.environ.get('HEADLESS'),rviz=os.environ.get('SCOUT_RVIZ'),config_path=os.environ['TARGET_CONFIG_FILE'],config=yaml.safe_load(Path(os.environ['TARGET_CONFIG_FILE']).read_text()))))
END
''')
        self.env={k:v for k,v in os.environ.items() if not k.startswith(('NBV_','VLM_','EVENT_','THERMALNAV_','SEARCH_','DETECTION_','MOCK_','REGION_','THERMAL_CENTRIC','STABLE_REGION','TARGET_CONFIG','EFFICIENCY_','FORWARD_NEAR','SMOOTH_NAVIGATION','ROBOT_TYPE','SIM_REAL_TIME_FACTOR'))}
        self.env['TEST_LAUNCH_OUTPUT']=str(self.output)
    def tearDown(self):
        self.assertEqual(self.config.read_bytes(),self.before);self.tmp.cleanup()
    def run_script(self,*args):return subprocess.run(['bash',str(self.root/'scripts/start_common.sh'),*args],env=self.env,text=True,capture_output=True,timeout=10)
    def resolved(self,*args):
        r=self.run_script(*args);self.assertEqual(r.returncode,0,r.stderr);return json.loads(self.output.read_text())
    def test_default_mainline_and_no_provider_configuration_access(self):
        (self.root/'config').mkdir();(self.root/'config/vlm_local.sh').write_text('exit 93\n')
        self.env.update(EVENT_VLM_ENABLED='true',EVENT_VLM_BACKEND='http')
        d=self.resolved('--headless');c=d['config']
        self.assertEqual((c['nbv_backend'],c['region_route_mode'],c['thermal_centric_mode']),('cpp','racer_route_v1','v1_b'))
        self.assertTrue(c['nbv_async']);self.assertTrue(c['smooth_navigation_enabled']);self.assertFalse(c['nbv_prefetch_enabled'])
        self.assertFalse(c['search_belief']['enabled']);self.assertFalse(c['detection_shadow']['enabled'])
        self.assertFalse(any(k.startswith(('event_','vlm_')) for k in c))
        self.assertIn(d['config_path'],self.run_script('--dry-run').stdout)
    def test_vlm_entry_points_are_rejected_and_no_vlm_compatibility_is_harmless(self):
        for flag in ('--with-vlm','--mock-vlm'):self.assertEqual(self.run_script(flag).returncode,2)
        self.resolved('--no-vlm','--headless')
    def test_prefetch_v2_off_and_existing_worker_requirements(self):
        self.env['NBV_PREFETCH_ENABLED']='true';self.assertTrue(self.resolved('--headless')['config']['nbv_prefetch_enabled'])
        self.env['NBV_PREFETCH_VARIANT']='v1';self.assertNotEqual(self.run_script('--dry-run').returncode,0)
        self.env['NBV_PREFETCH_VARIANT']='v2';self.env['NBV_ASYNC']='false';self.assertNotEqual(self.run_script('--dry-run').returncode,0)
    def test_research_flags_have_explicit_dependencies(self):
        self.env['SEARCH_BELIEF_ENABLED']='true';c=self.resolved()['config'];self.assertTrue(c['search_belief']['enabled']);self.assertFalse(c['detection_shadow']['enabled'])
        self.env['DETECTION_SHADOW_ENABLED']='true';c=self.resolved()['config'];self.assertTrue(c['search_belief']['execution_tracking']);self.assertTrue(c['detection_shadow']['shadow_mode'])
        self.env['MOCK_SEARCH_SENSOR_CONFIG']='/tmp/mock-config.yaml';c=self.resolved()['config'];self.assertTrue(c['search_belief']['mock_enabled'])
        for flag in ('SEARCH_BELIEF_ENABLED','DETECTION_SHADOW_ENABLED','NBV_PREFETCH_ENABLED'):
            self.env[flag]='invalid';self.assertNotEqual(self.run_script('--dry-run').returncode,0);self.env.pop(flag)
    def test_scene_arguments_and_reference_controls(self):
        d=self.resolved('--scene','teaching_building','--stage','sensors','--gui');self.assertEqual(d['args'],['--scene','teaching_building','--stage','sensors','--gui'])
        self.env.update(REGION_ROUTE_MODE='baseline',THERMAL_CENTRIC_MODE='baseline',STABLE_REGION_TRACKING='false')
        c=self.resolved()['config'];self.assertEqual(c['thermal_centric_mode'],'baseline');self.assertFalse(c['stable_region_tracking_enabled'])
    def test_backend_entries_override_inherited_and_conflicting_modes(self):
        for entry,mode,other in [('start_gazebo.sh','gazebo','external'),('start_isaacsim.sh','external','gazebo')]:
            self.env['THERMALNAV_SIMULATOR']=other
            run=subprocess.run(['bash',str(self.root/entry),'--headless','--simulator',other],env=self.env,text=True,capture_output=True,timeout=10)
            self.assertEqual(run.returncode,0,run.stderr);d=json.loads(self.output.read_text())
            self.assertEqual(d['simulator'],mode);self.assertEqual(d['args'][-2:],['--simulator',mode])
            self.output.unlink()
            run=subprocess.run(['bash',str(self.root/entry),'--dry-run'],env=self.env,text=True,capture_output=True,timeout=10)
            self.assertEqual(run.returncode,0,run.stderr);self.assertFalse(self.output.exists());self.assertIn('Simulator: '+mode,run.stdout)

    def test_isaac_interactive_defaults_enable_3d_heat_without_shadow_control(self):
        run=subprocess.run(['bash',str(self.root/'start_isaacsim.sh')],env=self.env,text=True,capture_output=True,timeout=10)
        self.assertEqual(run.returncode,0,run.stderr);d=json.loads(self.output.read_text());c=d['config']
        self.assertEqual(d['headless'],'false');self.assertEqual(d['rviz'],'true')
        self.assertTrue(c['hybrid_world']['enabled']);self.assertTrue(c['hybrid_world']['thermal'])
        self.assertFalse(c['hybrid_world']['shadow']);self.assertTrue(c['hybrid_world']['shadow_mode'])
        self.assertEqual(c['thermal_centric_mode'],'v1_b');self.assertFalse(c['nbv_prefetch_enabled'])
        self.env['HYBRID_WORLD_ENABLED']='false'
        run=subprocess.run(['bash',str(self.root/'start_isaacsim.sh'),'--headless'],env=self.env,text=True,capture_output=True,timeout=10)
        self.assertEqual(run.returncode,0,run.stderr);self.assertFalse(json.loads(self.output.read_text())['config']['hybrid_world']['enabled'])

    def test_isaac_entry_rejects_gt_mock_configuration(self):
        self.env['MOCK_SEARCH_SENSOR_CONFIG']='/not/read/mock.yaml'
        run=subprocess.run(['bash',str(self.root/'start_isaacsim.sh'),'--dry-run'],env=self.env,text=True,capture_output=True,timeout=10)
        self.assertNotEqual(run.returncode,0);self.assertFalse(self.output.exists())
        self.assertIn('external mode cannot use scene-ground-truth mock sensor',run.stderr)

    def test_both_entries_remove_startup_sweep_even_for_legacy_config_and_env(self):
        legacy=yaml.safe_load(self.before);legacy['initial_scan']={'enabled':True}
        path=self.root/'legacy.yaml';path.write_text(yaml.safe_dump(legacy))
        self.env.update(TARGET_CONFIG_FILE=str(path),INITIAL_SCAN='true')
        for entry in ('start_gazebo.sh','start_isaacsim.sh'):
            run=subprocess.run(['bash',str(self.root/entry),'--headless'],env=self.env,text=True,capture_output=True,timeout=10)
            self.assertEqual(run.returncode,0,run.stderr);c=json.loads(self.output.read_text())['config']
            self.assertNotIn('initial_scan',c);self.assertEqual(c['thermal_centric_mode'],'v1_b')
            self.assertTrue(c['nbv_async']);self.assertFalse(c['nbv_prefetch_enabled'])
        self.assertTrue(yaml.safe_load(path.read_text())['initial_scan']['enabled'])

    def test_preview_and_help_do_not_launch(self):
        for args in (('--help',),('--dry-run',)):
            self.assertEqual(self.run_script(*args).returncode,0);self.assertFalse(self.output.exists())
        self.assertEqual(self.run_script('--nbv-mode','geometry_only').returncode,2)
if __name__=='__main__':unittest.main()
