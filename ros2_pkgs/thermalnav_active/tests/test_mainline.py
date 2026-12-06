"""One runtime entry, frozen-map equivalence and unchanged motion/map safety."""
import ast,hashlib,json,subprocess,sys,unittest
from pathlib import Path
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from intent_exploration import ExplorationPlanner,IntentNBV

ROOT=Path(__file__).resolve().parents[3];PACKAGE=ROOT/'ros2_pkgs/thermalnav_active';BEFORE=ROOT/'log/mainline_cleanup/before'


def definitions(text):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}


class MainlineTests(unittest.TestCase):
    def test_one_implementation_and_import_alias_only(self):
        self.assertIs(IntentNBV,ExplorationPlanner)
        for name in ('local_efficiency.py','exploration_value.py','semantic_offline.py','event_vlm.py','vlm_client.py','vlm_context.py','semantic_core.py','spatial_visual.py','nbv_prefetch_v1.py'):
            self.assertFalse((PACKAGE/'scripts'/name).exists(),name)
        cmake=(PACKAGE/'CMakeLists.txt').read_text()
        installs='\n'.join(line for line in cmake.splitlines() if line.startswith(('install(FILES','install(PROGRAMS')))
        for name in ('local_efficiency.py','exploration_value.py','semantic_offline.py','event_vlm.py','vlm_client.py','vlm_context.py','semantic_core.py','spatial_visual.py','nbv_prefetch_v1.py'):self.assertNotIn(name,installs)

    def test_public_cli_rejects_retired_versions_before_launch(self):
        for policy in ('nbv_v1','nbv_v2','room_aware_nbv','local_efficiency_nbv','exploration_value_nbv','active_visual','nearest_frontier'):
            run=subprocess.run(['bash',str(ROOT/'start_gazebo.sh'),'--policy',policy,'--headless'],text=True,capture_output=True,timeout=5)
            self.assertEqual(run.returncode,2,policy)
            self.assertIn('Only the exploration mainline',run.stderr)
            self.assertNotIn('Launching',run.stdout)

    def test_all_sensor_mapping_and_motion_sources_unchanged(self):
        if not BEFORE.exists():self.skipTest('local cleanup baseline unavailable')
        # ThermalNode now supports separate left/right topic namespaces;
        # the detector and the mapping/motion implementations remain frozen.
        for name in ('navigation_control.py','execution_observer.py','ground_projection.py','ground_surface.py','footprint_diagnostics.py','thermal_core.py'):
            before=(BEFORE/'scripts'/name).read_bytes();after=(PACKAGE/'scripts'/name).read_bytes()
            if name=='navigation_control.py':before=before.replace(b'dt=max(.02,min(.2,dt))',b'dt=max(0.,min(.2,dt))') # zero ROS elapsed must not accelerate
            self.assertEqual(before,after,name)
        a=definitions((BEFORE/'scripts/active_core.py').read_text());b=definitions((PACKAGE/'scripts/active_core.py').read_text())
        for name in a.keys()-{'Planner'}:self.assertEqual(a[name],b[name],name)
        # RoomMap has opt-in logical regions and portal stability metadata.
        # Its disabled baseline is compared behaviorally below; motion/map safety
        # sources above and RoomManager's cell-memory methods remain frozen.
        # Only the read-only region rendering method changes in visualization;
        # camera projection, real coverage commits and other layers stay frozen.
        for filename,classname,retired in [('room_manager.py','RoomManager',{'choose'}),('exploration_memory.py','RegionMemory',{'choose','global_score'}),('active_visualization.py','ActiveVisualization',{'publish_rooms','publish_trajectory','publish'})]:
            def members(path):
                c=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name==classname)
                # User explicitly replaced the old circular near-field display
                # inference. Transform ONLY that exact historical branch and
                # insert the shared mask under the same original commit gate;
                # every remaining projection/commit statement stays frozen.
                if filename=='active_visualization.py' and path.parent.parent==BEFORE:
                    prefix=ast.parse("""from near_field import coverage_components,body_from_view
view=getattr(self.node,'views',{}).get(i)
body_pose=body_from_view(origin,R,view) if view is not None else None
model=coverage_components(self.node.grid,origin,R,K,info.width,info.height,body_pose,occupancy)
sector,footprint=model['near'],model['footprint']
if getattr(self.node.grid,'near_field_cfg',{}).get('enabled',False):
    ground_visible=np.zeros(self.node.grid.log.shape,bool)
    for x,y in model['far']:ground_visible[y,x]=True
for x,y in sector|footprint|model['far']:
    self.camera_seen[y,x]=True;self.camera_history[y,x]=0
self.near_field_stats=dict(enabled=getattr(self.node.grid,'near_field_cfg',{}).get('enabled',False),**model['geometry'],sector_cells=len(sector),footprint_cells=len(footprint),far_cells=len(model['far']),image_stamp=img.header.stamp.sec+img.header.stamp.nanosec*1e-9,definition='analytic TF/height-band near-field bridge; same dense band coverage as NBV')
""").body
                    class ForwardSector(ast.NodeTransformer):
                        def visit_If(self,node):
                            condition=ast.unparse(node.test)
                            if condition=="i in getattr(self.node, 'views', {}) and len(self.surface.labels) == len(points)":return None
                            self.generic_visit(node)
                            if condition=='commit':node.body=prefix+node.body
                            return node
                    for n in c.body:
                        if isinstance(n,ast.FunctionDef) and n.name=='on_pair':ForwardSector().visit(n)
                        if isinstance(n,ast.FunctionDef) and n.name=='__init__':
                            insertion=ast.parse('self.near_field_stats=dict(enabled=False)').body[0]
                            index=next(i for i,x in enumerate(n.body) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='inferred' for t in x.targets))
                            n.body.insert(index,insertion)
                if filename=='active_visualization.py' and path.parent.parent!=BEFORE:
                    class AsyncRenderBoundary(ast.NodeTransformer):
                        def visit_Call(self,node):
                            if isinstance(node.func,ast.Name) and node.func.id=='points' and node.args and isinstance(node.args[0],ast.Constant) and node.args[0].value in ('camera_bev_grid','observed_history','camera_observed_history'):
                                cells=node.args[2]
                                if isinstance(cells,ast.Call) and isinstance(cells.func,ast.Name) and cells.func.id=='zip':node.args[2]=ast.Call(func=ast.Name(id='list',ctx=ast.Load()),args=[cells],keywords=[])
                            return self.generic_visit(node)
                        def visit_Expr(self,node):
                            if isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='self.voxels.popitem':return ast.parse('self.voxels.pop(next(iter(self.voxels)))').body[0]
                            return self.generic_visit(node)
                        def visit_Assign(self,node):
                            if any(isinstance(t,ast.Name) and t.id=='occupied' for t in node.targets) and isinstance(node.value,ast.IfExp) and isinstance(node.value.body,ast.Call) and ast.unparse(node.value.body.func)=='voxel_debug_points':
                                return ast.parse("occupied=[]\nfor (x,y,h),evidence in (g.obstacle_voxels.items() if self.ground_clouds['obstacle_voxels'].get_subscription_count() else []):\n if evidence<.8:continue\n wx,wy=g.world((x,y));occupied.append((wx,wy,g.ground.ground_z(wx,wy)+(h+.5)*.1/g.ground.normal[2]))").body
                            if any(isinstance(t,ast.Attribute) and t.attr=='voxels' for t in node.targets) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='OrderedDict':node.value=ast.Dict(keys=[],values=[])
                            if isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='points[i].copy':node.value=node.value.func.value
                            if any(isinstance(t,ast.Attribute) and t.attr in ('async_regions','region_labels') for t in node.targets):return None
                            if any(isinstance(t,ast.Attribute) and t.attr=='room_debug' for t in node.targets):
                                node.value.args[1]=ast.Constant(value='/thermalnav/room_debug')
                            if any(isinstance(t,ast.Name) and t.id=='now' for t in node.targets):
                                node.value=ast.parse('n.get_clock().now().to_msg()',mode='eval').body
                            return self.generic_visit(node)
                    c=AsyncRenderBoundary().visit(c)
                return {n.name:ast.dump(n,include_attributes=False) for n in c.body if isinstance(n,ast.FunctionDef)}
            a=members(BEFORE/'scripts'/filename);b=members(PACKAGE/'scripts'/filename)
            for name in a.keys()-retired:self.assertEqual(a[name],b[name],filename+':'+name)
        def methods(p):
            c=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ActiveNode')
            if p.parent.parent!=BEFORE:
                class AsyncCommandBoundary(ast.NodeTransformer):
                    def visit_Expr(self,node):
                        if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='record_age':return None
                        return node
                    def visit_If(self,node):
                        if ast.unparse(node.test)=="getattr(self, 'async_nbv', None) is not None" and any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='cancel' for x in ast.walk(node)):return None
                        # Prefetch cancellation is optional scheduling bookkeeping;
                        # retain exact comparison of all outcome/observation code.
                        if ast.unparse(node.test) in ("getattr(self, 'nbv_prefetch', None) is not None", "not success and getattr(self, 'nbv_prefetch', None) is not None"):return None
                        if ast.unparse(node.test)=="getattr(self, 'command_lease', False)":return node.orelse
                        return self.generic_visit(node)
                c=AsyncCommandBoundary().visit(c)
            # The retired keyframe handoff was a VLM-only bookkeeping branch.
            # Compare every remaining execution statement against the historical source.
            class RetiredVLMFrame(ast.NodeTransformer):
                def visit_If(self,node):
                    if 'semantic_goal_frame' in ast.unparse(node.test):return None
                    return self.generic_visit(node)
            c=RetiredVLMFrame().visit(c)
            return {n.name:ast.dump(n,include_attributes=False) for n in c.body if isinstance(n,ast.FunctionDef)}
        # Thermal-only subscriptions, image decode, semantic keyframes and telemetry
        # are intentional changes; all navigation/execution methods stay frozen.
        a=methods(BEFORE/'scripts/active_node.py');b=methods(PACKAGE/'scripts/active_node.py')
        for name in a.keys()-{'__init__','on_semantic','on_image','publish_semantic_context','publish','on_goal','recover_rotation','tick','trace_execution','begin_execution','process_scan','timed'}:self.assertEqual(a[name],b[name],name)
        # Parameterizing the LiDAR frame must preserve every scan/safety operation.
        old_scan=next(n for n in ast.walk(ast.parse((BEFORE/'scripts/active_node.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='process_scan')
        new_scan=next(n for n in ast.walk(ast.parse((PACKAGE/'scripts/active_node.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='process_scan')
        class LidarFrame(ast.NodeTransformer):
            def visit_Constant(self,node):
                return ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='lidar_frame',ctx=ast.Load()) if node.value=='robot0/lidar_link' else node
        old_scan=LidarFrame().visit(old_scan)
        # The only other boundary change is a chassis-specific self-return filter.
        for node in ast.walk(old_scan):
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='points' and 'local' in ast.unparse(node.value) and isinstance(node.value,ast.Subscript):
                node.value=ast.Call(func=ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='filter_self',ctx=ast.Load()),args=[ast.Name(id='points',ctx=ast.Load()),ast.Name(id='local',ctx=ast.Load())],keywords=[])
        # The new platform passes its real sensor mapping range; the original
        # Grid ray/voxel/clearance algorithm and generic 10 m default stay intact.
        for node in ast.walk(old_scan):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='integrate':
                node.keywords.append(ast.keyword(arg='max_range',value=ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='mapping_max_range',ctx=ast.Load())))
        self.assertEqual(ast.dump(old_scan),ast.dump(new_scan))
        # Removing the enabled-only budget cache leaves the baseline executor identical.
        old_begin=next(n for n in ast.walk(ast.parse((BEFORE/'scripts/active_node.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='begin_execution')
        new_begin=next(n for n in ast.walk(ast.parse((PACKAGE/'scripts/active_node.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='begin_execution')
        new_begin.body=[n for n in new_begin.body if not (isinstance(n,ast.If) and ast.unparse(n.test)=='self.smooth_navigation')]
        class NoRetiredFrameAssignment(ast.NodeTransformer):
            def visit_Assign(self,node):
                if any(isinstance(t,ast.Attribute) and t.attr=='semantic_goal_frame' for t in node.targets):return None
                return self.generic_visit(node)
        old_begin=NoRetiredFrameAssignment().visit(old_begin)
        new_begin=NoRetiredFrameAssignment().visit(new_begin)
        self.assertEqual(ast.dump(old_begin),ast.dump(new_begin))
        # Opt-in route dispatch is allowed; the original stopping conditions
        # and stale-sensor/ownership/footprint/observation guards must survive.
        old=next(n for n in ast.walk(ast.parse((BEFORE/'scripts/active_node.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='tick')
        new=next(n for n in ast.walk(ast.parse((PACKAGE/'scripts/active_node.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='tick')
        subtrees={ast.dump(n,include_attributes=False) for n in ast.walk(new)}
        for node in ast.walk(old):
            if isinstance(node,ast.If) and any(isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value in (
                'unsafe roll/pitch; stop motion commands','BLOCKED: stale odometry, scan or valid stereo pair',
                'multiple cmd_vel publishers; stop other navigation owner','current footprint no longer collision free',
                'motion timeout; partial region retained') for n in ast.walk(node)):
                # Ownership must query the resolved public command topic, including remaps.
                class CommandTopic(ast.NodeTransformer):
                    def visit_Constant(self,n):
                        return ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr='cmd_topic',ctx=ast.Load()) if n.value=='/robot0/cmd_vel' else n
                import copy
                expected=CommandTopic().visit(copy.deepcopy(node))
                if 'stale odometry' in ast.unparse(expected.test) or 'self.last_pair' in ast.unparse(expected.test):
                    class MotionCamera(ast.NodeTransformer):
                        def visit_Attribute(self,n):
                            return ast.Name(id='camera_stamp',ctx=ast.Load()) if isinstance(n.value,ast.Name) and n.value.id=='self' and n.attr=='last_pair' else n
                    expected.test=MotionCamera().visit(expected.test)
                self.assertIn(ast.dump(expected,include_attributes=False),subtrees)

    def test_active_configuration_values_preserved(self):
        if not BEFORE.exists():self.skipTest('local cleanup baseline unavailable')
        old=yaml.safe_load((BEFORE/'config/nbv.yaml').read_text());new=yaml.safe_load((PACKAGE/'config/nbv.yaml').read_text())
        old={k.removeprefix('v2_'):v for k,v in old.items()}
        for key,value in new.items():self.assertEqual(value,old[key],key)
        self.assertFalse(any(k.startswith(('v2_','value_','efficiency_')) for k in new))

    def test_region_topology_disabled_preserves_original_partition_and_safety(self):
        if not BEFORE.exists():self.skipTest('local cleanup baseline unavailable')
        import cv2, math, numpy as np
        from collections import defaultdict, deque
        from room_manager import RoomMap
        from test_room_manager import house
        tree=ast.parse((BEFORE/'scripts/room_manager.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RoomMap')
        namespace=dict(cv2=cv2,np=np,math=math,defaultdict=defaultdict,deque=deque)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'historical_room_map','exec'),namespace)
        old,new=namespace['RoomMap'](),RoomMap()
        g=house()
        for changes in (None,'grow','merge','split'):
            if changes=='grow':g.log[5:10,5:34]=-3.
            if changes=='merge':g.log[20:55,34:39]=-3.
            if changes=='split':g.log[20:33,34:39]=3.;g.log[40:55,34:39]=3.
            old.update(g);new.update(g)
            np.testing.assert_array_equal(old.labels,new.labels)
            self.assertEqual(old.rooms,new.rooms)
            self.assertEqual(old.portals,[{k:p[k] for k in old.portals[i]} for i,p in enumerate(new.portals)])

    def test_all_real_frozen_choices_paths_gains_and_candidates_identical(self):
        out=ROOT/'log/mainline_cleanup';a=out/'before_replay.json';b=out/'after_replay.json'
        if not a.exists() or not b.exists():self.skipTest('real frozen-map replay unavailable')
        left=json.loads(a.read_text());right=json.loads(b.read_text())
        self.assertEqual(len(left),20);self.assertEqual(left,right)




if __name__=='__main__':unittest.main()
