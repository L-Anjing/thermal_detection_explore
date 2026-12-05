"""A-F controlled topology tests using the production scheduler and A* paths.

These are measured-grid fixtures, never evidence of a Gazebo door crossing.
"""
import copy
from types import SimpleNamespace as S
import numpy as np
from test_room_manager import fork
from target_aware import TargetAwareNBV
from coverage_route import CoverageRoute, physical


def setup(local=1):
    g,m=fork();m.cfg.update(region_route_mode='racer_route_v1',thermal_centric_mode='v1_b')
    m.physical_region=local
    m.coverage_route=CoverageRoute(m.cfg,m.clock)
    p=TargetAwareNBV(m.cfg);p.room_manager=m
    cell=m.groups[local][0].cell
    p.room_manager.grid=g;m.coverage_route.bind(p,g,(*g.world(cell),0.,.2))
    for views in m.groups.values():
        for v in views:v.path=p.plan_path(g,cell,v.cell,g.safe(p.rotation_radius))
    candidates=[v for k,vs in m.groups.items() for v in vs if k in (1,2,3)]
    for v in candidates:
        v._visibility=({v.cell},set());v.components.update(time_seconds=15.,important_task=False)
    return g,m,p,candidates


def test_a_local_branch_survives_even_large_global_score_and_necessary_return():
    g,m,p,vs=setup(2);vs[0].utility=10.;vs[1].utility=.1
    assert m.choose(vs) is vs[1]
    assert m.choose([vs[0]]) is vs[0]
    assert m.coverage_route.route[:2]==[2,1]


def test_b_fork_route_stable_under_scoring_and_pose_changes():
    g,m,p,vs=setup()
    d=m.groups[4][0];d._visibility=({d.cell},set());d.components.update(time_seconds=15.,important_task=False)
    m.memory[4]['status']='UNEXPLORED';vs.append(d);vs[0].components['important_task']=True
    m.choose(vs);route=list(m.coverage_route.route);count=m.coverage_route.stats['replans']
    assert all(k in route for k in (2,3,4))
    for i in range(8):
        vs[1].utility=1+i;vs[2].utility=10-i
        m.coverage_route.bind(p,g,(*g.world((44+i%2,44)),.2,.2))
        assert m.choose(vs).cell==vs[0].cell
        assert m.coverage_route.route==route
    assert m.coverage_route.stats['replans']==count


def test_c_cycle_shortest_uses_other_exit():
    # Test graph search independently of grid shape: asymmetric measured route
    # costs stand for canonical portal-to-portal A* results, not centroid costs.
    r=CoverageRoute({},lambda:0.)
    r.portals=[dict(portal_id=k,rooms=pair) for k,pair in [('ab',[1,2]),('bc',[2,3]),('cd',[3,4]),('da',[4,1])]]
    r.adj={'robot':[('bc',2.,2),('ab',8.,2)],'bc':[('cd',2.,3)],'cd':[('da',2.,4)],'ab':[('da',20.,1)]}
    cost,legs=r.shortest('robot',2,4)
    assert cost==4. and [x[2] for x in legs]==['bc','cd']


def test_d_return_tasks_retained_and_released_if_new_exit():
    g,m,p,vs=setup();r=m.coverage_route
    # Use real fixture paths with a return-friendly pose at the east door,
    # heading west: observing east now adds a costly rotation and detour.
    pose=(*g.world((54,44)),3.14159,.2);r.bind(p,g,pose)
    local=vs[0];local.cell=(54,44);local.yaw=0.;
    from thermal_centric import motion_time
    local.components['time_seconds']=motion_time([g.world(local.cell)],pose[2],local.yaw,0.,0.,m.cfg,p.speed,p.yaw_rate,p.look_time.predict(0.)['expected_seconds'])['seconds']
    r.task(m,local);r.graph(m)
    r.legs=[dict(source=1,destination=2,portal='P001'),dict(source=2,destination=1,portal='P001'),dict(source=1,destination=3,portal='P002')]
    assert r.return_schedule(m,{1:local,2:vs[1],3:vs[2]},[local])==2
    task=r.tasks[local.components['coverage_task_id']]
    assert task['state']=='RETURN_PENDING' and task['defer_evidence']['now_extra_s']>task['defer_evidence']['return_extra_s']
    covered=g.covered.copy();r.return_to['entered']=True
    assert r.choose(m,{1:local,2:vs[1],3:vs[2]},{1:[local]})==1
    assert r.reason=='execute retained return task'
    np.testing.assert_array_equal(g.covered,covered)
    local.components['inspection_gain']=.5
    assert r.return_schedule(m,{1:local,2:vs[1],3:vs[2]},[local]) is None


def test_e_spatial_task_completion_survives_relabel_and_reactivates_new_evidence():
    g,m,p,vs=setup();r=m.coverage_route;v=vs[1]
    task,blocked=r.task(m,v);tid=task['task_id'];assert not blocked
    r.feedback(tid,dict(success=True,actual_gain_m2=1.,timing=dict(valid_new_frame=True)))
    assert r.task(m,v)[1]
    m.topology.labels[m.topology.labels==2]=3
    assert r.task(m,v)[0]['task_id']==tid and r.task(m,v)[1]
    v._visibility=({v.cell,(45,70)},set())
    assert not r.task(m,v)[1]
    assert r.task(m,v)[0]['region']==3


def test_f_empty_branch_leaves_without_forever_commitment():
    g,m,p,vs=setup(2);m.destination=2
    assert m.choose([vs[2]]) is vs[2]
    assert m.coverage_route.route==[2,1,3]


def test_no_logical_portals_or_unsafe_edges_and_no_map_writes():
    g,m,p,vs=setup();before=g.covered.copy()
    for portal in m.topology.portals:portal['kind']='logical_distance_boundary';portal['wall_supported']=False
    assert not any(physical(x) for x in m.topology.portals)
    m.choose(vs);assert m.coverage_route.reason.startswith('fallback')
    np.testing.assert_array_equal(before,g.covered)
    g,m,p,vs=setup();g.log[58:61,:]=3.;m.coverage_route.bind(p,g,(*g.world((44,70)),0.,.2));m.physical_region=2
    m.coverage_route.graph(m)
    assert not m.coverage_route.shortest('robot',2,3)[1]


def test_failed_retry_requires_evidence_or_cooldown_and_invalid_frame_never_completes():
    g,m,p,vs=setup();r=m.coverage_route;v=vs[0]
    task,_=r.task(m,v);r.feedback(task['task_id'],dict(success=True,actual_gain_m2=5.,timing={}))
    assert task['state']=='FAILED' and r.task(m,v)[1]
    task['until']=-1
    assert not r.task(m,v)[1]


def test_loop_costs_use_real_grid_routes_and_footprint_not_centroids():
    from footprint_collision import FootprintGrid,RectFootprint
    from pathlib import Path
    import yaml
    from region_exploration import RegionExploration
    from test_target_aware import config
    g=FootprintGrid(.2,100);g.log[:]=3.;labels=np.zeros_like(g.log,dtype=np.int32)
    for key,ys,xs in ((1,slice(52,95),slice(5,48)),(2,slice(52,95),slice(52,95)),(3,slice(5,48),slice(52,95)),(4,slice(5,48),slice(5,48))):
        labels[ys,xs]=key;g.log[ys,xs]=-3.
    doors=[('ab',[1,2],(50,75),slice(71,79),slice(48,52),2),('bc',[2,3],(75,50),slice(48,52),slice(71,79),3),('cd',[3,4],(50,25),slice(21,29),slice(48,52),4),('da',[4,1],(25,50),slice(48,52),slice(21,29),1)]
    cfg=dict(config(),region_route_mode='racer_route_v1')
    m=RegionExploration(cfg,lambda:10.);m.grid=g;m.topology.labels=labels;m.physical_region=2
    robot=yaml.safe_load((Path(__file__).resolve().parents[3]/'config/robot_scout_mini.yaml').read_text())['robot'];g.footprint=RectFootprint(robot)
    m.topology.portals=[]
    for pid,pair,cell,ys,xs,key in doors:
        labels[ys,xs]=key;g.log[ys,xs]=-3.
        m.topology.portals.append(dict(portal_id=pid,rooms=pair,cell=cell,wall_supported=True,traversable=True,tentative=False,kind='measured_geometric_neck'))
    p=TargetAwareNBV(cfg);p.room_manager=m;r=m.coverage_route;r.bind(p,g,(*g.world((75,60)),-1.57,.2));r.graph(m)
    cost,legs=r.shortest('robot',2,3)
    assert legs==[(2,3,'bc')] and cost<20.
    assert r.path((75,60),(75,50),2,m,start_yaw=-1.57)


def test_candidate_must_follow_planned_physical_portal_sequence():
    g,m,p,vs=setup(2);r=m.coverage_route;r.graph(m)
    _,legs=r.shortest('robot',2,3)
    assert r.follows(m,vs[2],legs)
    assert not r.follows(m,vs[2],[(2,3,'P002')])
    # Relabeling an intermediate patch to an unsupported logical region
    # cannot turn it into a physical door.
    from path_navigation import route_cells
    intermediate=[c for c in route_cells(vs[2].path) if m.topology.at(c)==1]
    x,y=intermediate[len(intermediate)//2];m.topology.labels[y,x]=99
    assert not r.follows(m,vs[2],legs)


def test_return_plan_cancels_when_leaf_gains_a_trusted_exit():
    g,m,p,vs=setup();r=m.coverage_route
    task,_=r.task(m,vs[0]);task['state']='RETURN_PENDING'
    r.return_to=dict(region=1,branch=2,portal='P001',tasks=[task['task_id']],entered=True)
    m.topology.portals.append(dict(portal_id='extra',rooms=[2,3],cell=[60,60],kind='measured_geometric_neck',wall_supported=True,traversable=True,tentative=False))
    r.choose(m,{1:vs[0],2:vs[1],3:vs[2]},m.groups)
    assert r.return_to is None and task['state']=='PENDING'

def test_pending_target_is_never_deferred_for_a_shorter_return():
    g,m,p,vs=setup();r=m.coverage_route;local=vs[0]
    r.task(m,local);r.graph(m)
    r.legs=[dict(source=1,destination=2,portal='P001'),dict(source=2,destination=1,portal='P001'),dict(source=1,destination=3,portal='P002')]
    local.components.update(time_seconds=100.,inspection_terms=[dict(target_id='suspected',gain=.01)])
    assert r.return_schedule(m,{1:local,2:vs[1],3:vs[2]},[local]) is None
    assert r.tasks[local.components['coverage_task_id']]['state']=='PENDING'


def test_changed_candidate_visibility_is_not_new_geometry_for_failed_retry():
    g,m,p,vs=setup();r=m.coverage_route;v=vs[0]
    task,_=r.task(m,v);r.feedback(task['task_id'],dict(success=False,timing={}))
    v._visibility=({v.cell,(45,44)},{(55,44)})
    assert r.task(m,v)[1]
    g.log[44,45]=3.
    assert not r.task(m,v)[1]

def test_all_deduplicated_tasks_with_efficiency_disabled_do_not_crash():
    g,m,p,vs=setup();m.cfg['efficiency_fix_enabled']=False
    for v in vs:
        task,_=m.coverage_route.task(m,v)
        m.coverage_route.feedback(task['task_id'],dict(success=True,actual_gain_m2=1.,timing=dict(valid_new_frame=True)))
    assert m.choose(vs) is None
