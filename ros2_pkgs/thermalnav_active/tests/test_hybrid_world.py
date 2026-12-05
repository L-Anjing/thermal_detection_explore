import sys,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from hybrid_world import native,StructuredBelief,utility,query,fuse_thermal,Journal,load_snapshot


def world(res=.1):return native().World3D(res,2)
def camera():return (np.array([.05,.05,.05]),np.eye(3),np.array([[50.,0,32],[0,50.,32],[0,0,1]]),64,64)
def corridor(w,end=(.05,.05,2.05),stamp=1):
    for i in range(12):w.integrate(np.array([end]),camera()[0],stamp+i,.01,5.)
    return np.array([end])

@pytest.mark.parametrize('res',[.05,.1,.2])
def test_sparse_occupancy_ground_high_structure_and_versions(res):
    w=world(res);o=np.array([0.,0.,.8]);p=np.array([[1.1,.1,0],[1.1,.1,2.5],[-1.1,-.1,.8]])
    r=w.integrate(p,o,1.,.01,5.);assert r['accepted'];assert np.all(w.values(p)[:,0]>.65)
    delta=w.delta();assert len(delta)>3;assert w.stats()['blocks']<100
    assert not w.integrate(p,o,1.,.01,5.)['accepted'];assert not len(w.delta())
    clone=world(res);clone.apply(delta,w.stats()['version']);np.testing.assert_array_equal(clone.values(p),w.values(p))


def test_max_range_invalid_near_and_unknown():
    w=world();o=np.array([.05,.05,.05]);w.integrate(np.array([[0,0,np.nan],[.05,.05,.06],[.05,.05,9.]]),o,1.,.1,1.)
    assert w.values(np.array([[.05,.05,1.05]]))[0,0]<.5
    assert w.values(np.array([[.05,.05,9.]]))[0,1]==0
    assert w.trace(o,[1.,1.,1.])['unknown']


def test_exact_endpoint_and_no_neighborhood_suppression():
    w=world();corridor(w)
    assert w.trace(camera()[0],[.05,.05,2.05])['visible']
    for i in range(7):w.integrate(np.array([[.05,.05,1.95]]),camera()[0],20.+i,.01,5.)
    assert w.trace(camera()[0],[.05,.05,2.05])['occupied']
    assert w.trace(camera()[0],[.05,.05,1.95])['visible']


def test_dynamic_free_carving_removes_surface_attributes():
    w=world();p=corridor(w);assert w.fuse(p,np.array([100.]),13.)==1
    for i in range(30):w.integrate(np.array([[.05,.05,3.05]]),camera()[0],20.+i,.01,5.)
    a=w.values(p)[0];assert a[0]<.35 and a[5]==0


def test_thermal_sync_fov_depth_and_occlusion():
    w=world();p=corridor(w);image=dict(image=np.full((64,64),12345,np.uint16),camera=camera(),stamp=12.02)
    assert fuse_thermal(w,p,12.,image,{})==1
    assert w.values(p)[0,3]==12345
    assert fuse_thermal(w,p,12.,dict(image,stamp=15.),{})==0
    assert fuse_thermal(w,np.array([[100,100,2.]]),12.,image,{})==0
    background=np.array([[.05,.05,3.05]])
    for i in range(12):w.integrate(background,camera()[0],20.+i,.01,5.)
    for i in range(12):w.integrate(p,camera()[0],40.+i,.01,5.)
    image['stamp']=51.02
    fuse_thermal(w,np.vstack((p,background)),51.,image,{})
    assert w.values(background)[0,5]==0


def test_weighted_surface_mean_variance_and_duplicate_stamp():
    w=world();p=corridor(w);w.fuse(p,np.array([100.]),13.);w.fuse(p,np.array([200.]),14.)
    a=w.values(p)[0];assert a[3]==150 and a[4]==2500 and a[5]==2
    assert w.fuse(p,np.array([999.]),14.)==0


def test_visibility_full_se3_height_fov_and_probability():
    w=world();o,R,K,width,height=camera()
    h=np.array([[.05,.05,2.05,.1,.1,.1,0.],[20.,0.,2.,.1,.1,.1,0.]])
    pd,m,_=query(w,h,camera(),dict(model='deterministic',surface_samples=2));assert m[0,3]>0 and pd[0]==0 and m[1,0]==0
    pdp,_,_=query(w,h,camera(),dict(model='probabilistic',surface_samples=2));assert 0<pdp[0]<.01
    R=np.diag([-1.,1.,-1.]);_,m,_=query(w,h,(o,R,K,width,height),dict(model='deterministic'));assert m[0,0]==0


def fixture_belief():
    b=StructuredBelief(dict(world_frame='odom',false_positive=.01))
    b.hyp=np.array([[0.,0.,1.,.4,.4,1.7,0.],[0.,0.,.2,1.7,.5,.3,0.]])
    b.mass=np.array([.2,.2]);b.absent=.5;b.unallocated=.1;b.C=np.zeros(2);b.E=np.zeros(2)
    b.pending[(10.,'optical')]=(np.array([.9,.1]),np.zeros(3),np.eye(3));return b

def packet(**kwargs):return dict(dict(source='real_detector',status='valid_no_detection',image_stamp=10.,optical_frame='optical'),**kwargs)

def test_negative_posterior_pose_specific_and_normalized():
    b=fixture_belief();assert b.detection(packet(),10.1)=='accepted'
    assert b.mass[0]<b.mass[1];assert b.mass[1]>0
    assert np.isclose(b.mass.sum()+b.absent+b.unallocated,1.)
    np.testing.assert_array_equal(b.E,[.9,.1])
    m=b.mass.copy();assert b.detection(packet(),10.2)=='unmatched_or_duplicate';np.testing.assert_array_equal(b.mass,m)

@pytest.mark.parametrize('status',['error','timeout','invalid'])
def test_failure_retry_no_evidence_or_negative(status):
    b=fixture_belief();before=b.mass.copy();assert b.detection(packet(status=status),10.1)=='retryable_failure'
    np.testing.assert_array_equal(before,b.mass);assert not b.E.any();assert b.detection(packet(),10.2)=='accepted'


def test_missing_expired_and_wrong_frame():
    b=fixture_belief();before=b.mass.copy();assert b.detection(packet(),12.)=='expired'
    assert b.detection(packet(optical_frame='other'),10.1)=='unmatched_or_duplicate';np.testing.assert_array_equal(b.mass,before)


def test_unlocalized_positive_is_not_negative_or_fake_measurement():
    b=fixture_belief();prior=b.absent;assert b.detection(packet(status='detected'),10.1)=='accepted'
    assert b.absent<prior and not b.last['localized'];assert b.last['measurement'] is None


def test_localized_positive_gaussian_false_alarm_and_bad_covariance():
    b=fixture_belief();d=dict(position=[0,0,1],covariance=(np.eye(3)*.01).tolist(),frame_id='odom')
    assert b.detection(packet(status='detected',detections=[d]),10.1)=='accepted';assert b.mass[0]>b.mass[1] and b.absent>0
    b=fixture_belief();d['covariance']=np.zeros((3,3)).tolist();before=b.mass.copy()
    assert b.detection(packet(status='detected',detections=[d]),10.1)=='invalid_localization';np.testing.assert_array_equal(before,b.mass)


def test_support_only_conditional_pose_size_not_air_population():
    w=world();b=StructuredBelief({});assert not len(b.mass)
    # Horizontal surface with measured clear space immediately above it.
    p=np.array([[x+.05,y+.05,.05] for x in np.arange(-.3,.4,.1) for y in np.arange(-.3,.4,.1)])
    for i in range(12):w.integrate(p,np.array([.05,.05,1.05]),i+1.,.01,5.)
    b.add_support(w,w.delta());assert len(b.mass)>0
    assert set(b.labels)=={'standing','sitting','lying','uncertain'}
    assert np.isclose(b.mass.sum()+b.unallocated,.5) and np.isclose(b.absent,.5)
    assert np.all(b.hyp[:,2]-b.hyp[:,5]/2>=.09)


def test_binary_event_information_gain_is_not_detection_gain():
    a=utility([.5],[1.],0.);assert a['detection_gain']==.5;assert a['information_gain']==pytest.approx(math.log(2))
    a=utility([.5,.5],[1.,1.],0.);assert a['detection_gain']==1. and a['information_gain']==pytest.approx(0.,abs=1e-12)
    assert utility([.2,.3],[0,0])['information_gain']==pytest.approx(0.,abs=1e-12)


def test_incremental_immutable_snapshot_and_exact_thermal(tmp_path):
    w=world();p=corridor(w);b=fixture_belief();j=Journal(tmp_path)
    ref1=j.write(w,b,w.delta());clone,_=load_snapshot(ref1);old=clone.values(p).copy()
    w.fuse(p,np.array([123.]),13.);ref2=j.write(w,b,w.delta());assert clone.values(p)[0,5]==0
    newer,_=load_snapshot(ref2);assert newer is clone and newer.values(p)[0,3]==123.
    older,_=load_snapshot(ref1);np.testing.assert_array_equal(older.values(p),old)


def test_shadow_deduplicates_and_preserves_candidate_decision(tmp_path):
    from hybrid_shadow import rank_candidates
    import hybrid_shadow
    w=world();b=fixture_belief();j=Journal(tmp_path);ref=j.write(w,b,w.delta());ref['history']=[]
    c=SimpleNamespace(cell=(1,2),yaw=.2,path=[],utility=17.,components={'unknown_expected_m2':3.})
    q=(0,0,0,0)
    planner=SimpleNamespace(cfg={'hybrid_world':{'shadow_mode':True}},candidates=[c],observation_pose=lambda *a:q,observation_pose_xy=lambda *a:q)
    old=hybrid_shadow.adaptive_samples;hybrid_shadow.adaptive_samples=lambda *a:[((0,0),0,1)]*5
    views=[(np.zeros(3),np.eye(3),camera()[2],64,64)]
    try:result=rank_candidates(planner,SimpleNamespace(hybrid_snapshot=ref),q,views)
    finally:hybrid_shadow.adaptive_samples=old
    assert result['path_top'][0]['novel_views']==1 and result['path_top'][0]['raw_views']==6
    assert result['path_top'][0]['path_detection']==pytest.approx(result['path_top'][0]['endpoint_detection'])
    assert c.utility==17. and c.components=={'unknown_expected_m2':3.} and c.path==[]


def analytic_room(obstacle=None):
    w=world(.2);keys=np.array([(x,y,z) for x in range(-5,23) for y in range(-12,13) for z in range(-2,17)])
    d=np.zeros((len(keys),12));d[:,:3]=keys;d[:,3]=-4;d[:,4]=10;d[:,5]=1;d[:,10]=-1
    if obstacle is not None:d[np.array([obstacle((k+.5)*.2) for k in keys]),3]=4
    w.apply(d,1)
    cam=(np.array([.05,.05,1.05]),np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]),np.array([[60.,0.,64],[0.,60.,48],[0,0,1.]]),128,96)
    return w,cam


def test_wall_table_floating_structure_and_posture_visibility():
    hyp=np.array([[3.,.05,.95,.45,.4,1.7,0],[3.,.05,.3,1.7,.5,.35,0]])
    w,cam=analytic_room();_,clear,_=query(w,hyp,cam,dict(model='deterministic',surface_samples=8));assert np.all(clear[:,1]>.99)
    w,cam=analytic_room(lambda p:1.4<p[0]<1.8)
    _,wall,_=query(w,hyp,cam,dict(model='deterministic',surface_samples=8));assert not wall[:,1].any()
    w,cam=analytic_room(lambda p:1.4<p[0]<1.8 and p[2]<.8)
    _,table,_=query(w,hyp,cam,dict(model='deterministic',surface_samples=8));assert 0<table[0,1]<1 and table[1,1]<table[0,1]
    w,cam=analytic_room(lambda p:1.4<p[0]<1.8 and 1.1<p[2]<1.5)
    _,floating,_=query(w,hyp,cam,dict(model='deterministic',surface_samples=8));assert floating[0,1]<1 and floating[1,1]>floating[0,1]
    assert np.all(floating[:,7]>0)


def test_model_comparison_distance_and_thermal_proxy():
    w,cam=analytic_room();h=np.array([[2.,0.,1.,.5,.5,1.5,0],[4.,0.,1.,.5,.5,1.5,0]])
    const,_,_=query(w,h,cam,{},'2d_constant');decay,_,_=query(w,h,cam,{},'2d_distance_decay')
    assert const[0]==const[1] and decay[0]>decay[1]
    geom,_,_=query(w,h,cam,{},'geometry');proxy,_,_=query(w,h,cam,{},'thermal_proxy')
    np.testing.assert_array_equal(geom,proxy) # no invented thermal information


def test_model_mismatch_sensitivity():
    matched=fixture_belief();mismatch=fixture_belief()
    mismatch.pending[(10.,'optical')]=(np.array([.3,.03]),np.zeros(3),np.eye(3))
    matched.detection(packet(),10.1);mismatch.detection(packet(),10.1)
    assert matched.mass[0]<mismatch.mass[0]


def test_opportunities_without_detector_and_repeat_view(monkeypatch):
    import hybrid_world
    b=fixture_belief();b.pending.clear()
    monkeypatch.setattr(hybrid_world,'query',lambda *a:(np.array([.9,.1]),None,1.))
    image=dict(camera=camera(),frame='optical',stamp=10.)
    b.observe(None,image);b.observe(None,dict(image,stamp=10.1))
    np.testing.assert_array_equal(b.C,[.9,.1]);assert not b.E.any()
    b.detection(packet(status='error'),10.2);assert b.detection(packet(image_stamp=10.1),10.3)=='accepted'
    b.observe(None,dict(image,stamp=10.4));before=b.mass.copy();e=b.E.copy()
    assert b.detection(packet(image_stamp=10.4,status='detected'),10.5)=='duplicate_view'
    assert b.last['status']=='detected' and not b.last['belief_changed']
    np.testing.assert_array_equal(before,b.mass);np.testing.assert_array_equal(e,b.E)


def test_background_worker_scan_thermal_incremental_handoff(tmp_path):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from hybrid_world import update
    cfg=dict(resolution_m=.1,threads=2,range_m=5.,thermal=True,belief=False)
    scan=np.array([[.05,.05,2.05]])
    with ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) as executor:
        for i in range(12):result=executor.submit(update,cfg,str(tmp_path),(scan,camera()[0],i+1.),[],[],i+1.,False).result(timeout=20)
        image=dict(image=np.full((64,64),17000,np.uint16),camera=camera(),stamp=12.02,frame='optical')
        result=executor.submit(update,cfg,str(tmp_path),None,[image],[],12.03,False).result(timeout=20)
    assert result['stats']['thermal_fused']==1 and result['visual'] is None
    mapped,_=load_snapshot(result['ref']);assert mapped.values(scan)[0,3]==17000
    assert result['stats']['allocated_bytes']>0


def test_external_cli_defaults_and_truth_boundary(tmp_path):
    import subprocess,os
    root=Path(__file__).resolve().parents[3]
    env=dict(os.environ,HYBRID_WORLD_ENABLED='true',HYBRID_PROFILE='utility')
    result=subprocess.run(['bash',str(root/'start.sh'),'--simulator','external','--headless','--dry-run'],env=env,text=True,capture_output=True)
    assert result.returncode==0
    env['MOCK_SEARCH_SENSOR_CONFIG']='not-opened.yaml'
    result=subprocess.run(['bash',str(root/'start.sh'),'--simulator','external','--dry-run'],env=env,text=True,capture_output=True)
    assert result.returncode!=0 and 'external mode cannot use scene-ground-truth mock sensor' in result.stderr
    import ast
    for name in ('hybrid_world.py','hybrid_runtime.py','hybrid_shadow.py'):
        tree=ast.parse((root/'ros2_pkgs/thermalnav_active/scripts'/name).read_text())
        modules=[n.module or '' for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]+[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
        assert not any(m.startswith(('isaac','pxr','omni','mock_search_sensor')) for m in modules)


def test_existing_mock_localization_schema_is_preserved():
    b=fixture_belief();d=dict(position=[0,0,1],covariance=(np.eye(3)*.04).tolist(),frame='odom')
    assert b.detection(packet(status='detected',source='mock',detections=[d]),10.1)=='accepted';assert b.last['localized']
