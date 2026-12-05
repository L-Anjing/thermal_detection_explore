"""Contracts using the production BEV projection and occlusion code."""
import math,sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from active_core import Grid
from search_belief import SearchBeliefMap


def fixture(**cfg):
    g=Grid(.2,100,floor=0.,ground_method='legacy_height_threshold');g.log[:]=-3.
    return g,SearchBeliefMap(cfg),np.array([.05,.05,.9]),np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]),np.array([[100.,0.,160.],[0.,100.,90.],[0.,0.,1.]])


def observe(m,g,o,R,K,stamp=10.):
    return m.observe(g,o,R,K,320,180,stamp,'thermal_optical')


def packet(**extra):
    return dict(dict(source='real_detector',status='valid_no_detection',image_stamp=10.,optical_frame='thermal_optical'),**extra)


def test_fov_constant_missing_detection_and_occupancy_unchanged():
    g,m,o,R,K=fixture(model='constant',p_base=.3);before=g.log.copy()
    assert observe(m,g,o,R,K)
    y,x=np.where(m.evidence>0);world=g.origin+(np.c_[x,y]+.5)*g.res
    assert len(x)>0 and np.all(world[:,0]>o[0])
    assert not m.evidence[:,:g.cell((-1.,0.))[0]].any()
    np.testing.assert_allclose(m.evidence[y,x],.3)
    np.testing.assert_array_equal(g.log,before);assert not g.covered.any()
    np.testing.assert_allclose(m.belief,.1)


@pytest.mark.parametrize('wall',[3.,0.])
def test_wall_and_unknown_occlusion(wall):
    g,m,o,R,K=fixture();x=g.cell((2.,0.))[0];g.log[:,x]=wall
    assert observe(m,g,o,R,K);assert not m.evidence[:,x:].any()


def test_distance_decay_and_bayesian_hand_calculation():
    g,m,o,R,K=fixture(p_base=.6,prior=.2,decay_length_m=3.)
    assert m.probability(1.)>m.probability(5.)
    observe(m,g,o,R,K);e=m.evidence.copy();assert m.detection(g,packet(),10.01)
    mask=e>0
    np.testing.assert_allclose(m.belief[mask],.2*(1-e[mask])/(1-.2*e[mask]),rtol=1e-6)
    np.testing.assert_allclose(m.belief[~mask],.2)
    before=m.belief.copy();assert not m.detection(g,packet(),10.01)
    np.testing.assert_array_equal(m.belief,before)


@pytest.mark.parametrize('status',['detected','error','timeout','invalid','missing'])
def test_nonnegative_outcomes_preserve_belief(status):
    g,m,o,R,K=fixture();observe(m,g,o,R,K)
    assert not m.detection(g,packet(status=status),10.01)
    np.testing.assert_allclose(m.belief,.1)


@pytest.mark.parametrize('extra',[{'image_stamp':9.},{'optical_frame':'other'},{'source':'mock'}])
def test_mismatched_packet(extra):
    g,m,o,R,K=fixture();observe(m,g,o,R,K)
    assert not m.detection(g,packet(**extra),10.01)
    np.testing.assert_allclose(m.belief,.1)


def test_expiry_and_mock_source_gate():
    g,m,o,R,K=fixture();observe(m,g,o,R,K)
    assert not m.detection(g,packet(source='mock'),10.01,mock=True)
    assert not m.detection(g,packet(),12.)
    np.testing.assert_allclose(m.belief,.1)
    g,m,o,R,K=fixture(mock_enabled=True);observe(m,g,o,R,K)
    assert not m.detection(g,packet(),10.01,mock=True)
    assert m.detection(g,packet(source='mock'),10.01,mock=True)
    assert np.any(m.belief<.1)


def test_static_revisit_and_new_view():
    g,m,o,R,K=fixture();observe(m,g,o,R,K);initial=m.evidence.copy()
    for i in range(100):assert not observe(m,g,o,R,K,11+i)
    np.testing.assert_array_equal(m.evidence,initial)
    assert observe(m,g,o+np.array([0.,1.,0.]),R,K,120.)
    assert np.any(m.evidence>initial)
    assert not observe(m,g,o,R,K,121.)
    yaw=.5;Q=np.array([[math.cos(yaw),-math.sin(yaw),0.],[math.sin(yaw),math.cos(yaw),0.],[0.,0.,1.]])
    assert observe(m,g,o,Q@R,K,122.)
    assert len(m.viewpoints)==3


def test_expansion_origin_and_delayed_result_world_alignment():
    g,m,o,R,K=fixture();observe(m,g,o,R,K);old=m.evidence.copy()
    expanded=Grid(.2,140,floor=0.,ground_method='legacy_height_threshold');expanded.log[:]=-3.
    m.sync(expanded);np.testing.assert_array_equal(m.evidence[20:120,20:120],old)
    assert m.detection(expanded,packet(),10.01)
    np.testing.assert_allclose(m.belief[20:120,20:120][old>0],.1*(1-old[old>0])/(1-.1*old[old>0]),rtol=1e-6)
    shifted=Grid(.2,160);shifted.origin=-16.;shifted.log[:]=-3.;m.sync(shifted)
    np.testing.assert_array_equal(m.evidence[30:130,30:130],old)
    shifted.origin+=.03
    with pytest.raises(ValueError):m.sync(shifted)


def test_region_resegmentation_only_aggregates():
    g,m,o,R,K=fixture();observe(m,g,o,R,K);before=m.evidence.copy();belief=m.belief.copy()
    labels=np.ones((g.size,g.size),np.int32)
    a=m.region_summary(g,labels);labels[:,:50]=9;labels[:,50:]=42
    b=m.region_summary(g,labels);assert set(a)=={1} and set(b)=={9,42}
    np.testing.assert_array_equal(m.evidence,before);np.testing.assert_array_equal(m.belief,belief)


def test_invalid_input_and_probability_endpoints():
    for prior in (0.,1.):
        g,m,o,R,K=fixture(model='constant',p_base=1.,prior=prior)
        assert not observe(m,g,o*np.nan,R,K)
        assert observe(m,g,o,R,K);assert m.detection(g,packet(),10.01)
        assert np.isfinite(m.belief).all();assert np.all((m.belief>=0)&(m.belief<=1))
    for cfg in ({'p_base':float('nan')},{'rotation_rad':0},{'shadow_mode':False}):
        with pytest.raises(ValueError):SearchBeliefMap(cfg)


def test_display_distinguishes_unknown_obstacle_and_zero():
    g,m,o,R,K=fixture();g.log[0,0]=0;g.log[0,1]=3
    evidence,belief=m.display(g)
    assert tuple(evidence[0,:3])==(-1,100,1)
    assert belief[0,0]==-1 and belief[0,1]==100
