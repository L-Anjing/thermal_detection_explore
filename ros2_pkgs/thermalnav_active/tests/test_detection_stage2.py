"""Stage 2 contracts: sensor boundary, detector execution, and shadow-only gain."""
import copy,json,sys
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from test_search_belief import fixture,observe,packet
from mock_search_sensor import MockSearchSensor
from detection_shadow import rank_candidates,cumulative_field
from search_belief import SearchBeliefMap
from nbv_planner import NBVViewpoint


def sample(sensor,g,o,R,K,stamp=10.):return sensor.observe(g,o,R,K,320,180,stamp,'thermal_optical')


def test_mock_detection_miss_failure_dropout_and_no_target():
    g,m,o,R,K=fixture()
    sensor=MockSearchSensor(dict(p_base=1.,position_noise_m=.2),[[3.,0.,.9]])
    result=sample(sensor,g,o,R,K);assert result['source']=='mock' and result['status']=='detected'
    assert set(result)=={'source','status','image_stamp','optical_frame','detections'}
    d=result['detections'][0];assert np.linalg.norm(np.array(d['position'])-[3.,0.,.9])>0
    assert np.allclose(d['covariance'],np.eye(3)*.04)
    for cfg,status in [({'miss_rate':1.},'valid_no_detection'),({'failure_rate':1.},'error')]:
        s=MockSearchSensor(dict(p_base=1.,**cfg),[[3.,0.,.9]])
        assert sample(s,g,o,R,K)['status']==status
        if status=='valid_no_detection':assert s.stats['false_negatives']==1
    assert sample(MockSearchSensor({'drop_rate':1.},[]),g,o,R,K) is None
    assert sample(MockSearchSensor({},[]),g,o,R,K)['status']=='valid_no_detection'


def test_seed_and_model_independence():
    g,m,o,R,K=fixture(p_base=.1)
    a=MockSearchSensor(dict(seed=29,p_base=.8,miss_rate=.3),[[3.,0.,.9]])
    b=MockSearchSensor(dict(seed=29,p_base=.8,miss_rate=.3),[[3.,0.,.9]])
    assert [sample(a,g,o,R,K,i) for i in range(40)]==[sample(b,g,o,R,K,i) for i in range(40)]
    assert a.cfg['p_base']!=m.base
    with pytest.raises(ValueError):MockSearchSensor({'failure_rate':1.1},[])


@pytest.mark.parametrize('wall',[0.,3.])
def test_sensor_occlusion_and_outside_fov_do_not_reveal_hidden_truth(wall):
    g,m,o,R,K=fixture();g.log[:,g.cell((2.,0.))[0]]=wall
    result=sample(MockSearchSensor({'p_base':1.},[[3.,0.,.9],[-2.,0.,.9]]),g,o,R,K)
    assert result['status']=='valid_no_detection' and result['detections']==[]
    assert 'visible_truth_count' not in result and 'targets' not in result


def test_execution_evidence_missing_failure_retry_and_dedup():
    g,m,o,R,K=fixture(execution_tracking=True,mock_enabled=True,model='constant',p_base=.5)
    assert observe(m,g,o,R,K);potential=m.evidence.copy()
    np.testing.assert_allclose(m.belief,.1);assert not m.executed_evidence.any()
    assert not m.detection(g,packet(source='mock',status='error'),10.01,mock=True)
    assert not m.executed_evidence.any()
    assert not observe(m,g,o,R,K,11.)  # Same potential opportunity, valid retry after failure.
    assert m.detection(g,packet(source='mock',image_stamp=11.),11.01,mock=True)
    assert m.executed_evidence.any() and len(m.detector_viewpoints)==1
    np.testing.assert_array_equal(m.evidence,potential)
    posterior=m.belief.copy();executed=m.executed_evidence.copy()
    assert not m.detection(g,packet(source='mock',image_stamp=11.),11.02,mock=True)
    assert not observe(m,g,o,R,K,12.)
    assert (12.,'thermal_optical') not in m.pending
    np.testing.assert_array_equal(m.belief,posterior);np.testing.assert_array_equal(m.executed_evidence,executed)


def test_positive_centroid_is_explicit_not_a_fov_negative_or_fabricated_posterior():
    g,m,o,R,K=fixture(mock_enabled=True,execution_tracking=True);observe(m,g,o,R,K)
    p=packet(source='mock',status='detected',detections=[dict(position=[3.,0.,.9],covariance=(np.eye(3)*.04).tolist())])
    assert not m.detection(g,p,10.01,mock=True)
    np.testing.assert_allclose(m.belief,.1);assert m.executed_evidence.any()
    assert m.last_result['status']=='detected' and m.negative_updates==0


def test_expired_and_invalid_sources_do_not_create_executed_evidence():
    g,m,o,R,K=fixture(mock_enabled=True);observe(m,g,o,R,K)
    assert not m.detection(g,packet(source='real_detector'),10.01,mock=True)
    assert not m.detection(g,packet(source='mock'),12.,mock=True)
    assert not m.executed_evidence.any();np.testing.assert_allclose(m.belief,.1)


def test_early_result_waits_for_validated_matching_image():
    from active_node import ActiveNode
    g,m,o,R,K=fixture(mock_enabled=True);m.sync(g)
    from collections import deque
    node=S(grid=g,search_belief=m,search_detection_pending=deque(maxlen=64),search_belief_error='',
           planner=S(cfg={}),get_clock=lambda:S(now=lambda:S(nanoseconds=10010000000)))
    node.drain_search_results=lambda:ActiveNode.drain_search_results(node)
    node.publish_search_snapshot=lambda now:None
    ActiveNode.on_search_detection(node,S(data=json.dumps(packet(source='mock'))),mock=True)
    np.testing.assert_allclose(m.belief,.1);assert len(node.search_detection_pending)==1
    observe(m,g,o,R,K);node.drain_search_results()
    assert np.any(m.belief<.1) and not node.search_detection_pending


def test_resolution_prior_scaling_snapshot_and_expansion():
    from active_core import Grid
    coarse=SearchBeliefMap({});coarse.sync(Grid(.2,20))
    fine=SearchBeliefMap({});fine.sync(Grid(.1,40))
    assert np.isclose(1-(1-fine.cell_prior)**4,coarse.cell_prior)
    g,m,o,R,K=fixture(mock_enabled=True);observe(m,g,o,R,K);m.detection(g,packet(source='mock'),10.01,mock=True)
    old=m.executed_evidence.copy();larger=Grid(.2,140);larger.log[:]=-3.;m.sync(larger)
    np.testing.assert_array_equal(m.executed_evidence[20:120,20:120],old)
    snapshot=m.snapshot(larger);assert set(snapshot)=={'belief','geometry','viewpoints'}
    snapshot['belief'][:]=1.;assert np.any(m.belief<1.)


def ranking_fixture():
    from test_target_aware import config
    from target_aware import TargetAwareNBV
    g,m,o,R,K=fixture(model='distance_decay',decay_length_m=4.,p_base=.8)
    m.sync(g);m.belief[:]=0.
    for x in range(g.size):
        for y in range(g.size):
            wx,wy=g.world((x,y))
            if 3.<wx<3.8 and abs(wy)<.3:m.belief[y,x]=.8
    g.detection_search=m.snapshot(g)
    cfg=config();cfg.update(nbv_backend='cpp',detection_shadow=dict(enabled=True,shadow_mode=True),search_belief=dict(model='distance_decay',decay_length_m=4.,p_base=.8),thermal_path_spacing_m=2.,thermal_path_max_samples=6)
    p=TargetAwareNBV(cfg,clock=lambda:10.);pose=(.05,.05,0.,.9)
    candidates=[]
    for x,utility in [(4.,10.),(-2.,1.)]:
        c=g.cell((x,.05));v=NBVViewpoint(c,0.,set(),[g.cell(pose),c],'MOVE');v.utility=utility
        v.components=dict(time_seconds=10.,known_new_m2=2.,unknown_expected_m2=.5)
        candidates.append(v)
    p.candidates=candidates
    return p,g,pose,[(np.zeros(3),R,K,320,180)]


def test_cumulative_probability_hand_calculation():
    assert cumulative_field([{(1,2):.5},{(1,2):.5,(3,4):.2}])=={(1,2):.75,(3,4):.2}


def test_endpoint_path_ranking_differs_without_changing_candidates_or_maps():
    p,g,pose,views=ranking_fixture();before=[(id(v),v.utility,copy.deepcopy(v.path)) for v in p.candidates]
    belief=g.detection_search['belief'].copy();occ=g.log.copy();coverage=g.covered.copy()
    result=rank_candidates(p,g,pose,views)
    assert result['state']=='READY'
    assert result['endpoint_top'][0]['cell']==list(p.candidates[1].cell)
    assert result['path_top'][0]['cell']==list(p.candidates[0].cell)
    for v,(identity,utility,path) in zip(p.candidates,before):
        assert id(v)==identity and v.utility==utility and v.path==path
        assert v.components['detection_shadow']['path_cell_mass']>=v.components['detection_shadow']['endpoint_cell_mass']
    np.testing.assert_array_equal(g.detection_search['belief'],belief);np.testing.assert_array_equal(g.log,occ);np.testing.assert_array_equal(g.covered,coverage)


def test_dense_route_geometry_and_repeated_observation_do_not_multiply_gain():
    p,g,pose,views=ranking_fixture();a=rank_candidates(p,g,pose,views)
    for v in p.candidates:v.path=[v.path[0],v.path[0],v.path[-1],v.path[-1]]
    b=rank_candidates(p,g,pose,views)
    assert np.isclose(a['path_top'][0]['path_cell_mass'],b['path_top'][0]['path_cell_mass'])
    assert all(v.components['detection_shadow']['novel_path_views']<=v.components['detection_shadow']['raw_path_views'] for v in p.candidates)


def test_constant_decay_and_model_mismatch_sensitivity():
    g,_,o,R,K=fixture()
    near=MockSearchSensor(dict(seed=2,p_base=1.,model='constant',position_noise_m=0.),[[2.,0.,.9]])
    far=MockSearchSensor(dict(seed=2,p_base=1.,model='distance_decay',decay_length_m=2.,position_noise_m=0.),[[5.,0.,.9]])
    assert all(sample(near,g,o,R,K,i)['status']=='detected' for i in range(80))
    assert sum(sample(far,g,o,R,K,i)['status']=='detected' for i in range(80))<20
    # Same valid sensor outcome; optimistic robot model depresses posterior more.
    posteriors=[]
    for pd in (.2,.8):
        g,m,o,R,K=fixture(model='constant',p_base=pd,mock_enabled=True)
        observe(m,g,o,R,K);m.detection(g,packet(source='mock'),10.01,mock=True)
        posteriors.append(float(m.belief[m.executed_evidence>0].mean()))
    assert posteriors[1]<posteriors[0]


def test_mock_adapter_preserves_live_image_subscription_buffer(monkeypatch):
    """The subscribed append callback and sensor processor must share one deque."""
    import rclpy
    import thermal_lidar_node as module
    from sensor_msgs.msg import Image
    root=Path(__file__).resolve().parents[3];package=root/'ros2_pkgs/thermalnav_active'
    monkeypatch.setattr(module,'get_package_share_directory',lambda _:str(package))
    args=['--ros-args','-p','use_sim_time:=true','-p','robot_config:='+str(root/'config/robot_scout_mini.yaml'),
          '-p','target_config:='+str(package/'config/target_aware.yaml'),
          '-p','mock_search_sensor_config:='+str(package/'config/mock_search_sensor.yaml'),
          '-p','mock_world_file:='+str(package/'worlds/teaching_building_people.world')]
    rclpy.init(args=args);node=None
    try:
        node=module.ThermalLidarNode()
        subscription=next(s for s in node.subscriptions if s.topic_name==node.robot['thermal_camera']['image_topic'])
        message=Image();subscription.callback(message)
        assert len(node.images)==1 and node.images[0] is message
        assert node.images.maxlen==12 and node.mock_search.node.images is node.images
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()
