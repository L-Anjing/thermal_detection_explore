import gc
import sys
import weakref
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from control_gc import IdleCollections


class Cycle:
    pass


def test_full_heap_collection_waits_for_zero_and_idle_but_young_gc_stays_enabled():
    cycle=Cycle();cycle.self=cycle;reference=weakref.ref(cycle)
    gc.collect(2) # Promote the still-live cycle before dropping its last owner.
    del cycle
    thresholds=gc.get_threshold();callbacks=list(gc.callbacks);stops=[]
    policy=IdleCollections()
    try:
        assert gc.isenabled() and gc.get_threshold()[:2]==thresholds[:2]
        policy.maintain(False,lambda:stops.append(True))
        retained=[[] for _ in range(50000)]
        assert reference() is not None and not stops
        assert policy.generations[0]['count']>0
        assert policy.generations[2]['count']==0
        policy.maintain(True,lambda:stops.append(reference() is not None))
        assert stops==[True] and reference() is None
        assert policy.idle_full==1 and policy.active_full==0
        assert len(retained)==50000
    finally:policy.close()
    assert gc.get_threshold()==thresholds and gc.callbacks==callbacks


def test_idle_collections_are_rate_limited_and_motion_never_starts_one():
    clock=[0.];stops=[];policy=IdleCollections(clock=lambda:clock[0])
    try:
        policy.maintain(True,lambda:stops.append(clock[0]))
        clock[0]=1.;policy.maintain(True,lambda:stops.append(clock[0]))
        clock[0]=100.;policy.maintain(False,lambda:stops.append(clock[0]))
        assert stops==[0.]
        policy.maintain(True,lambda:stops.append(clock[0]))
        assert stops==[0.,100.] and policy.idle_full==2
    finally:policy.close()


def test_explicitly_disabled_gc_is_preserved():
    enabled=gc.isenabled();thresholds=gc.get_threshold();stops=[];gc.disable()
    policy=IdleCollections()
    try:
        policy.maintain(True,lambda:stops.append(True))
        assert not gc.isenabled() and gc.get_threshold()==thresholds and not stops
    finally:
        policy.close()
        if enabled:gc.enable()
