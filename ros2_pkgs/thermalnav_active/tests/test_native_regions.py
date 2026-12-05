import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stable_regions import StableRegions
from cpp_nbv import library


def same(a,b):
    if isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,(list,tuple,deque)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b


def test_native_growth_preserves_row_major_seeding_bfs_ties_and_array_aliases():
    rng=np.random.default_rng(1124)
    for shape in ((0,0),(1,1),(2,7),(30,36),(50,60)):
        for _ in range(12):
            occ=rng.choice([-1,0,100],size=shape,p=[.12,.76,.12]).astype(np.int8)
            labels=rng.integers(0,10,size=shape,dtype=np.int32)
            labels[rng.random(shape)>.08]=0
            a=StableRegions({});b=StableRegions({'nbv_backend':'cpp'})
            a.labels=labels.copy();b.labels=labels.copy();alias=b.labels;before=occ.copy()
            np.testing.assert_array_equal(a.expand(occ),b.expand(occ))
            assert b.labels is alias
            np.testing.assert_array_equal(occ,before)


def test_native_growth_replays_large_actual_occupancy_with_sparse_seeds():
    root=Path(__file__).resolve().parents[3]
    occ=np.load(root/'log/thermal_centric_v1/nbv_v1_b_final/frame_002.npz')['occ']
    a=StableRegions({});b=StableRegions({'nbv_backend':'cpp'})
    a.labels=np.zeros(occ.shape,np.int32);free=np.argwhere(occ==0)
    for k,(y,x) in enumerate(free[::max(1,len(free)//25)]):a.labels[y,x]=k+1
    b.labels=a.labels.copy()
    np.testing.assert_array_equal(a.expand(occ),b.expand(occ))


def test_native_growth_owns_inputs_and_is_deterministic_across_threads():
    labels=np.zeros((40,50),np.int32);labels[2,40]=8;labels[35,2]=3
    free=np.ones(labels.shape,np.uint8);free[15,3:45]=0
    before=labels.copy();labels.flags.writeable=False;free.flags.writeable=False
    with ThreadPoolExecutor(max_workers=4) as pool:
        out=list(pool.map(lambda _:library().expand_regions(labels,free),range(12)))
    for other in out[1:]:np.testing.assert_array_equal(other,out[0])
    np.testing.assert_array_equal(labels,before)


def test_native_growth_keeps_split_merge_alias_and_missing_reacquisition_history():
    a=StableRegions({'efficiency_fix_enabled':True});b=StableRegions({'efficiency_fix_enabled':True,'nbv_backend':'cpp'})
    occ=np.full((50,50),-1,np.int8);occ[5:35,5:25]=0
    samples=[(occ.copy(),np.where(occ==0,7,0))]
    occ[5:35,25:40]=0;samples.append((occ.copy(),np.where(occ==0,99,0)))
    occ[5:35,24]=100;split=np.zeros_like(occ);split[5:35,5:24]=3;split[5:35,25:40]=8
    samples.extend([(occ.copy(),split.copy())]*2)
    occ[5:35,24]=0;samples.extend([(occ.copy(),np.where(occ==0,45,0))]*2)
    for stamp,(geometry,proposal) in enumerate(samples,1):
        kinds={int(k):'rose2' for k in np.unique(proposal) if k>0}
        same(a.associate(proposal,geometry,kinds,float(stamp)),b.associate(proposal,geometry,kinds,float(stamp)))
        same({k:v for k,v in a.__dict__.items() if k!='cfg'},{k:v for k,v in b.__dict__.items() if k!='cfg'})
    hidden=np.full_like(occ,-1)
    for stamp,geometry in ((7.,hidden),(8.,occ)):
        same(a.bootstrap(np.zeros_like(occ),geometry,{},stamp),b.bootstrap(np.zeros_like(occ),geometry,{},stamp))
        same({k:v for k,v in a.__dict__.items() if k!='cfg'},{k:v for k,v in b.__dict__.items() if k!='cfg'})
