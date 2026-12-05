#include "thermalnav_nbv/geometry_mapping.hpp"
#include <future>
#include <cassert>
#include <iostream>
using namespace thermalnav;
int main(){
 GeometryState state;state.size=40;state.resolution=.2;state.origin=-4.;state.height=1.7;state.log.assign(1600,0);state.clearance.assign(1600,0);state.support.assign(1600,0);state.voxels[{21,20,2}]=.8;
 auto run=[&]{return trace_geometry(state,{20,20},{.03,.07},.55,true,{{20,20},{38,38},{1,10},{19,20}},{{0.,0.},{3.65,3.65},{-3.83,-2.07},{-.2,0.}},{0.,1.6,2.4,.12},{1,2,0,2},{0,16,24,1});};
 auto reference=run();assert(reference.rays==4&&reference.hits==2&&reference.state.clearance[20*40+20]==3);assert(state.log[20*40+20]==0);
 std::vector<std::future<GeometryResult>> results;for(int i=0;i<16;i++)results.push_back(std::async(std::launch::async,run));
 for(auto& pending:results){auto result=pending.get();assert(result.state.log==reference.state.log&&result.state.clearance==reference.state.clearance&&result.state.support==reference.state.support&&result.state.voxels==reference.state.voxels);}
 std::vector<int32_t> labels(1600,0);labels[42]=8;labels[1520]=3;std::vector<uint8_t> free(1600,1);free[800]=0;
 auto grow=[&]{return expand_regions(labels,free,40,40);};auto expected=grow();std::vector<std::future<std::vector<int32_t>>> grown;
 for(int i=0;i<16;i++)grown.push_back(std::async(std::launch::async,grow));for(auto& pending:grown)assert(pending.get()==expected);
 assert(labels[43]==0&&expected[43]>0&&expand_regions({}, {},0,0).empty());
 std::cout<<"geometry owned state / 16 concurrent updates / ASAN+UBSAN: PASS\n";
}
