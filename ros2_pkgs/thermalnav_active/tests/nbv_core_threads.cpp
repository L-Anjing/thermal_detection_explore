#include "thermalnav_nbv/core.hpp"
#include <cassert>
#include <iostream>
using namespace thermalnav;
int main(){Camera c;c.offset=V3(.3,0,.2);c.rotation<<0,0,1,-1,0,0,0,-1,0;c.K<<231,0,160,0,231,90,0,0,1;c.width=320;c.height=180;VisibilityConfig cfg;cfg.rectangles.push_back({0,0,.3,.25});auto s=std::make_shared<const Snapshot>(80,.2,-8,std::vector<int8_t>(6400,0),V3(0,0,1),0,cfg,std::vector<Camera>{c});
 auto ref=s->predict({0,0,0,.2},7);WorkerPool workers(4);std::vector<std::future<std::vector<Visibility>>> jobs;
 for(int i=0;i<24;i++)jobs.push_back(workers.submit([s]{return std::vector<Visibility>{s->predict({0,0,0,.2},7)};}));
 for(auto& j:jobs){auto v=j.get().front();auto merged=merge_visibility({},{{{1,2}},{{1,2},{3,4}}},{{{3,4},{5,6}}},{.4,.8});assert(merged.weights.size()==2&&merged.weights[0][2]==.8&&merged.unknown.size()==1);assert(v.known==ref.known&&v.unknown==ref.unknown);}std::cout<<"immutable snapshot / 24 jobs / 4 workers: PASS\n";
}
