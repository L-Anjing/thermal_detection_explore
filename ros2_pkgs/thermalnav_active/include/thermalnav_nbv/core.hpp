#pragma once
#include <Eigen/Core>
#include <vector>
#include <array>
#include <memory>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <future>
namespace thermalnav {
using V2=Eigen::Vector2d;using V3=Eigen::Vector3d;using M3=Eigen::Matrix3d;using Cell=std::array<int,2>;
struct Camera { V3 offset;M3 rotation,K;int width,height;};
struct Visibility {std::vector<Cell> known,unknown;};
struct WeightedVisibility {std::vector<std::array<double,3>> weights;std::vector<Cell> known,unknown;};
WeightedVisibility merge_visibility(const std::vector<std::array<double,3>>&,const std::vector<std::vector<Cell>>&,const std::vector<std::vector<Cell>>&,const std::vector<double>&);
std::array<double,4> next_gain(const std::vector<std::array<double,3>>&,const std::vector<std::array<double,3>>&,const std::vector<Cell>&,const std::vector<Cell>&,const std::vector<double>&,const std::vector<uint8_t>&,int,double,double,double,double);
struct VisibilityConfig {bool enabled=true,all_bands=true;double min_range=.5,range=7.,body_extent=.6;std::vector<double> bands{.4,.9,1.4};std::vector<std::array<double,4>> rectangles;};
struct Snapshot {
 int size;double resolution,origin,ground_offset;V3 normal;VisibilityConfig config;std::vector<Camera> cameras;std::vector<int8_t> occupancy;std::vector<uint8_t> boundary;
 Snapshot(int n,double r,double o,std::vector<int8_t> cells,V3 normal_,double offset,VisibilityConfig cfg,std::vector<Camera> cams);
 bool inside(Cell c) const;Cell cell(V2 p)const;double ground(V2 p)const;V2 world(Cell c)const;
 Visibility predict(std::array<double,4> pose,double range)const;
 bool free_ray(V2 origin,Cell end,V2 endpoint)const;
};
class WorkerPool {
 std::mutex mutex_;std::condition_variable cv_;bool stopped_=false;std::queue<std::function<void()>> jobs_;std::vector<std::thread> threads_;
 public: explicit WorkerPool(int count);~WorkerPool();WorkerPool(const WorkerPool&)=delete;
 std::future<std::vector<Visibility>> submit(std::function<std::vector<Visibility>()> job);
};
std::vector<std::array<double,2>> smooth_path(const std::vector<std::array<double,2>>&,const std::vector<uint8_t>&,int,double,double,double,double);
bool line_safe(Cell a,Cell b,const std::vector<uint8_t>& safe,int n);
std::vector<Cell> astar(Cell start,Cell goal,const std::vector<uint8_t>& safe,int n);
}
