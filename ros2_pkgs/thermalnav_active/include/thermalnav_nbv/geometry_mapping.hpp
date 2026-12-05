#pragma once
#include <array>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cstddef>
namespace thermalnav {
std::vector<int32_t> expand_regions(std::vector<int32_t> labels,const std::vector<uint8_t>& free,int rows,int cols);
using MapCell=std::array<int,2>;
using MapVoxel=std::array<int,3>;
struct MapHash {
 template<std::size_t N> std::size_t operator()(const std::array<int,N>& value)const noexcept {
  std::size_t h=0;for(int v:value)h^=std::hash<int>{}(v)+0x9e3779b9+(h<<6)+(h>>2);return h;
 }
};
struct GeometryState {
 int size;double resolution,origin,height;
 std::vector<float> log;
 std::vector<uint8_t> clearance,support;
 std::unordered_map<MapVoxel,double,MapHash> voxels;
};
struct GeometryResult {GeometryState state;std::size_t rays=0,hits=0,ray_cells=0,free_voxels=0;};
GeometryResult trace_geometry(GeometryState state,MapCell start,std::array<double,2> sensor,double sensor_height,bool ground_ready,
 const std::vector<MapCell>& ends,const std::vector<std::array<double,2>>& deltas,const std::vector<double>& heights,
 const std::vector<uint8_t>& flags,const std::vector<int>& hit_bins);
}
