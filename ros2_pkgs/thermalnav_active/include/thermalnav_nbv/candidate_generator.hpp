#pragma once
#include "thermalnav_nbv/core.hpp"
namespace thermalnav {
struct Position {Cell cell;int cluster=-1;};
struct CandidateOptions{int max_clusters,max_positions,positions_per_cluster;double approach,separation;bool hierarchical,turn_start;Cell active;};
struct CandidateResult{std::vector<Position> positions;int reachable_frontiers=0;};
CandidateResult generate_positions(const Snapshot&,Cell,const std::vector<uint8_t>&,const std::vector<uint8_t>&,const std::vector<uint8_t>&,const std::vector<std::vector<Cell>>&,const CandidateOptions&);
}
