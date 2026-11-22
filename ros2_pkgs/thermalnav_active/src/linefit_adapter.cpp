#include "ground_segmentation/ground_segmentation.h"
#include <cstdint>
#include <exception>
struct LineFitConfig {
  double sensor_height,max_range,max_dist_to_line,max_slope,max_fit_error;
  double max_start_height,long_threshold,max_long_height,line_search_angle;
  int32_t n_bins,n_segments;
};
extern "C" __attribute__((visibility("default")))
int thermalnav_linefit(const float *xyz,int32_t n,const LineFitConfig *cfg,int32_t *labels) {
  if(!xyz||!cfg||!labels||n<3||cfg->sensor_height<=0||cfg->n_bins<3||cfg->n_segments<3)return -1;
  try {
    GroundSegmentationParams p;p.visualize=false;p.n_threads=1;
    p.sensor_height=cfg->sensor_height;p.r_max_square=cfg->max_range*cfg->max_range;
    p.n_bins=cfg->n_bins;p.n_segments=cfg->n_segments;p.max_dist_to_line=cfg->max_dist_to_line;
    p.min_slope=0.;p.max_slope=cfg->max_slope;p.max_error_square=cfg->max_fit_error*cfg->max_fit_error;
    p.max_start_height=cfg->max_start_height;p.long_threshold=cfg->long_threshold;
    p.max_long_height=cfg->max_long_height;p.line_search_angle=cfg->line_search_angle;
    PointCloud cloud;cloud.resize(n);
    for(int i=0;i<n;i++){cloud[i].x=xyz[3*i];cloud[i].y=xyz[3*i+1];cloud[i].z=xyz[3*i+2];}
    GroundSegmentation segmenter(p);std::vector<int> result;segmenter.segment(cloud,&result);
    for(int i=0;i<n;i++)labels[i]=result[i];return 0;
  } catch(const std::exception&){return -2;}
}
