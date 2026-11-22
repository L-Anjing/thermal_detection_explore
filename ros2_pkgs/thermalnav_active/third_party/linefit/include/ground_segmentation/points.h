#pragma once
#include <cmath>
#include <limits>
#include <memory>
#include <vector>
#include <Eigen/Dense>
namespace linefit_native {
struct PointXYZ {float x=0,y=0,z=0;};
template<class T> struct PointCloud:public std::vector<T> {
 using Ptr=std::shared_ptr<PointCloud<T>>;
 using ConstPtr=std::shared_ptr<const PointCloud<T>>;
};
}
