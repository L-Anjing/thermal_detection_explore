// Sparse CPU occupancy blocks and thermal attributes. No simulator interfaces.
#include "thermalnav_nbv/core.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <unordered_map>
#include <unordered_set>
namespace py = pybind11;
using namespace pybind11::literals;
using P = Eigen::Vector3d;
using Key = std::array<int, 3>;
struct Hash {
  size_t operator()(const Key &k) const {
    size_t h = 0;
    for (auto x : k)
      h ^= std::hash<int>{}(x) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
struct Cell {
  float lo = 0, mean = 0, m2 = 0, weight = 0;
  uint32_t count = 0, nthermal = 0;
  double stamp = -1, tstamp = -1;
};
struct Block {
  std::array<Cell, 512> cells;
};
struct Trace {
  double log_t = 0;
  bool occupied = false, unknown = false;
  int steps = 0;
};
class World3D {
  double res, hit, miss, lo_min, lo_max;
  int workers;
  mutable thermalnav::WorkerPool pool;
  std::unordered_map<Key, std::unique_ptr<Block>, Hash> blocks;
  std::unordered_set<Key, Hash> changed;
  size_t observed = 0;
  uint64_t version = 0;
  double scan_stamp = -1;
  static int div8(int x) { return x >= 0 ? x / 8 : (x - 7) / 8; }
  const Cell *find(Key k) const {
    Key b{div8(k[0]), div8(k[1]), div8(k[2])};
    auto it = blocks.find(b);
    if (it == blocks.end())
      return nullptr;
    int i = (k[0] - b[0] * 8) + 8 * (k[1] - b[1] * 8) + 64 * (k[2] - b[2] * 8);
    const auto &c = it->second->cells[i];
    return c.count ? &c : nullptr;
  }
  Cell &cell(Key k) {
    Key b{div8(k[0]), div8(k[1]), div8(k[2])};
    auto &p = blocks[b];
    if (!p)
      p = std::make_unique<Block>();
    return p->cells[(k[0] - b[0] * 8) + 8 * (k[1] - b[1] * 8) +
                    64 * (k[2] - b[2] * 8)];
  }
  std::vector<Key> ray(P a, P b) const {
    Key k = key(a), end = key(b);
    std::vector<Key> out;
    P delta = b - a;
    double next[3], step[3];
    int sign[3];
    for (int j = 0; j < 3; j++) {
      sign[j] = delta[j] > 0 ? 1 : delta[j] < 0 ? -1 : 0;
      step[j] = sign[j] ? res / std::abs(delta[j]) : INFINITY;
      next[j] =
          sign[j] ? ((k[j] + (sign[j] > 0)) * res - a[j]) / delta[j] : INFINITY;
    }
    size_t limit = std::abs(end[0] - k[0]) + std::abs(end[1] - k[1]) +
                   std::abs(end[2] - k[2]) + 4;
    for (size_t i = 0; i < limit; i++) {
      out.push_back(k);
      if (k == end)
        break;
      double t = std::min({next[0], next[1], next[2]});
      for (int j = 0; j < 3; j++)
        if (next[j] <= t + 1e-12) {
          k[j] += sign[j];
          next[j] += step[j];
        }
    }
    return out;
  }
  Trace trace_impl(P a, P b) const {
    Trace t;
    auto keys = ray(a, b);
    // Only the actual optical-origin cell and exact target-surface endpoint
    // cell are open. No radius around a hypothesis is exempted from occlusion.
    for (size_t i = 1; i + 1 < keys.size(); i++) {
      const Cell *c = find(keys[i]);
      t.steps++;
      double p = c ? 1 / (1 + std::exp(-c->lo)) : .5;
      t.log_t += std::log1p(-std::min(1. - 1e-12, p));
      if (!c || (p > .35 && p < .65))
        t.unknown = true;
      if (c && p >= .65)
        t.occupied = true;
    }
    return t;
  }

public:
  World3D(double resolution = .1, int threads = 4, double hit_log = .85,
          double miss_log = -.4, double clamp_min = -4., double clamp_max = 4.)
      : res(resolution), hit(hit_log), miss(miss_log), lo_min(clamp_min),
        lo_max(clamp_max), workers(threads), pool(threads) {
    if (!std::isfinite(res) || res <= 0 || threads < 1 || hit <= 0 ||
        miss >= 0 || lo_min >= 0 || lo_max <= 0)
      throw std::invalid_argument("3D occupancy configuration");
  }
  Key key(P p) const {
    Key k;
    for (int j = 0; j < 3; j++) {
      if (!std::isfinite(p[j]) || std::abs(p[j] / res) > 1e8)
        throw std::invalid_argument("3D coordinate");
      k[j] = int(std::floor(p[j] / res));
    }
    return k;
  }
  py::dict integrate(
      py::array_t<double, py::array::c_style | py::array::forcecast> points,
      P origin, double stamp, double min_range, double max_range) {
    if (points.ndim() != 2 || points.shape(1) != 3 || !origin.allFinite() ||
        !std::isfinite(stamp) || min_range < 0 || max_range <= min_range)
      throw std::invalid_argument("3D scan input");
    if (stamp <= scan_stamp)
      return py::dict("accepted"_a = false,
                      "reason"_a = "non-increasing scan stamp");
    auto a = points.unchecked<2>();
    std::unordered_set<Key, Hash> hits, free;
    size_t valid = 0;
    {
      py::gil_scoped_release release;
      for (ssize_t i = 0; i < a.shape(0); i++) {
        P p(a(i, 0), a(i, 1), a(i, 2));
        double d = (p - origin).norm();
        if (!p.allFinite() || !std::isfinite(d) || d < min_range)
          continue;
        bool is_hit = d < max_range - 1e-6;
        P end = is_hit ? p : origin + (p - origin) * (max_range / d);
        auto cells = ray(origin, end);
        valid++;
        for (size_t j = 1; j < cells.size(); j++)
          if (j + 1 < cells.size() || !is_hit)
            free.insert(cells[j]);
        if (is_hit)
          hits.insert(key(end));
      }
      auto update = [&](Key k, double value) {
        Cell &c = cell(k);
        if (!c.count)
          observed++;
        c.lo = std::clamp(double(c.lo) + value, lo_min, lo_max);
        c.count++;
        c.stamp = stamp;
        if (c.lo < 0) {
          c.mean = c.m2 = c.weight = 0;
          c.nthermal = 0;
          c.tstamp = -1;
        }
        changed.insert(k);
      };
      for (auto k : free)
        if (!hits.count(k))
          update(k, miss);
      for (auto k : hits)
        update(k, hit);
      scan_stamp = stamp;
      version++;
    }
    return py::dict("accepted"_a = true, "rays"_a = valid,
                    "hit_voxels"_a = hits.size(), "free_voxels"_a = free.size(),
                    "version"_a = version);
  }
  py::array_t<double>
  values(py::array_t<double, py::array::c_style | py::array::forcecast> points)
      const {
    if (points.ndim() != 2 || points.shape(1) != 3)
      throw std::invalid_argument("point dimensions");
    auto a = points.unchecked<2>();
    py::array_t<double> out({points.shape(0), ssize_t(7)});
    auto v = out.mutable_unchecked<2>();
    for (ssize_t i = 0; i < a.shape(0); i++) {
      auto c = find(key(P(a(i, 0), a(i, 1), a(i, 2))));
      v(i, 0) = c ? 1 / (1 + std::exp(-c->lo)) : .5;
      v(i, 1) = c ? c->count : 0;
      v(i, 2) = c ? c->stamp : -1;
      v(i, 3) = c ? c->mean : 0;
      v(i, 4) = c && c->weight ? c->m2 / c->weight : 0;
      v(i, 5) = c ? c->weight : 0;
      v(i, 6) = c ? c->tstamp : -1;
    }
    return out;
  }
  py::dict trace(P origin, P end) const {
    key(origin);
    key(end);
    auto t = trace_impl(origin, end);
    return py::dict("visible"_a = !(t.occupied || t.unknown),
                    "occupied"_a = t.occupied, "unknown"_a = t.unknown,
                    "log_transmission"_a = t.log_t,
                    "transmission"_a = std::exp(t.log_t), "steps"_a = t.steps);
  }
  py::array_t<double> visibility(
      P origin, Eigen::Matrix3d rotation, Eigen::Matrix3d K, int width,
      int height,
      py::array_t<double, py::array::c_style | py::array::forcecast> hypotheses,
      int samples, bool probabilistic, double max_range) const {
    if (hypotheses.ndim() != 2 || hypotheses.shape(1) != 7 || samples < 1 ||
        width <= 0 || height <= 0 || !origin.allFinite() ||
        !std::isfinite(max_range) || max_range <= 0 || !rotation.allFinite() ||
        !K.allFinite() || K(0, 0) <= 0 || K(1, 1) <= 0)
      throw std::invalid_argument("3D visibility input");
    auto h = hypotheses.unchecked<2>();
    for (ssize_t i = 0; i < h.shape(0); i++) {
      for (int j = 0; j < 7; j++)
        if (!std::isfinite(h(i, j)))
          throw std::invalid_argument("finite hypothesis required");
      for (int j = 3; j < 6; j++)
        if (h(i, j) <= 0)
          throw std::invalid_argument(
              "positive hypothesis dimensions required");
    }
    py::array_t<double> out({hypotheses.shape(0), ssize_t(8)});
    auto v = out.mutable_unchecked<2>();
    auto work = [&](ssize_t i) {
      auto started = std::chrono::steady_clock::now();
      P center(h(i, 0), h(i, 1), h(i, 2)), size(h(i, 3), h(i, 4), h(i, 5));
      double yaw = h(i, 6), c = std::cos(yaw), s = std::sin(yaw);
      Eigen::Matrix3d R;
      R << c, -s, 0, s, c, 0, 0, 0, 1;
      P toward = R.transpose() * (origin - center);
      double total = 0, in = 0, vis = 0, occ = 0, unknown = 0;
      double u0 = INFINITY, u1 = -INFINITY, v0 = INFINITY, v1 = -INFINITY;
      double distance = (center - origin).norm();
      for (int axis = 0; axis < 3; axis++)
        for (int sign : {-1, 1}) {
          P normal = P::Zero();
          normal[axis] = sign;
          if (normal.dot(toward) <= 0)
            continue;
          int b = (axis + 1) % 3, d = (axis + 2) % 3;
          double weight = size[b] * size[d] / (samples * samples);
          for (int j = 0; j < samples; j++)
            for (int k = 0; k < samples; k++) {
              total += weight;
              P local = P::Zero();
              local[axis] = sign * size[axis] / 2;
              local[b] = ((j + .5) / samples - .5) * size[b];
              local[d] = ((k + .5) / samples - .5) * size[d];
              P point = center + R * local,
                opt = rotation.transpose() * (point - origin);
              if (opt.z() <= .05 || distance > max_range)
                continue;
              P uv = K * opt;
              double u = uv.x() / uv.z(), vv = uv.y() / uv.z();
              if (u < 0 || u >= width || vv < 0 || vv >= height)
                continue;
              in += weight;
              auto t = trace_impl(origin, point);
              vis += weight * (probabilistic ? std::exp(t.log_t)
                                             : !(t.occupied || t.unknown));
              occ += weight * t.occupied;
              unknown += weight * t.unknown;
            }
        }
      for (int j = 0; j < 8; j++) {
        P p = center + R * P((j & 1 ? .5 : -.5) * size.x(),
                             (j & 2 ? .5 : -.5) * size.y(),
                             (j & 4 ? .5 : -.5) * size.z());
        P opt = rotation.transpose() * (p - origin);
        if (opt.z() > .05) {
          P uv = K * opt;
          u0 = std::min(u0, uv.x() / uv.z());
          u1 = std::max(u1, uv.x() / uv.z());
          v0 = std::min(v0, uv.y() / uv.z());
          v1 = std::max(v1, uv.y() / uv.z());
        }
      }
      double area =
          std::isfinite(u0)
              ? std::max(0., std::min(double(width), u1) - std::max(0., u0)) *
                    std::max(0.,
                             std::min(double(height), v1) - std::max(0., v0))
              : 0;
      double angle = std::acos(
          std::clamp(std::abs(toward.x()) /
                         std::max(1e-9, std::hypot(toward.x(), toward.y())),
                     0., 1.));
      v(i, 0) = total ? in / total : 0;
      v(i, 1) = total ? vis / total : 0;
      v(i, 2) = total ? occ / total : 0;
      v(i, 3) = total ? unknown / total : 0;
      v(i, 4) = in ? area * vis / in : 0;
      v(i, 5) = distance;
      v(i, 6) = angle;
      v(i, 7) = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - started)
                    .count();
    };
    // One immutable map is queried concurrently; fusion never overlaps a query.
    {
      py::gil_scoped_release release;
      std::vector<std::future<std::vector<thermalnav::Visibility>>> jobs;
      int n = workers;
      for (int j = 0; j < n; j++)
        jobs.push_back(pool.submit([&, j, n] {
          for (ssize_t i = j; i < h.shape(0); i += n)
            work(i);
          return std::vector<thermalnav::Visibility>{};
        }));
      for (auto &f : jobs)
        f.get();
    }
    return out;
  }
  size_t
  fuse(py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<double, py::array::c_style | py::array::forcecast> values,
       double stamp) {
    if (!std::isfinite(stamp) || stamp < 0)
      throw std::invalid_argument("thermal timestamp");
    if (points.ndim() != 2 || points.shape(1) != 3 || values.ndim() != 1 ||
        values.shape(0) != points.shape(0))
      throw std::invalid_argument("thermal samples");
    auto p = points.unchecked<2>();
    auto a = values.unchecked<1>();
    size_t n = 0;
    for (ssize_t i = 0; i < p.shape(0); i++) {
      if (!std::isfinite(a(i)))
        continue;
      Key k = key(P(p(i, 0), p(i, 1), p(i, 2)));
      const Cell *old = find(k);
      if (!old || old->lo < std::log(.65 / .35) || stamp <= old->tstamp)
        continue;
      Cell &c = cell(k);
      double delta = a(i) - c.mean;
      c.weight += 1;
      c.mean += delta / c.weight;
      c.m2 += delta * (a(i) - c.mean);
      c.nthermal++;
      c.tstamp = stamp;
      changed.insert(k);
      n++;
    }
    if (n)
      version++;
    return n;
  }
  py::array_t<double> delta() {
    py::array_t<double> out({ssize_t(changed.size()), ssize_t(12)});
    auto a = out.mutable_unchecked<2>();
    ssize_t i = 0;
    for (auto k : changed) {
      auto c = find(k);
      for (int j = 0; j < 3; j++)
        a(i, j) = k[j];
      a(i, 3) = c->lo;
      a(i, 4) = c->count;
      a(i, 5) = c->stamp;
      a(i, 6) = c->mean;
      a(i, 7) = c->m2;
      a(i, 8) = c->weight;
      a(i, 9) = c->nthermal;
      a(i, 10) = c->tstamp;
      a(i, 11) = 0;
      i++;
    }
    changed.clear();
    return out;
  }
  void
  apply(py::array_t<double, py::array::c_style | py::array::forcecast> data,
        uint64_t revision) {
    if (data.ndim() != 2 || data.shape(1) != 12)
      throw std::invalid_argument("3D delta dimensions");
    auto a = data.unchecked<2>();
    for (ssize_t i = 0; i < a.shape(0); i++) {
      Key k{int(a(i, 0)), int(a(i, 1)), int(a(i, 2))};
      Cell &c = cell(k);
      if (!c.count)
        observed++;
      c.lo = a(i, 3);
      c.count = a(i, 4);
      c.stamp = a(i, 5);
      c.mean = a(i, 6);
      c.m2 = a(i, 7);
      c.weight = a(i, 8);
      c.nthermal = a(i, 9);
      c.tstamp = a(i, 10);
    }
    version = revision;
  }
  py::array_t<double> occupied(P origin, double range, int stride) const {
    if (stride < 1)
      throw std::invalid_argument("display stride");
    std::vector<std::array<double, 6>> rows;
    int index = 0;
    for (const auto &item : blocks)
      for (int i = 0; i < 512; i++) {
        const Cell &c = item.second->cells[i];
        if (!c.count || c.lo < std::log(.65 / .35))
          continue;
        P p = (P(item.first[0] * 8 + i % 8, item.first[1] * 8 + (i / 8) % 8,
                 item.first[2] * 8 + i / 64) +
               P::Constant(.5)) *
              res;
        if ((p - origin).norm() > range || index++ % stride)
          continue;
        rows.push_back({p.x(), p.y(), p.z(), c.mean, c.weight,
                        c.weight ? c.m2 / c.weight : 0});
      }
    py::array_t<double> out({ssize_t(rows.size()), ssize_t(6)});
    auto a = out.mutable_unchecked<2>();
    for (size_t i = 0; i < rows.size(); i++)
      for (int j = 0; j < 6; j++)
        a(i, j) = rows[i][j];
    return out;
  }
  py::dict stats() const {
    return py::dict("version"_a = version, "blocks"_a = blocks.size(),
                    "observed_voxels"_a = observed,
                    "allocated_bytes"_a = blocks.size() * sizeof(Block),
                    "resolution"_a = res, "scan_stamp"_a = scan_stamp,
                    "representation"_a = "cpu_sparse_blocks_8x8x8");
  }
};
PYBIND11_MODULE(_thermalnav_world3d, m) {
  py::class_<World3D>(m, "World3D")
      .def(py::init<double, int, double, double, double, double>(),
           py::arg("resolution") = .1, py::arg("threads") = 4,
           py::arg("hit_log") = .85, py::arg("miss_log") = -.4,
           py::arg("clamp_min") = -4., py::arg("clamp_max") = 4.)
      .def("integrate", &World3D::integrate)
      .def("values", &World3D::values)
      .def("trace", &World3D::trace)
      .def("visibility", &World3D::visibility)
      .def("fuse", &World3D::fuse)
      .def("delta", &World3D::delta)
      .def("apply", &World3D::apply)
      .def("occupied", &World3D::occupied)
      .def("stats", &World3D::stats);
}
