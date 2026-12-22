// tools/hdf5_io.hpp
// ANN-Benchmarks HDF5 dataset reader.
// Format: each file has datasets:
//   "train"     float32 [N, D]    — training vectors
//   "test"      float32 [nq, D]   — query vectors
//   "neighbors" int32   [nq, k]   — ground-truth nearest neighbor IDs (0-based)
//   "distances" float32 [nq, k]   — ground-truth distances
#pragma once
#include <hdf5.h>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

struct H5FloatDataset {
    std::vector<float> data;
    int n_rows = 0;
    int n_cols = 0;

    const float* row(int i) const { return data.data() + (size_t)i * n_cols; }
};

struct H5IntDataset {
    std::vector<int32_t> data;
    int n_rows = 0;
    int n_cols = 0;

    const int32_t* row(int i) const { return data.data() + (size_t)i * n_cols; }
};

inline H5FloatDataset h5_read_float(const std::string& path, const std::string& dset_name) {
    hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) throw std::runtime_error("h5_read_float: cannot open " + path);
    hid_t dset = H5Dopen2(file, dset_name.c_str(), H5P_DEFAULT);
    if (dset < 0) {
        H5Fclose(file);
        throw std::runtime_error("h5_read_float: dataset not found: " + dset_name + " in " + path);
    }
    hid_t space = H5Dget_space(dset);
    if (space < 0) {
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_float: H5Dget_space failed for " + dset_name);
    }
    const int ndims = H5Sget_simple_extent_ndims(space);
    if (ndims < 1 || ndims > 2) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_float: unsupported rank for " + dset_name);
    }
    hsize_t dims[2] = {0, 0};
    if (H5Sget_simple_extent_dims(space, dims, nullptr) != ndims || dims[0] > static_cast<hsize_t>(INT_MAX) ||
        (ndims > 1 && dims[1] > static_cast<hsize_t>(INT_MAX))) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_float: invalid dimensions for " + dset_name);
    }
    H5FloatDataset r;
    r.n_rows = static_cast<int>(dims[0]);
    r.n_cols = (ndims > 1) ? static_cast<int>(dims[1]) : 1;
    if (r.n_cols > 0 && static_cast<size_t>(r.n_rows) > r.data.max_size() / static_cast<size_t>(r.n_cols)) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_float: dataset too large for " + dset_name);
    }
    r.data.resize(static_cast<size_t>(r.n_rows) * static_cast<size_t>(r.n_cols));
    if (H5Dread(dset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, r.data.data()) < 0) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_float: H5Dread failed for " + dset_name);
    }
    H5Sclose(space);
    H5Dclose(dset);
    H5Fclose(file);
    return r;
}

inline H5IntDataset h5_read_int(const std::string& path, const std::string& dset_name) {
    hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0) throw std::runtime_error("h5_read_int: cannot open " + path);
    hid_t dset = H5Dopen2(file, dset_name.c_str(), H5P_DEFAULT);
    if (dset < 0) {
        H5Fclose(file);
        throw std::runtime_error("h5_read_int: dataset not found: " + dset_name + " in " + path);
    }
    hid_t space = H5Dget_space(dset);
    if (space < 0) {
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_int: H5Dget_space failed for " + dset_name);
    }
    const int ndims = H5Sget_simple_extent_ndims(space);
    if (ndims < 1 || ndims > 2) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_int: unsupported rank for " + dset_name);
    }
    hsize_t dims[2] = {0, 0};
    if (H5Sget_simple_extent_dims(space, dims, nullptr) != ndims || dims[0] > static_cast<hsize_t>(INT_MAX) ||
        (ndims > 1 && dims[1] > static_cast<hsize_t>(INT_MAX))) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_int: invalid dimensions for " + dset_name);
    }
    H5IntDataset r;
    r.n_rows = static_cast<int>(dims[0]);
    r.n_cols = (ndims > 1) ? static_cast<int>(dims[1]) : 1;
    if (r.n_cols > 0 && static_cast<size_t>(r.n_rows) > r.data.max_size() / static_cast<size_t>(r.n_cols)) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_int: dataset too large for " + dset_name);
    }
    r.data.resize(static_cast<size_t>(r.n_rows) * static_cast<size_t>(r.n_cols));
    if (H5Dread(dset, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, r.data.data()) < 0) {
        H5Sclose(space);
        H5Dclose(dset);
        H5Fclose(file);
        throw std::runtime_error("h5_read_int: H5Dread failed for " + dset_name);
    }
    H5Sclose(space);
    H5Dclose(dset);
    H5Fclose(file);
    return r;
}

/// Compute recall@k.
/// results[qi] = list of predicted IDs (0-based), length >= k.
/// gt has shape [nq][gt_k], storing ground-truth IDs.
inline double compute_recall_k(const H5IntDataset& gt, const std::vector<std::vector<int>>& results, int k) {
    const int nq = gt.n_rows;
    const int gt_k = gt.n_cols;
    double total = 0.0;
    for (int qi = 0; qi < nq; ++qi) {
        int found = 0;
        const int res_k = (int)results[qi].size();
        for (int i = 0; i < k && i < res_k; ++i) {
            int pred = results[qi][i];
            for (int j = 0; j < std::min(k, gt_k); ++j) {
                if (gt.data[(size_t)qi * gt_k + j] == pred) {
                    ++found;
                    break;
                }
            }
        }
        total += (double)found / k;
    }
    return total / nq;
}

/// ann-benchmarks distance (ann_benchmarks/distance.py): euclidean = L2 (not squared),
/// angular = scipy "cosine" = 1 - a.b / (|a||b|). Inputs fp32, accumulated in double
/// (scipy pdist also accumulates in double).
inline double annb_distance(const float* a, const float* b, int D, bool angular) {
    double dot = 0.0, na = 0.0, nb = 0.0, l2 = 0.0;
    for (int i = 0; i < D; ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        const double df = x - y;
        l2 += df * df;
    }
    if (!angular) return std::sqrt(l2);
    const double den = std::sqrt(na) * std::sqrt(nb);
    return den > 0.0 ? 1.0 - dot / den : 1.0;
}

/// ann-benchmarks recall@k (plotting/metrics.py get_recall_values + knn_threshold):
/// a returned id counts if its true distance to the query is <= gt_dist[k-1] + epsilon.
/// Only the first k results are considered; fewer than k results just lowers the count.
/// `gt_dist` is the HDF5 "distances" dataset [nq, gt_k]; `train`/`test` are the HDF5 vectors.
inline double compute_recall_annb(const H5FloatDataset& train, const H5FloatDataset& test,
                                  const H5FloatDataset& gt_dist, const std::vector<std::vector<int>>& results, int k,
                                  bool angular, double epsilon = 1e-3) {
    const int nq = gt_dist.n_rows;
    if (nq <= 0 || k <= 0 || gt_dist.n_cols <= 0 || train.n_cols != test.n_cols || test.n_rows < nq ||
        static_cast<int>(results.size()) < nq)
        return 0.0;
    const int gt_col = std::min(k, gt_dist.n_cols) - 1;
    double total = 0.0;
    for (int qi = 0; qi < nq; ++qi) {
        const double thr = (double)gt_dist.data[(size_t)qi * gt_dist.n_cols + gt_col] + epsilon;
        int found = 0;
        const int res_k = std::min(k, (int)results[qi].size());
        for (int i = 0; i < res_k; ++i) {
            const int id = results[qi][i];
            if (id < 0 || id >= train.n_rows) continue;
            if (annb_distance(test.row(qi), train.row(id), train.n_cols, angular) <= thr) ++found;
        }
        total += (double)found / k;
    }
    return total / nq;
}

/// Dataset metric for compute_recall_annb: true if angular. ann-benchmarks stores it as the root
/// attribute "distance" ("angular"/"euclidean"); falls back to "metric", then to the file name,
/// then to euclidean.
inline bool h5_is_angular(const std::string& path) {
    std::string m;
    hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file >= 0) {
        for (const char* name : {"distance", "metric"}) {
            if (!m.empty() || H5Aexists(file, name) <= 0) continue;
            hid_t attr = H5Aopen(file, name, H5P_DEFAULT);
            hid_t type = H5Aget_type(attr);
            if (H5Tget_class(type) == H5T_STRING) {
                if (H5Tis_variable_str(type) > 0) {
                    char* p = nullptr;
                    if (H5Aread(attr, type, &p) >= 0 && p) {
                        m = p;
                        H5free_memory(p);
                    }
                } else {
                    std::vector<char> buf(H5Tget_size(type) + 1, '\0');
                    if (H5Aread(attr, type, buf.data()) >= 0) m = buf.data();
                }
            }
            H5Tclose(type);
            H5Aclose(attr);
        }
        H5Fclose(file);
    }
    if (m.empty()) m = path;
    return m.find("angular") != std::string::npos || m.find("cosine") != std::string::npos;
}
