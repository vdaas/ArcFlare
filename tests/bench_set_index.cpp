// bench_set_index: SetIndex recall/QPS on an ann-benchmarks sparse Jaccard HDF5 file
// (kosarak-jaccard / movielens10m-jaccard: flat "train"/"test" + "size_train"/"size_test").
// recall_annb = ann-benchmarks knn recall: result distance <= kth GT distance + 1e-3 (ADDITIVE,
// plotting/metrics.py knn_threshold). --contend=N follows cmd/sub_bench.hpp: the measured thread
// is pinned to the first allowed core, N pinned background threads run the same queries.
#include "arcflare/SetIndex.hpp"
#include "hdf5_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>

using namespace ArcFlare;

template <class T>
static std::vector<T> readFlat(const std::string& path, const char* name, hid_t mem) {
    hid_t f = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) throw std::runtime_error("cannot open " + path);
    hid_t d = H5Dopen2(f, name, H5P_DEFAULT);
    if (d < 0) throw std::runtime_error(std::string("missing dataset ") + name);
    hid_t sp = H5Dget_space(d);
    hsize_t dims[1] = {0};
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    std::vector<T> v(dims[0]);
    if (H5Dread(d, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) < 0) throw std::runtime_error("H5Dread failed");
    H5Sclose(sp); H5Dclose(d); H5Fclose(f);
    return v;
}

struct Csr {
    std::vector<uint64_t> off{0};
    std::vector<uint32_t> items;
    uint32_t n() const { return (uint32_t)off.size() - 1; }
    const uint32_t* row(uint32_t i) const { return items.data() + off[i]; }
    uint32_t len(uint32_t i) const { return (uint32_t)(off[i + 1] - off[i]); }
};

static Csr loadSparse(const std::string& path, const char* data, const char* sizes) {
    Csr c;
    c.items = readFlat<uint32_t>(path, data, H5T_NATIVE_UINT32);
    auto sz = readFlat<int32_t>(path, sizes, H5T_NATIVE_INT32);
    for (int32_t s : sz) c.off.push_back(c.off.back() + (uint64_t)s);
    if (c.off.back() != c.items.size()) throw std::runtime_error("size_* does not sum to flat length");
    return c;
}

static std::string getArg(int argc, char** argv, const char* key, const char* def) {
    const std::string k = std::string("--") + key + "=";
    for (int i = 2; i < argc; ++i)
        if (std::string(argv[i]).rfind(k, 0) == 0) return std::string(argv[i]).substr(k.size());
    return def;
}

static std::vector<uint32_t> csvU32(const std::string& s) {
    std::vector<uint32_t> v;
    size_t p = 0;
    while (p <= s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) v.push_back((uint32_t)std::stoul(s.substr(p, q - p)));
        p = q + 1;
    }
    return v;
}

static void pinTo(int core) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(core, &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs) != 0) std::fprintf(stderr, "[warn] pin to core %d failed\n", core);
}
static double nowUs() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: %s <sparse-jaccard.hdf5> [--R=48 --nnk=64 --alpha=1.2 --sig=0 --landmark=64 --nt=8\n"
                     "       --k=10 --ef=16,32,64 --rerank=0 --nentry=0 --contend=0 --threads=1 --min_s=5 --cache=DIR --seed=42]\n",
                     argv[0]);
        return 1;
    }
    try {
        const std::string path = argv[1];
        SetIndexParams P;
        P.R = (uint32_t)std::stoul(getArg(argc, argv, "R", "48"));
        P.nn_k = (uint32_t)std::stoul(getArg(argc, argv, "nnk", "64"));
        P.alpha = std::stof(getArg(argc, argv, "alpha", "1.2"));
        P.sig_bits = (uint32_t)std::stoul(getArg(argc, argv, "sig", "0"));
        P.n_landmark = (uint32_t)std::stoul(getArg(argc, argv, "landmark", "64"));
        P.seed = std::stoull(getArg(argc, argv, "seed", "42"));
        const int nt = std::stoi(getArg(argc, argv, "nt", "8"));
        const uint32_t k = (uint32_t)std::stoul(getArg(argc, argv, "k", "10"));
        const auto efs = csvU32(getArg(argc, argv, "ef", "16,32,64,128"));
        const uint32_t rerank = (uint32_t)std::stoul(getArg(argc, argv, "rerank", "0"));
        const uint32_t nentry = (uint32_t)std::stoul(getArg(argc, argv, "nentry", "0"));
        const int contend = std::stoi(getArg(argc, argv, "contend", "0"));
        const int threads = std::stoi(getArg(argc, argv, "threads", "1"));
        const double min_s = std::stod(getArg(argc, argv, "min_s", "5"));
        const std::string cache = getArg(argc, argv, "cache", "");

        Csr train = loadSparse(path, "train", "size_train");
        Csr test = loadSparse(path, "test", "size_test");
        H5FloatDataset gtd = h5_read_float(path, "distances");
        const uint32_t nq = test.n();
        if ((uint32_t)gtd.n_rows != nq || (uint32_t)gtd.n_cols < k) throw std::runtime_error("distances shape mismatch");
        std::fprintf(stderr, "[data] n=%u nnz=%zu nq=%u kernel=%s\n", train.n(), train.items.size(), nq, setKernelName());

        char tag[256];
        std::snprintf(tag, sizeof tag, "setidx-n%u-nnz%zu-R%u-nnk%u-a%.2f-sig%u-lm%u-seed%llu", train.n(), train.items.size(),
                      P.R, P.nn_k, P.alpha, P.sig_bits, P.n_landmark, (unsigned long long)P.seed);
        SetIndex idx(P);
        const std::string dir = cache.empty() ? "" : (std::filesystem::path(cache) / tag).string();
        if (!dir.empty() && std::filesystem::exists(std::filesystem::path(dir) / "setindex.bin")) {
            const double t0 = nowUs();
            idx.load(dir);
            std::fprintf(stderr, "[load] %s (%.2fs)\n", dir.c_str(), (nowUs() - t0) / 1e6);
        } else {
            const double t0 = nowUs();
            idx.build(train.off.data(), train.items.data(), train.n(), nt);
            std::fprintf(stderr, "[build] %s %.2fs nt=%d\n", tag, (nowUs() - t0) / 1e6, nt);
            if (!dir.empty()) idx.save(dir);
        }

        std::vector<int> cores;
        {
            cpu_set_t a;
            CPU_ZERO(&a);
            sched_getaffinity(0, sizeof a, &a);
            for (int c = 0; c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &a)) cores.push_back(c);
        }
        if (contend < 0 || (int)cores.size() < contend + 1) {
            std::fprintf(stderr, "[error] --contend=%d needs %d allowed cores, have %zu\n", contend, contend + 1, cores.size());
            return 1;
        }

        for (uint32_t ef : efs) {
            SetSearchParams sp;
            sp.ef = ef; sp.rerank = rerank; sp.n_entry = nentry;
            if (threads > 1 && contend == 0) {
                std::vector<uint32_t> all_ids((size_t)nq * k);
                std::vector<float> all_ds((size_t)nq * k);
                idx.searchBatch(test.off.data(), test.items.data(), nq, k, sp, threads, all_ids.data(), all_ds.data());
                double hit = 0;
                size_t done = 0;
                const double t_start = nowUs();
                for (int pass = 0; pass == 0 || (nowUs() - t_start) / 1e6 < min_s; ++pass) {
                    idx.searchBatch(test.off.data(), test.items.data(), nq, k, sp, threads, all_ids.data(), all_ds.data());
                    if (pass == 0) {
                        for (uint32_t q = 0; q < nq; ++q) {
                            const float thr = gtd.row((int)q)[k - 1] + 1e-3f;
                            for (uint32_t i = 0; i < k; ++i)
                                if (all_ids[(size_t)q * k + i] != UINT32_MAX && all_ds[(size_t)q * k + i] <= thr) ++hit;
                        }
                    }
                    done += nq;
                }
                const double el = (nowUs() - t_start) / 1e6;
                std::printf("RESULT ef=%u rerank=%u sig=%u R=%u nnk=%u alpha=%.2f recall_annb=%.4f qps=%.1f p50_us=0.0 p99_us=0.0 "
                            "contend=0 threads=%d kernel=%s queries=%zu\n",
                            ef, rerank, P.sig_bits, P.R, P.nn_k, P.alpha, hit / ((double)nq * k), done / el,
                            threads, setKernelName(), done);
                std::fflush(stdout);
                continue;
            }
            std::atomic<bool> stop{false};
            std::vector<std::thread> bg;
            for (int b = 0; b < contend; ++b)
                bg.emplace_back([&, b] {
                    pinTo(cores[1 + b]);
                    std::vector<uint32_t> ids(k);
                    std::vector<float> ds(k);
                    for (size_t i = (size_t)b * nq / std::max(contend, 1); !stop.load(std::memory_order_relaxed); ++i) {
                        const uint32_t q = (uint32_t)(i % nq);
                        idx.search(test.row(q), test.len(q), k, sp, ids.data(), ds.data());
                    }
                });
            if (contend) std::this_thread::sleep_for(std::chrono::milliseconds(500));
            pinTo(cores[0]);

            std::vector<uint32_t> ids(k);
            std::vector<float> ds(k);
            for (uint32_t q = 0; q < nq; ++q) idx.search(test.row(q), test.len(q), k, sp, ids.data(), ds.data());  // warmup
            std::vector<double> lat;
            lat.reserve(nq * 8);
            double hit = 0;
            size_t done = 0;
            const double t_start = nowUs();
            for (int pass = 0; pass == 0 || (nowUs() - t_start) / 1e6 < min_s; ++pass)
                for (uint32_t q = 0; q < nq; ++q) {
                    const double t0 = nowUs();
                    const uint32_t g = idx.search(test.row(q), test.len(q), k, sp, ids.data(), ds.data());
                    lat.push_back(nowUs() - t0);
                    if (pass == 0) {
                        const float thr = gtd.row((int)q)[k - 1] + 1e-3f;
                        for (uint32_t i = 0; i < g; ++i) hit += ds[i] <= thr;
                    }
                    ++done;
                }
            const double el = (nowUs() - t_start) / 1e6;
            stop.store(true);
            for (auto& t : bg) t.join();
            std::sort(lat.begin(), lat.end());
            std::printf("RESULT ef=%u rerank=%u sig=%u R=%u nnk=%u alpha=%.2f recall_annb=%.4f qps=%.1f p50_us=%.1f p99_us=%.1f "
                        "contend=%d kernel=%s queries=%zu\n",
                        ef, rerank, P.sig_bits, P.R, P.nn_k, P.alpha, hit / ((double)nq * k), done / el, lat[lat.size() / 2],
                        lat[(size_t)(lat.size() * 0.99)], contend, setKernelName(), done);
            std::fflush(stdout);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[error] %s\n", e.what());
        return 1;
    }
    return 0;
}
