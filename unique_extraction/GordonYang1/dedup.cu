// dedup.cu
// Multi-GPU out-of-core unique extractor for 64-bit features.
// Algorithm: streaming hash partition (CPU) -> per-bucket GPU sort+unique -> append to final output.
// TTC = wall-clock from first input read to final write close.

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/system/cuda/execution_policy.h>
#include <sstream>
#include <iomanip>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include <cstring>

namespace fs = std::filesystem;

// ------------------------------ utils & args ------------------------------

struct Args {
    std::string input;
    std::string output;
    std::string tmp = "./shards";
    std::vector<int> gpu_ids{0};
    double mem_frac = 0.75;           // fraction of device mem allowed for data buffer
    double target_shard_gb = 30.0;    // desired per-shard upper bound (GB)
    uint32_t min_buckets = 4096;      // minimum number of shards (power-of-two will be used)
    size_t read_block_bytes = 512ull << 20; // 512MB streaming read block
    size_t shard_flush_bytes = 8ull << 20;  // 8MB per-bucket buffer flush
};

static void die(const std::string& m) {
    std::cerr << "Fatal: " << m << "\n";
    std::exit(1);
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t i=0, n=s.size();
    while (i<n) {
        size_t j = s.find(',', i);
        if (j==std::string::npos) j=n;
        out.emplace_back(s.substr(i, j-i));
        i = j+1;
    }
    return out;
}

static bool starts_with(const char* a, const char* b) {
    return std::strncmp(a, b, std::strlen(b))==0;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i=1;i<argc;i++) {
        if (starts_with(argv[i], "--input")) a.input = argv[++i];
        else if (starts_with(argv[i], "--output")) a.output = argv[++i];
        else if (starts_with(argv[i], "--tmp")) a.tmp = argv[++i];
        else if (starts_with(argv[i], "--gpus")) {
            a.gpu_ids.clear();
            for (auto& tok : split_csv(argv[++i])) a.gpu_ids.push_back(std::stoi(tok));
        } else if (starts_with(argv[i], "--mem-frac")) a.mem_frac = std::stod(argv[++i]);
        else if (starts_with(argv[i], "--target-shard-gb")) a.target_shard_gb = std::stod(argv[++i]);
        else if (starts_with(argv[i], "--min-buckets")) a.min_buckets = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (starts_with(argv[i], "--read-block-bytes")) a.read_block_bytes = std::stoull(argv[++i]);
        else if (starts_with(argv[i], "--shard-flush-bytes")) a.shard_flush_bytes = std::stoull(argv[++i]);
        else if (starts_with(argv[i], "-h") || starts_with(argv[i], "--help")) {
            std::cout <<
R"(Usage:
  ./dedup --input in.bin --output unique.bin [--tmp ./shards]
          [--gpus 0,1,2,3,4,5,6,7] [--mem-frac 0.75]
          [--target-shard-gb 30] [--min-buckets 4096]
          [--read-block-bytes 536870912] [--shard-flush-bytes 8388608]
)";
            std::exit(0);
        }
    }
    if (a.input.empty() || a.output.empty()) die("Missing --input/--output");
    return a;
}

// ------------------------------ hashing & bucketing ------------------------------

// splitmix64: fast 64-bit mixer
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static inline uint32_t next_pow2(uint32_t v) {
    if (v <= 1) return 1;
    --v; v|=v>>1; v|=v>>2; v|=v>>4; v|=v>>8; v|=v>>16;
    return v+1;
}

// ------------------------------ partitioner (CPU, streaming) ------------------------------

struct ShardPlan {
    uint32_t K;            // number of shards (power-of-two)
    uint32_t B;            // top bits used
    std::vector<fs::path> paths;
};

static ShardPlan plan_shards(const Args& a, uint64_t file_size_bytes, size_t dev_bytes, int G) {
    // Conservative shard sizing
    double usable_per_gpu = a.mem_frac * static_cast<double>(dev_bytes); // bytes
    double target = a.target_shard_gb * 1024.0 * 1024.0 * 1024.0;        // bytes
    double per_gpu_cap = std::min(usable_per_gpu/2.0, target);           // /2 guard for radix temp, etc.

    if (per_gpu_cap < (8ull<<30)) {
        std::cerr << "Warning: very small per-shard cap detected; consider raising mem_frac/target.\n";
    }

    double per_node_cap = per_gpu_cap * static_cast<double>(G);
    uint64_t K_need = (file_size_bytes==0) ? a.min_buckets :
                      static_cast<uint64_t>(std::ceil((double)file_size_bytes / per_node_cap));

    uint32_t K0 = next_pow2((uint32_t)std::max<uint64_t>(a.min_buckets, K_need));
    uint32_t B = 0; while ((1u<<B) < K0) ++B;

    ShardPlan sp;
    sp.K = K0;
    sp.B = B;
    sp.paths.resize(sp.K);
    fs::create_directories(a.tmp);
    for (uint32_t i=0;i<sp.K;i++) {
        static int decimal_width = [] (uint32_t K) {
            int w = 1; uint32_t t = (K ? K - 1 : 0);
            while (t >= 10) { t /= 10; ++w; }
            return w;
        }(sp.K);

        std::ostringstream oss;
        oss << "shard_" << std::setw(decimal_width) << std::setfill('0') << i << ".bin";
        sp.paths[i] = fs::path(a.tmp) / oss.str();

        // ensure empty
        std::ofstream ofs(sp.paths[i], std::ios::binary | std::ios::trunc);
    }

    std::cout << "Partitioning into K=" << sp.K << " shards (B=" << sp.B << " bits)\n";
    return sp;
}

static void partition_to_shards(const Args& a, const ShardPlan& sp,
                                std::atomic<uint64_t>& total_keys_out,
                                std::vector<uint64_t>& shard_counts_out)
{
    shard_counts_out.assign(sp.K, 0ull);

    std::ifstream ifs(a.input, std::ios::binary);
    if (!ifs) die("Cannot open input file");

    std::vector<char> buf(a.read_block_bytes);
    std::vector< std::vector<uint64_t> > shard_buffers(sp.K);
    for (auto& v : shard_buffers) v.reserve(a.shard_flush_bytes/8 + 1024);

    auto flush_bucket = [&](uint32_t b){
        auto& v = shard_buffers[b];
        if (v.empty()) return;
        std::ofstream ofs(sp.paths[b], std::ios::binary | std::ios::app);
        ofs.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(uint64_t));
        shard_counts_out[b] += v.size();
        v.clear();
    };

    uint64_t keys = 0;
    while (true) {
        ifs.read(buf.data(), buf.size());
        std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        if (got % 8 != 0) die("Input size not a multiple of 8 bytes");

        const uint64_t* p = reinterpret_cast<const uint64_t*>(buf.data());
        size_t n = static_cast<size_t>(got) / 8;

        for (size_t i=0;i<n;i++) {
            uint64_t k = p[i];
            uint64_t h = splitmix64(k);
            uint32_t b = static_cast<uint32_t>(h >> (64 - sp.B)); // top-B bits
            shard_buffers[b].push_back(k);
            if (shard_buffers[b].size()*sizeof(uint64_t) >= a.shard_flush_bytes) {
                flush_bucket(b);
            }
        }
        keys += n;
    }

    for (uint32_t b=0;b<sp.K;b++) flush_bucket(b);
    total_keys_out = keys;

    std::cout << "Partitioned " << keys << " keys into " << sp.K << " shards.\n";
}

// ------------------------------ per-shard GPU unique ------------------------------

struct ShardJob {
    uint32_t idx;
    fs::path path;
    uint64_t count; // number of uint64_t keys
};

struct SharedOutput {
    std::mutex mtx;
    std::ofstream ofs;
    SharedOutput(const fs::path& out): ofs(out, std::ios::binary | std::ios::trunc) {
        if (!ofs) die("Cannot open output file");
    }
    void append(const uint64_t* data, size_t n) {
        std::lock_guard<std::mutex> lk(mtx);
        ofs.write(reinterpret_cast<const char*>(data), n*sizeof(uint64_t));
    }
};

static void gpu_worker_loop(int dev_id,
                            std::atomic<size_t>& next_job,
                            const std::vector<ShardJob>& jobs,
                            SharedOutput& out)
{
    cudaSetDevice(dev_id);
    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    while (true) {
        size_t j = next_job.fetch_add(1);
        if (j >= jobs.size()) break;
        const auto& job = jobs[j];

        if (job.count == 0) continue;

        // Read shard into host memory (one shard fits by construction)
        std::vector<uint64_t> h(job.count);
        {
            std::ifstream ifs(job.path, std::ios::binary);
            if (!ifs) die("Cannot open shard: " + job.path.string());
            ifs.read(reinterpret_cast<char*>(h.data()), job.count*sizeof(uint64_t));
        }

        // Device alloc + copy
        uint64_t* d = nullptr;
        size_t bytes = job.count*sizeof(uint64_t);
        cudaMalloc(&d, bytes);
        cudaMemcpyAsync(d, h.data(), bytes, cudaMemcpyHostToDevice, stream);

        // Thrust sort+unique
        auto policy = thrust::cuda::par.on(stream);
        thrust::device_ptr<uint64_t> dp(d);
        thrust::sort(policy, dp, dp + job.count);
        auto new_end = thrust::unique(policy, dp, dp + job.count);
        size_t unique_n = static_cast<size_t>(new_end - dp);

        // Copy back uniques
        std::vector<uint64_t> h_u(unique_n);
        cudaMemcpyAsync(h_u.data(), d, unique_n*sizeof(uint64_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        // Append to final output
        out.append(h_u.data(), unique_n);

        // Cleanup + (optional) delete shard to free space
        cudaFree(d);
        fs::remove(job.path);

        std::cout << "[GPU " << dev_id << "] shard " << job.idx
                  << " in=" << job.count << " unique=" << unique_n << "\n";
    }

    cudaStreamDestroy(stream);
}

// ------------------------------ main ------------------------------

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    // TTC start
    auto t0 = std::chrono::steady_clock::now();

    // Device info
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) die("No CUDA devices");
    for (int id : args.gpu_ids) {
        if (id < 0 || id >= device_count) die("Invalid GPU id in --gpus");
    }

    size_t free0=0, total0=0;
    cudaSetDevice(args.gpu_ids.front());
    cudaMemGetInfo(&free0, &total0);

    // Input size
    uint64_t file_size = fs::file_size(args.input);
    if (file_size % 8 != 0) die("Input size is not multiple of 8 bytes (expect raw uint64_t)");
    // uint64_t n_total = file_size / 8;

    // Plan and create shards
    auto sp = plan_shards(args, file_size, total0, (int)args.gpu_ids.size());

    std::atomic<uint64_t> total_keys{0};
    std::vector<uint64_t> shard_counts;
    partition_to_shards(args, sp, total_keys, shard_counts);

    // Prepare jobs
    std::vector<ShardJob> jobs;
    jobs.reserve(sp.K);
    for (uint32_t i=0;i<sp.K;i++) {
        jobs.push_back(ShardJob{ i, sp.paths[i], shard_counts[i] });
    }

    // Output file (shared append)
    SharedOutput output(args.output);

    // Multi-GPU threads
    std::atomic<size_t> next_job{0};
    std::vector<std::thread> threads;
    threads.reserve(args.gpu_ids.size());
    for (int dev : args.gpu_ids) {
        threads.emplace_back([&, dev]{ gpu_worker_loop(dev, next_job, jobs, output); });
    }
    for (auto& th : threads) th.join();

    // TTC end
    auto t1 = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "=== TTC (read->write complete): " << seconds << " s ===\n";
    return 0;
}
