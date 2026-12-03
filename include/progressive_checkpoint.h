#ifndef AETHERTRACE_PROGRESSIVE_CHECKPOINT_H
#define AETHERTRACE_PROGRESSIVE_CHECKPOINT_H

#include <cerrno>
#include <csignal>
#include <limits>
#include <memory>
#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#ifndef AETHERTRACE_SOURCE_ID
#define AETHERTRACE_SOURCE_ID "unsealed"
#endif

namespace progressive {
namespace fs = std::filesystem;

struct Config {
    int width = 0, height = 0, spp = 0, batch = 4, checkpoint_batches = 1, stop_after = 0;
    int x = 0, y = 0, tile_width = 0, tile_height = 0;
    uint64_t seed = 1234;
    std::string framing;
    fs::path checkpoint, output;
    bool resume = false;
};

template <class T> T number(const char* value) {
    T out{};
    const char* end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, out);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::runtime_error(std::string("Invalid numeric argument: ") + value);
    return out;
}

inline Config parse(int argc, char** argv) {
    Config config;
    bool tile = false;
    for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        auto next = [&]() -> const char* {
            if (++i >= argc)
                throw std::runtime_error("Missing value for " + option);
            return argv[i];
        };
        if (option == "--width")
            config.width = number<int>(next());
        else if (option == "--height")
            config.height = number<int>(next());
        else if (option == "--spp")
            config.spp = number<int>(next());
        else if (option == "--batch")
            config.batch = number<int>(next());
        else if (option == "--checkpoint-batches")
            config.checkpoint_batches = number<int>(next());
        else if (option == "--stop-after")
            config.stop_after = number<int>(next());
        else if (option == "--seed")
            config.seed = number<uint64_t>(next());
        else if (option == "--checkpoint")
            config.checkpoint = next();
        else if (option == "--output")
            config.output = next();
        else if (option == "--framing")
            config.framing = next();
        else if (option == "--resume")
            config.resume = true;
        else if (option == "--tile") {
            config.x = number<int>(next());
            config.y = number<int>(next());
            config.tile_width = number<int>(next());
            config.tile_height = number<int>(next());
            tile = true;
        } else
            throw std::runtime_error("Unknown rendering option: " + option);
    }
    if (!tile) {
        config.tile_width = config.width;
        config.tile_height = config.height;
    }
    // Limit launcher dimensions to the grid supported by 8-row blocks.
    if (config.width <= 0 || config.height <= 0 || config.height > 524280 ||
        uint64_t(config.width) * config.height > INT_MAX || config.spp <= 0 || config.batch <= 0 ||
        config.checkpoint_batches <= 0 || config.stop_after < 0 || config.x < 0 || config.y < 0 ||
        config.tile_width <= 0 || config.tile_height <= 0 ||
        int64_t(config.x) + config.tile_width > config.width ||
        int64_t(config.y) + config.tile_height > config.height ||
        (config.framing != "preview" && config.framing != "vertical-fov" && config.framing != "horizontal-fov"
        ) ||
        ((config.resume || config.stop_after != 0) && config.checkpoint.empty()))
        throw std::runtime_error(
            "Invalid render settings. Use --width W --height H --spp N "
            "--framing preview|vertical-fov|horizontal-fov and a checkpoint for resume or stop."
        );
    if (!config.checkpoint.empty() && !config.output.empty() &&
        (fs::weakly_canonical(config.checkpoint) == fs::weakly_canonical(config.output) ||
         (fs::exists(config.checkpoint) && fs::exists(config.output) &&
          fs::equivalent(config.checkpoint, config.output))))
        throw std::runtime_error("Checkpoint and image must use different paths");
    return config;
}

// XORWOW's uniform-word generator uses the Weyl value and five xorshift words.
// This renderer draws uniform words only. Cache fields for normal variates are zeroed on restore.
struct RandomWords {
    uint32_t d;
    uint32_t v[5];
};

static_assert(sizeof(RandomWords) == 24);
inline constexpr uint64_t record_bytes = 56;

inline uint64_t bits(double value) {
    uint64_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

inline double decode_real(uint64_t value) {
    double result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

class Binary {
public:
    uint64_t checksum = 14695981039346656037ULL;

    void bytes(std::ostream& stream, const char* data, size_t size, bool hash = true) {
        stream.write(data, size);
        if (!stream)
            throw std::runtime_error("Checkpoint write failed");
        if (hash)
            digest(data, size);
    }

    void bytes(std::istream& stream, char* data, size_t size, bool hash = true) {
        stream.read(data, size);
        if (!stream)
            throw std::runtime_error("Checkpoint is truncated");
        if (hash)
            digest(data, size);
    }

    void put(std::ostream& stream, uint64_t value, int count = 8, bool hash = true) {
        char data[8];
        for (int i = 0; i < count; ++i)
            data[i] = char(value >> (i * 8));
        bytes(stream, data, count, hash);
    }

    uint64_t get(std::istream& stream, int count = 8, bool hash = true) {
        char data[8];
        bytes(stream, data, count, hash);
        uint64_t value = 0;
        for (int i = 0; i < count; ++i)
            value |= uint64_t(static_cast<unsigned char>(data[i])) << (i * 8);
        return value;
    }

private:
    void digest(const char* data, size_t size) {
        for (size_t i = 0; i < size; ++i) {
            checksum ^= static_cast<unsigned char>(data[i]);
            checksum *= 1099511628211ULL;
        }
    }
};

inline std::string identity(const Config& c, int runtime_version, int gpu_arch) {
    if (std::strlen(AETHERTRACE_SOURCE_ID) != 64)
        throw std::runtime_error("Checkpointing requires a build with a sealed source SHA-256");
    return std::string(AETHERTRACE_SOURCE_ID) + "\n" +
           "round8-gallery\naethertrace-fp64-sum-xorwow-v1\ndepth=24;roulette=4\n" + c.framing +
           "\ncuda=" + std::to_string(runtime_version) + "\nsm=" + std::to_string(gpu_arch);
}

inline std::array<uint64_t, 8> geometry(const Config& c) {
    return {
        uint64_t(c.width),
        uint64_t(c.height),
        uint64_t(c.x),
        uint64_t(c.y),
        uint64_t(c.tile_width),
        uint64_t(c.tile_height),
        c.seed,
        record_bytes
    };
}

inline int read(
    const Config& config,
    const std::string& id,
    std::vector<radiance>& framebuffer,
    std::vector<RandomWords>& random
) {
    std::ifstream file(config.checkpoint, std::ios::binary);
    if (!file)
        throw std::runtime_error("Could not open checkpoint for resume");
    Binary format;
    char magic[8];
    format.bytes(file, magic, sizeof(magic));
    if (std::memcmp(magic, "ATCKPT07", 8) != 0 || format.get(file) != 1)
        throw std::runtime_error("Unsupported checkpoint format");
    for (const auto expected : geometry(config))
        if (format.get(file) != expected)
            throw std::runtime_error("Checkpoint dimensions, region, seed or representation are incompatible");
    const uint64_t completed = format.get(file);
    const uint64_t payload = format.get(file);
    if (completed == 0 || completed > INT_MAX || payload != framebuffer.size() * record_bytes ||
        format.get(file) != id.size())
        throw std::runtime_error("Invalid checkpoint sample count or payload");
    std::string found(id.size(), '\0');
    format.bytes(file, found.data(), found.size());
    if (id != found)
        throw std::runtime_error("Incompatible checkpoint scene, camera, source or CUDA build");
    for (size_t i = 0; i < framebuffer.size(); ++i) {
        for (double& channel : framebuffer[i].channel) {
            channel = decode_real(format.get(file));
            if (!(channel >= 0 && channel <= DBL_MAX))
                throw std::runtime_error("Invalid checkpoint radiance");
        }
        framebuffer[i].invalid = format.get(file);
        random[i].d = uint32_t(format.get(file, 4));
        for (auto& word : random[i].v)
            word = uint32_t(format.get(file, 4));
    }
    if (format.get(file, 8, false) != format.checksum || file.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("Checkpoint checksum or length mismatch");
    if (completed >= uint64_t(config.spp))
        throw std::runtime_error("Checkpoint already reached or exceeded the requested target");
    return int(completed);
}

#ifdef __linux__
class CheckpointLock {
public:
    explicit CheckpointLock(const fs::path& path) {
        if (path.empty())
            return;
        const auto lock_path = path.string() + ".lock";
        fd_ = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd_ < 0)
            throw std::runtime_error("Could not open checkpoint lock");
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Checkpoint is locked by another renderer");
        }
    }

    CheckpointLock(const CheckpointLock&) = delete;
    CheckpointLock& operator=(const CheckpointLock&) = delete;

    ~CheckpointLock() {
        if (fd_ >= 0)
            ::close(fd_);
    }

private:
    int fd_ = -1;
};

template <class Writer> void publish(const fs::path& target, Writer write) {
    const fs::path parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
    std::string name = (parent / (target.filename().string() + ".tmp.XXXXXX")).string();
    int fd = ::mkstemp(name.data());
    if (fd < 0)
        throw std::runtime_error("Could not create temporary output");
    scope_cleanup remove_partial{[&] {
        std::error_code ignored;
        fs::remove(name, ignored);
    }};
    scope_cleanup close_file{[&] {
        if (fd >= 0)
            ::close(fd);
    }};
    std::ofstream stream(name, std::ios::binary | std::ios::trunc);
    if (!stream)
        throw std::runtime_error("Could not open temporary output");
    write(stream);
    stream.close();
    if (!stream || ::fsync(fd) != 0)
        throw std::runtime_error("Could not sync temporary output");
    if (::rename(name.c_str(), target.c_str()) != 0)
        throw std::runtime_error("Could not publish output");
    const int directory = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory < 0)
        throw std::runtime_error("Could not open output directory for sync");
    scope_cleanup close_dir{[&] { ::close(directory); }};
    if (::fsync(directory) != 0)
        throw std::runtime_error("Could not sync output directory");
}
#else
class CheckpointLock {
public:
    explicit CheckpointLock(const fs::path& path) {
        if (!path.empty())
            throw std::runtime_error("Checkpoint publication requires the Linux CUDA build");
    }
};

template <class Writer> void publish(const fs::path&, Writer) {
    throw std::runtime_error("Atomic output publication requires the Linux CUDA build");
}
#endif

inline void save(
    const Config& config,
    const std::string& id,
    int completed,
    const std::vector<radiance>& framebuffer,
    const std::vector<RandomWords>& random
) {
    publish(config.checkpoint, [&](std::ostream& file) {
        Binary format;
        format.bytes(file, "ATCKPT07", 8);
        format.put(file, 1);
        for (const auto value : geometry(config))
            format.put(file, value);
        format.put(file, completed);
        format.put(file, framebuffer.size() * record_bytes);
        format.put(file, id.size());
        format.bytes(file, id.data(), id.size());
        for (size_t i = 0; i < framebuffer.size(); ++i) {
            for (const double value : framebuffer[i].channel)
                format.put(file, bits(value));
            format.put(file, framebuffer[i].invalid);
            format.put(file, random[i].d, 4);
            for (const auto word : random[i].v)
                format.put(file, word, 4);
        }
        format.put(file, format.checksum, 8, false);
    });
}

inline volatile std::sig_atomic_t interrupted = 0;

inline void request_stop(int) {
    interrupted = 1;
}
}
#endif
