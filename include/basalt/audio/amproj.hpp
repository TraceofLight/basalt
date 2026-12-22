// include/basalt/audio/amproj.hpp - the audio projector file (GGUF, architecture "clip"): hyper-parameters and tensors.
#pragma once

#include "basalt/audio/mel.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::audio {

struct TensorRef {
    std::string name;
    uint32_t type = 0;       ///< ggml type id: 0 F32, 1 F16, 30 BF16
    std::vector<int64_t> ne; ///< ggml order: ne[0] is the contiguous axis
    const void* data = nullptr;
    size_t bytes = 0;
    int64_t elems() const { int64_t n = 1; for (int64_t d : ne) n *= d; return n; }
};

struct AudioHparams {
    int embd = 0, ffn = 0, layers = 0, heads = 0, proj = 0, out_dims = 0;
    int n_mel = 128, conv_kernel = 5, chunk_size = 12, context_left = 13, context_right = 0;
    int max_seq_len = 750;
    int conv_ch[2] = {128, 32};
    float eps = 1e-6f, logit_cap = 50.f, residual_weight = 0.5f;
    MelConfig mel{};
};

class AudioProjector {
public:
    AudioProjector() = default;
    ~AudioProjector();
    AudioProjector(const AudioProjector&) = delete;
    AudioProjector& operator=(const AudioProjector&) = delete;

    bool open(const core::FileRange& range, std::string& err, const char* projector = "gemma4a");
    void release();

    const AudioHparams& hp() const { return hp_; }
    const std::string& projector() const { return projector_; }
    const TensorRef* find(const std::string& name) const;
    const TensorRef* need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const;

private:
    void* map_ = nullptr;
    platform::MappedFile mapping_;
    bool mapped_ = false;
    size_t size_ = 0;
    AudioHparams hp_;
    std::string projector_;
    std::map<std::string, TensorRef> tensors_;
};

}  // namespace basalt::audio
