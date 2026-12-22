// src/models/gemma4/audio_encoder.cpp - see audio_encoder.hpp.
#include "models/gemma4/audio_encoder.hpp"

#include "basalt/audio/amproj.hpp"
#include "basalt/audio/decode.hpp"
#include "basalt/audio/mel.hpp"

#include <cuda_runtime.h>

namespace basalt::models::gemma4 {

AudioEncoder::AudioEncoder() = default;
AudioEncoder::~AudioEncoder() { release(); }

size_t AudioEncoder::weights_bytes() const { return enc_ ? enc_->weights_bytes() : 0; }
size_t AudioEncoder::region_bytes() const { return enc_ ? enc_->arena_bytes(max_frames_) : 0; }

bool AudioEncoder::stage(const core::FileRange& section, int n_embd, bool resident, std::string& err) {
    if (section.empty() || section.bytes == 0) { err = "pack has no audio/mmproj section"; return false; }
    audio::AudioProjector ap;
    auto e = std::make_unique<audio::CudaAudioEncoder>();
    if (!ap.open(section, err) || !e->stage(ap, true, err) || !e->create(err)) return false;
    if (ap.hp().proj != n_embd) { err = "audio projector width differs from model width"; return false; }
    max_frames_ = audio::compute_mel_frame_count(ap.hp().mel.max_chunk_samples, ap.hp().mel);
    if (max_frames_ < 1) max_frames_ = 2999;
    ap.release();
    if (resident && !e->hold(err)) return false;
    enc_ = std::move(e);
    return true;
}

bool AudioEncoder::ensure_region(std::string& err) {
    if (dev_buf_) return true;
    const size_t bytes = enc_->arena_bytes(max_frames_);
    if (bytes == 0) { err = "audio encoder arena size is zero"; return false; }
    if (lender_.room && !lender_.room((uint64_t) bytes, err)) return false;
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (lender_.give_back) lender_.give_back();
        err = "out of VRAM opening audio encoder region";
        return false;
    }
    if (!enc_->attach(ptr, bytes, max_frames_, err)) {
        (void) cudaFree(ptr);
        if (lender_.give_back) lender_.give_back();
        return false;
    }
    dev_buf_ = ptr;
    dev_bytes_ = bytes;
    return true;
}

void AudioEncoder::release() {
    if (!dev_buf_) return;
    if (enc_) enc_->detach();
    (void) cudaFree(dev_buf_);
    dev_buf_ = nullptr;
    dev_bytes_ = 0;
    if (lender_.give_back) lender_.give_back();
}

bool AudioEncoder::encode_file(const std::string& path,
                               const std::function<bool(const std::vector<float>&, int)>& chunk,
                               std::vector<int>& chunk_rows, std::string& err) {
    if (!enc_) { err = "started without audio encoder"; return false; }
    audio::AudioPcm pcm;
    if (!audio::decode_audio_file(path, enc_->hp().mel.sample_rate, pcm, err)) return false;
    std::vector<audio::MelSpectrogram> mels;
    if (!audio::compute_log_mel_chunks(pcm.samples.data(), pcm.samples.size(), mels, err, enc_->hp().mel))
        return false;
    if (mels.empty()) { err = "audio clip produced no mel frames"; return false; }
    if (!ensure_region(err)) return false;

    chunk_rows.clear();
    chunk_rows.reserve(mels.size());
    std::vector<float> rows;
    for (const audio::MelSpectrogram& m : mels) {
        int n_tok = 0;
        if (!enc_->encode_mel(m.data.data(), m.n_frames, rows, n_tok)) {
            err = "audio encoder failed: " + enc_->last_error();
            return false;
        }
        if (n_tok < 1 || rows.empty() || rows.size() % (size_t) n_tok != 0) {
            err = "audio encoder returned unexpected rows";
            return false;
        }
        if (!chunk(rows, n_tok)) {
            err = "failed writing encoded audio chunk";
            return false;
        }
        chunk_rows.push_back(n_tok);
    }
    return true;
}

}  // namespace basalt::models::gemma4
