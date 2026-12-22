// src/audio/amproj.cpp - see basalt/audio/amproj.hpp.
#include "basalt/audio/amproj.hpp"

#include "basalt/platform/memory.hpp"

#include <climits>
#include <cmath>
#include <cstring>

namespace basalt::audio {

namespace {

struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T>
    T get() {
        T v{};
        if (!ok || (size_t) (end - p) < sizeof(T)) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || n > (uint64_t) (end - p)) { ok = false; return {}; }
        std::string s((const char*) p, (size_t) n);
        p += n;
        return s;
    }
    void skip(uint64_t n) {
        if (!ok || n > (uint64_t) (end - p)) { ok = false; return; }
        p += n;
    }
};

struct Val {
    double d = 0;
    bool num = false;
    std::string s;
    std::vector<double> arr;
};

double read_scalar(Cur& c, uint32_t t, bool& is_num, std::string& s) {
    is_num = true;
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 6: return c.get<float>();
        case 7: return c.get<uint8_t>() != 0;
        case 8: is_num = false; s = c.str(); return 0;
        case 10: return (double) c.get<uint64_t>();
        case 11: return (double) c.get<int64_t>();
        case 12: return c.get<double>();
        default: c.ok = false; is_num = false; return 0;
    }
}

void skip_val(Cur& c, uint32_t t, int depth = 0) {
    if (!c.ok || depth > 8) { c.ok = false; return; }
    if (t == 9) {
        const uint32_t et = c.get<uint32_t>();
        const uint64_t n = c.get<uint64_t>();
        if (!c.ok || n > (uint64_t) (c.end - c.p)) { c.ok = false; return; }
        for (uint64_t i = 0; c.ok && i < n; ++i) skip_val(c, et, depth + 1);
        return;
    }
    bool num = false;
    std::string s;
    read_scalar(c, t, num, s);
}

}  // namespace

AudioProjector::~AudioProjector() { release(); }

void AudioProjector::release() {
    if (mapped_) {
        mapping_.reset();
        mapped_ = false;
    } else if (map_) {
        std::free(map_);
    }
    map_ = nullptr;
    size_ = 0;
    tensors_.clear();
}

bool AudioProjector::open(const core::FileRange& range, std::string& err, const char* projector) {
    release();
    auto fail = [&](const std::string& m) { err = m; release(); return false; };
    if (range.path.empty()) return fail("empty audio projector path");

    auto mf = platform::MappedFile::open_ro(range.path, &err);
    if (!mf) return fail(err);
    mapping_ = std::move(*mf);
    const uint64_t fsz = mapping_.size();
    const uint64_t bytes = range.bytes > 0 ? range.bytes : (fsz > range.offset ? fsz - range.offset : 0);
    if (bytes == 0 || range.offset > fsz || bytes > fsz - range.offset)
        return fail("audio projector range past end of file");
    map_ = (uint8_t*) mapping_.data() + range.offset;
    size_ = (size_t) bytes;
    mapped_ = true;

    const uint8_t* base = (const uint8_t*) map_;
    Cur c{base, base + size_};
    if (size_ < 24 || std::memcmp(base, "GGUF", 4) != 0) return fail("audio projector is not a GGUF file");
    c.skip(4);
    const uint32_t ver = c.get<uint32_t>();
    if (ver != 2 && ver != 3) return fail("unsupported audio GGUF version");
    const uint64_t n_tensors = c.get<uint64_t>();
    const uint64_t n_kv = c.get<uint64_t>();
    if (!c.ok || n_kv > 4096) return fail("invalid audio GGUF header");

    std::map<std::string, Val> kv;
    for (uint64_t i = 0; c.ok && i < n_kv; ++i) {
        std::string k = c.str();
        const uint32_t t = c.get<uint32_t>();
        const bool keep = k == "general.architecture" || k == "general.alignment" || k.rfind("clip.", 0) == 0;
        if (!keep) { skip_val(c, t); continue; }
        Val v;
        if (t == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t cnt = c.get<uint64_t>();
            if (!c.ok || cnt > 64) { c.ok = false; break; }
            for (uint64_t j = 0; c.ok && j < cnt; ++j) {
                bool num = false;
                std::string s;
                const double x = read_scalar(c, et, num, s);
                if (num) v.arr.push_back(x);
            }
        } else {
            v.d = read_scalar(c, t, v.num, v.s);
        }
        kv[std::move(k)] = std::move(v);
    }
    if (!c.ok) return fail("truncated audio GGUF metadata");

    auto str_v = [&](const char* k) -> std::string {
        auto it = kv.find(k);
        return it != kv.end() && !it->second.num ? it->second.s : std::string();
    };
    auto num = [&](const char* k, double def, bool req) -> double {
        auto it = kv.find(k);
        if (it == kv.end() || !it->second.num) {
            if (req && err.empty()) err = std::string("missing audio metadata ") + k;
            return def;
        }
        return it->second.d;
    };

    if (str_v("general.architecture") != "clip") return fail("audio projector architecture is not clip");
    projector_ = str_v("clip.audio.projector_type");
    if (projector && projector[0] && projector_ != projector)
        return fail("unexpected audio projector type: " + projector_);

    hp_ = {};
    hp_.embd = (int) num("clip.audio.embedding_length", 0, true);
    hp_.ffn = (int) num("clip.audio.feed_forward_length", 0, true);
    hp_.layers = (int) num("clip.audio.block_count", 0, true);
    hp_.heads = (int) num("clip.audio.attention.head_count", 0, true);
    hp_.proj = (int) num("clip.audio.projection_dim", 0, true);
    hp_.out_dims = (int) num("clip.audio.output_proj_dims", 0, true);
    hp_.n_mel = (int) num("clip.audio.num_mel_bins", 128, false);
    hp_.conv_kernel = (int) num("clip.audio.conv_kernel_size", 5, false);
    hp_.chunk_size = (int) num("clip.audio.chunk_size", 12, false);
    hp_.context_left = (int) num("clip.audio.attention.context_left", 13, false);
    hp_.context_right = (int) num("clip.audio.attention.context_right", 0, false);
    hp_.max_seq_len = (int) num("clip.audio.max_seq_length", 750, false);
    hp_.eps = (float) num("clip.audio.attention.layer_norm_epsilon", 1e-6, false);
    hp_.logit_cap = (float) num("clip.audio.attention.logit_cap", 50.0, false);
    hp_.residual_weight = (float) num("clip.audio.residual_weight", 0.5, false);
    hp_.mel.sample_rate = (int) num("clip.audio.sample_rate", 16000, false);
    hp_.mel.frame_length = (int) num("clip.audio.frame_length", 320, false);
    hp_.mel.hop_length = (int) num("clip.audio.hop_length", 160, false);
    hp_.mel.fft_length = (int) num("clip.audio.fft_length", 512, false);
    hp_.mel.n_mel_bins = hp_.n_mel;
    hp_.mel.mel_floor = (float) num("clip.audio.mel_floor", 1e-3, false);
    hp_.mel.min_frequency = (float) num("clip.audio.min_frequency", 0.0, false);
    hp_.mel.max_frequency = (float) num("clip.audio.max_frequency", 8000.0, false);
    hp_.mel.max_seq_length = hp_.max_seq_len;
    if (auto it = kv.find("clip.audio.subsampling_conv_channels"); it != kv.end() && it->second.arr.size() == 2) {
        hp_.conv_ch[0] = (int) it->second.arr[0];
        hp_.conv_ch[1] = (int) it->second.arr[1];
    }
    if (!err.empty()) return fail(err);
    if (hp_.embd <= 0 || hp_.ffn <= 0 || hp_.layers <= 0 || hp_.heads <= 0 || hp_.proj <= 0 || hp_.out_dims <= 0 ||
        hp_.embd % hp_.heads != 0 || hp_.n_mel <= 0 || hp_.conv_kernel < 1 || hp_.context_left < 1)
        return fail("invalid audio projector hyper-parameters");

    uint32_t align = 32;
    if (auto it = kv.find("general.alignment"); it != kv.end() && it->second.num) {
        const uint32_t a = (uint32_t) it->second.d;
        if (a >= 1 && (a & (a - 1u)) == 0) align = a;
    }

    if (n_tensors > (uint64_t) (c.end - c.p) / 24) return fail("truncated audio GGUF tensor directory");
    struct Info { std::string name; uint32_t type; std::vector<int64_t> ne; uint64_t off; };
    std::vector<Info> infos;
    infos.reserve((size_t) n_tensors);
    for (uint64_t i = 0; c.ok && i < n_tensors; ++i) {
        Info t;
        t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        if (nd > 4) return fail("bad audio tensor rank");
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t dim = c.get<uint64_t>();
            if (dim == 0 || dim > (uint64_t) INT64_MAX) return fail("bad audio tensor dim");
            t.ne.push_back((int64_t) dim);
        }
        t.type = c.get<uint32_t>();
        t.off = c.get<uint64_t>();
        infos.push_back(std::move(t));
    }
    if (!c.ok) return fail("truncated audio GGUF tensor directory");

    const size_t hdr = (size_t) (c.p - base);
    const size_t data0 = (hdr + align - 1) / align * align;
    if (data0 > size_) return fail("audio GGUF data past end of file");
    const uint64_t avail = (uint64_t) (size_ - data0);
    for (auto& t : infos) {
        TensorRef r;
        r.name = t.name;
        r.type = t.type;
        r.ne = std::move(t.ne);
        const size_t esz = t.type == 0 ? 4 : (t.type == 1 || t.type == 30) ? 2 : 0;
        if (esz == 0) return fail("unsupported audio tensor type " + std::to_string(t.type));
        uint64_t elems = 1;
        for (int64_t d : r.ne) elems *= (uint64_t) d;
        if (elems > avail / esz || t.off > avail || elems * esz > avail - t.off)
            return fail("audio tensor " + t.name + " past end of file");
        r.bytes = (size_t) (elems * esz);
        r.data = base + data0 + (size_t) t.off;
        tensors_[r.name] = std::move(r);
    }
    return true;
}

const TensorRef* AudioProjector::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorRef* AudioProjector::need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const {
    const TensorRef* t = find(name);
    if (!t) { err = "audio projector has no tensor " + name; return nullptr; }
    if (t->type != type || t->elems() != elems) {
        err = "audio tensor " + name + " has unexpected type or size";
        return nullptr;
    }
    return t;
}

}  // namespace basalt::audio
