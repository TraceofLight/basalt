// src/audio/ffmpeg_audio.cpp - see basalt/audio/ffmpeg_audio.hpp.
#include "basalt/audio/ffmpeg_audio.hpp"

#include "basalt/platform/dynlib.hpp"

#include <algorithm>
#include <mutex>
#include <type_traits>

namespace basalt::audio {

using platform::DynLib;

namespace {

constexpr size_t kMaxDecodedSamples = 16000ULL * 3600ULL;   // guard against malformed infinite streams (1 h @ 16 kHz)

std::string version_text(unsigned v) {
    return std::to_string(v >> 16) + "." + std::to_string((v >> 8) & 255) + "." + std::to_string(v & 255);
}

bool bind_audio_syms(const DynLib& u, const DynLib& f, const DynLib& c, const DynLib& r,
                     FfmpegAudio& out, std::string& why) {
    bool ok = true;
    auto get = [&](const DynLib& lib, const char* name, auto& fn) {
        if (!ok) return;
        fn = lib.sym<std::remove_reference_t<decltype(fn)>>(name);
        if (fn == nullptr) {
            ok = false;
            why = "FFmpeg's audio libraries lack " + std::string(name);
        }
    };
    get(u, "avutil_version", out.avutil_version);
    get(u, "av_frame_alloc", out.av_frame_alloc);
    get(u, "av_frame_free", out.av_frame_free);
    get(u, "av_frame_unref", out.av_frame_unref);
    get(u, "av_strerror", out.av_strerror);
    get(u, "av_dict_set", out.av_dict_set);
    get(u, "av_dict_free", out.av_dict_free);
    get(u, "av_log_set_level", out.av_log_set_level);
    get(u, "av_opt_get_int", out.av_opt_get_int);
    get(u, "av_opt_get_chlayout", out.av_opt_get_chlayout);
    get(u, "av_channel_layout_default", out.av_channel_layout_default);
    get(u, "av_channel_layout_uninit", out.av_channel_layout_uninit);
    get(f, "avformat_version", out.avformat_version);
    get(f, "avformat_open_input", out.avformat_open_input);
    get(f, "avformat_find_stream_info", out.avformat_find_stream_info);
    get(f, "av_find_best_stream", out.av_find_best_stream);
    get(f, "av_read_frame", out.av_read_frame);
    get(f, "avformat_close_input", out.avformat_close_input);
    get(c, "avcodec_version", out.avcodec_version);
    get(c, "avcodec_alloc_context3", out.avcodec_alloc_context3);
    get(c, "avcodec_parameters_to_context", out.avcodec_parameters_to_context);
    get(c, "avcodec_open2", out.avcodec_open2);
    get(c, "avcodec_send_packet", out.avcodec_send_packet);
    get(c, "avcodec_receive_frame", out.avcodec_receive_frame);
    get(c, "avcodec_free_context", out.avcodec_free_context);
    get(c, "av_packet_alloc", out.av_packet_alloc);
    get(c, "av_packet_free", out.av_packet_free);
    get(c, "av_packet_unref", out.av_packet_unref);
    get(r, "swresample_version", out.swresample_version);
    get(r, "swr_alloc_set_opts2", out.swr_alloc_set_opts2);
    get(r, "swr_init", out.swr_init);
    get(r, "swr_convert", out.swr_convert);
    get(r, "swr_get_delay", out.swr_get_delay);
    get(r, "swr_free", out.swr_free);
    return ok;
}

struct AudioDecodeState {
    const FfmpegAudio& F;
    ff::AVFormatContext* fmt = nullptr;
    ff::AVCodecContext* cc = nullptr;
    ff::AVPacket* pkt = nullptr;
    ff::AVFrame* frm = nullptr;
    SwrContext* swr = nullptr;
    int stream_index = -1;
    int in_rate = 0;
    int out_rate = 0;

    explicit AudioDecodeState(const FfmpegAudio& api) : F(api) {}
    ~AudioDecodeState() {
        if (swr) F.swr_free(&swr);
        if (frm) F.av_frame_free(&frm);
        if (pkt) F.av_packet_free(&pkt);
        if (cc) F.avcodec_free_context(&cc);
        if (fmt) F.avformat_close_input(&fmt);
    }

    bool open(const std::string& path, int target_rate, std::string& err) {
        int r = F.open_audio_input(&fmt, path);
        if (r < 0) { err = "FFmpeg cannot open audio " + path + ": " + F.error_text(r); return false; }
        r = F.avformat_find_stream_info(fmt, nullptr);
        if (r < 0) { err = "FFmpeg cannot inspect audio " + path + ": " + F.error_text(r); return false; }
        const ff::AVCodec* dec = nullptr;
        stream_index = F.av_find_best_stream(fmt, kMediaTypeAudio, -1, -1, &dec, 0);
        if (stream_index < 0 || dec == nullptr) {
            err = "no audio stream in " + path;
            return false;
        }
        const unsigned nb = ff::field<unsigned>(fmt, ff::kFmtNbStreams);
        ff::AVStream* const* streams = ff::field<ff::AVStream* const*>(fmt, ff::kFmtStreams);
        if ((unsigned) stream_index >= nb || streams == nullptr || streams[stream_index] == nullptr) {
            err = "FFmpeg returned an invalid audio stream index";
            return false;
        }
        const ff::AVCodecParameters* par =
            ff::field<const ff::AVCodecParameters*>(streams[stream_index], F.abi.st_codecpar);
        cc = F.avcodec_alloc_context3(dec);
        if (cc == nullptr) { err = "FFmpeg cannot allocate audio decoder context"; return false; }
        r = F.avcodec_parameters_to_context(cc, par);
        if (r < 0) { err = "FFmpeg cannot configure audio decoder: " + F.error_text(r); return false; }
        r = F.avcodec_open2(cc, dec, nullptr);
        if (r < 0) { err = "FFmpeg cannot open audio decoder: " + F.error_text(r); return false; }

        int64_t ar = 0;
        if (F.av_opt_get_int(cc, "ar", 0, &ar) < 0 || ar <= 0) {
            err = "FFmpeg audio stream has an unknown sample rate";
            return false;
        }
        in_rate = (int) ar;
        out_rate = target_rate > 0 ? target_rate : in_rate;
        pkt = F.av_packet_alloc();
        frm = F.av_frame_alloc();
        if (pkt == nullptr || frm == nullptr) {
            err = "FFmpeg cannot allocate audio packet or frame";
            return false;
        }
        return true;
    }

    bool init_resampler(int in_sample_fmt, std::string& err) {
        AVChannelLayoutBuf in_layout{};
        AVChannelLayoutBuf out_layout{};
        const int lr = F.av_opt_get_chlayout(cc, "ch_layout", 0, in_layout.data);
        if (lr < 0) {
            err = "FFmpeg cannot read input audio channel layout: " + F.error_text(lr);
            return false;
        }
        F.av_channel_layout_default(out_layout.data, 1);
        const int r = F.swr_alloc_set_opts2(&swr, out_layout.data, kSampleFmtFlt, out_rate,
                                            in_layout.data, in_sample_fmt, in_rate, 0, nullptr);
        F.av_channel_layout_uninit(in_layout.data);
        F.av_channel_layout_uninit(out_layout.data);
        if (r < 0 || swr == nullptr) {
            err = "FFmpeg cannot configure resampler: " + F.error_text(r);
            return false;
        }
        const int ir = F.swr_init(swr);
        if (ir < 0) {
            err = "FFmpeg cannot initialize resampler: " + F.error_text(ir);
            return false;
        }
        return true;
    }

    bool append_converted(const uint8_t** in_data, int in_samples, std::vector<float>& out, std::string& err) {
        const int64_t delay = F.swr_get_delay(swr, in_rate);
        const int64_t est = ((int64_t) in_samples + delay) * (int64_t) out_rate / (int64_t) in_rate + 64;
        const int out_cap = (int) std::min<int64_t>(est, 1 << 22);
        const size_t prev = out.size();
        if (prev + (size_t) out_cap > kMaxDecodedSamples) {
            err = "decoded audio exceeds the maximum supported duration";
            return false;
        }
        out.resize(prev + (size_t) out_cap);
        uint8_t* dst = reinterpret_cast<uint8_t*>(out.data() + prev);
        const int got = F.swr_convert(swr, &dst, out_cap, in_data, in_samples);
        if (got < 0) {
            out.resize(prev);
            err = "FFmpeg audio resampling failed: " + F.error_text(got);
            return false;
        }
        out.resize(prev + (size_t) got);
        return true;
    }

    bool drain_frames(std::vector<float>& out, std::string& err) {
        for (;;) {
            const int r = F.avcodec_receive_frame(cc, frm);
            if (r == ff::kErrorEagain || r == ff::kErrorEof) return true;
            if (r < 0) {
                err = "FFmpeg audio decode error: " + F.error_text(r);
                return false;
            }
            const int nb = ff::field<int>(frm, kFrameNbSamples);
            const int fmt_val = ff::field<int>(frm, ff::kFrameFormat);
            const uint8_t** ext = ff::field<const uint8_t**>(frm, kFrameExtendedData);
            if (swr == nullptr && !init_resampler(fmt_val, err)) {
                F.av_frame_unref(frm);
                return false;
            }
            const bool ok = nb <= 0 || append_converted(ext, nb, out, err);
            F.av_frame_unref(frm);
            if (!ok) return false;
        }
    }
};

}  // namespace

std::string FfmpegAudio::error_text(int code) const {
    char buf[256] = {0};
    if (av_strerror == nullptr || av_strerror(code, buf, sizeof buf) < 0) return "error " + std::to_string(code);
    return buf;
}

int FfmpegAudio::open_audio_input(ff::AVFormatContext** fmt, const std::string& file_path) const {
    ff::AVDictionary* opts = nullptr;
    int r = av_dict_set(&opts, "format_whitelist",
                        "wav,mp3,ogg,flac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,aiff,asf,caf,au,amr,opus,mpeg,mpegts",
                        0);
    if (r >= 0) r = av_dict_set(&opts, "protocol_whitelist", "file", 0);
    if (r >= 0) r = avformat_open_input(fmt, file_path.c_str(), nullptr, &opts);
    av_dict_free(&opts);
    return r;
}

bool load_ffmpeg_audio(const std::vector<AudioAbiRow>& rows, FfmpegAudio& out, std::string& why) {
    std::string tried;
    std::string last_err;
    for (const AudioAbiRow& row : rows) {
        const std::string fname = DynLib::versioned_name("avformat", row.avformat);
        DynLib f = DynLib::open_app(fname);
        if (!f) {
            tried += (tried.empty() ? "" : ", ") + fname;
            continue;
        }
        const std::string fpath = f.path();
        const size_t cut = fpath.find_last_of("\\/");
        const std::string dir = cut != std::string::npos ? fpath.substr(0, cut) : std::string();
        DynLib u = DynLib::open_app(DynLib::versioned_name("avutil", row.avutil), dir);
        DynLib c = DynLib::open_app(DynLib::versioned_name("avcodec", row.avcodec), dir);
        DynLib r = DynLib::open_app(DynLib::versioned_name("swresample", row.swresample), dir);
        const char* missing = !u ? "avutil" : !c ? "avcodec" : !r ? "swresample" : nullptr;
        if (missing != nullptr) {
            last_err = "found " + fname + " without matching " + missing;
            continue;
        }
        FfmpegAudio got;
        if (!bind_audio_syms(u, f, c, r, got, last_err)) continue;
        const unsigned vf = got.avformat_version(), vc = got.avcodec_version(),
                       vu = got.avutil_version(), vr = got.swresample_version();
        if ((int) (vf >> 16) != row.avformat || (int) (vc >> 16) != row.avcodec ||
            (int) (vu >> 16) != row.avutil || (int) (vr >> 16) != row.swresample) {
            last_err = "FFmpeg audio libraries are from different releases (libavformat " + version_text(vf) +
                       ", libavcodec " + version_text(vc) + ", libavutil " + version_text(vu) +
                       ", libswresample " + version_text(vr) + ")";
            continue;
        }
        got.abi = row;
        got.version = "FFmpeg " + std::string(row.release) + " (libavformat " + version_text(vf) + ")";
        got.path = fpath;
        got.av_log_set_level(ff::kLogQuiet);
        out = got;
        return true;
    }
    why = !last_err.empty() ? last_err : "no FFmpeg audio libraries found (tried " + tried + ")";
    return false;
}

const FfmpegAudio* ffmpeg_audio(std::string& why) {
    static std::once_flag once;
    static FfmpegAudio lib;
    static std::string reason;
    static bool ok = false;
    std::call_once(once, [] {
        ok = load_ffmpeg_audio({std::begin(kAudioAbiRows), std::end(kAudioAbiRows)}, lib, reason);
    });
    if (!ok) why = reason;
    return ok ? &lib : nullptr;
}

std::string audio_ffmpeg_line() {
    std::string why;
    const FfmpegAudio* f = ffmpeg_audio(why);
    return f != nullptr ? "AUDIO_FFMPEG on " + f->version + (f->path.empty() ? "" : " from " + f->path)
                        : "AUDIO_FFMPEG off " + why;
}

bool decode_audio_ffmpeg(const std::string& path, int target_rate, std::vector<float>& out_samples,
                         int& out_rate, std::string& err) {
    const FfmpegAudio* api = ffmpeg_audio(err);
    if (api == nullptr) return false;
    AudioDecodeState st(*api);
    if (!st.open(path, target_rate, err)) return false;

    out_samples.clear();
    for (;;) {
        const int rr = api->av_read_frame(st.fmt, st.pkt);
        if (rr < 0) break;
        if (ff::field<int>(st.pkt, ff::kPacketStreamIndex) == st.stream_index) {
            const int sr = api->avcodec_send_packet(st.cc, st.pkt);
            api->av_packet_unref(st.pkt);
            if (sr < 0 && sr != ff::kErrorEagain) {
                err = "FFmpeg audio packet error: " + api->error_text(sr);
                return false;
            }
            if (!st.drain_frames(out_samples, err)) return false;
        } else {
            api->av_packet_unref(st.pkt);
        }
    }
    api->avcodec_send_packet(st.cc, nullptr);
    if (!st.drain_frames(out_samples, err)) return false;
    if (st.swr != nullptr) {
        // Flush resampler delay buffer
        while (true) {
            const size_t before = out_samples.size();
            if (!st.append_converted(nullptr, 0, out_samples, err)) return false;
            if (out_samples.size() == before) break;
        }
    }
    out_rate = st.out_rate;
    if (out_samples.empty()) {
        err = "FFmpeg decoded zero audio samples from " + path;
        return false;
    }
    return true;
}

}  // namespace basalt::audio
