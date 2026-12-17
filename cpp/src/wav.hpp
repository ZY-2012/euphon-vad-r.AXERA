#pragma once
// Minimal WAV reader: PCM8/16/24/32 + float32, mono downmix, linear resample to 16 kHz.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ev {

struct Wav {
    int sample_rate = 16000;
    int channels = 1;
    std::vector<float> samples;
};

namespace wav_detail {
inline uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
inline uint32_t rd32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
}  // namespace wav_detail

inline bool read_wav(const std::string& path, Wav& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open wav %s\n", path.c_str());
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) { std::fclose(f); return false; }
    std::fclose(f);
    if (buf.size() < 12 || std::memcmp(buf.data(), "RIFF", 4) != 0 ||
        std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        std::fprintf(stderr, "not a RIFF/WAVE file: %s\n", path.c_str());
        return false;
    }
    int fmt = 0, channels = 0, rate = 0, bits = 0;
    const uint8_t* data = nullptr;
    size_t data_size = 0, pos = 12;
    while (pos + 8 <= buf.size()) {
        const char* id = reinterpret_cast<const char*>(buf.data() + pos);
        uint32_t csz = wav_detail::rd32(buf.data() + pos + 4);
        const uint8_t* body = buf.data() + pos + 8;
        if (pos + 8 + csz > buf.size()) csz = static_cast<uint32_t>(buf.size() - pos - 8);
        if (std::memcmp(id, "fmt ", 4) == 0 && csz >= 16) {
            fmt = wav_detail::rd16(body);
            channels = wav_detail::rd16(body + 2);
            rate = static_cast<int>(wav_detail::rd32(body + 4));
            bits = wav_detail::rd16(body + 14);
        } else if (std::memcmp(id, "data", 4) == 0) {
            data = body;
            data_size = csz;
        }
        pos += 8 + csz + (csz & 1);
    }
    if (!data || channels <= 0 || rate <= 0 || bits <= 0) {
        std::fprintf(stderr, "wav missing fmt/data: %s\n", path.c_str());
        return false;
    }
    const int bytes = bits / 8;
    const size_t n = data_size / (static_cast<size_t>(bytes) * channels);
    out.channels = channels;
    out.sample_rate = rate;
    out.samples.assign(n, 0.f);
    for (size_t i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int c = 0; c < channels; ++c) {
            const uint8_t* p = data + (i * channels + c) * bytes;
            double v = 0.0;
            if (fmt == 3 && bits == 32) {
                float fv;
                std::memcpy(&fv, p, 4);
                v = fv;
            } else if (bits == 16) {
                v = int16_t(wav_detail::rd16(p)) / 32768.0;
            } else if (bits == 24) {
                int32_t s = (int32_t(p[0]) << 8) | (int32_t(p[1]) << 16) | (int32_t(p[2]) << 24);
                v = (s >> 8) / 8388608.0;
            } else if (bits == 32) {
                v = int32_t(wav_detail::rd32(p)) / 2147483648.0;
            } else if (bits == 8) {
                v = (int(p[0]) - 128) / 128.0;
            }
            acc += v;
        }
        out.samples[i] = static_cast<float>(acc / channels);
    }
    if (out.sample_rate != 16000 && out.samples.size() > 1) {
        const size_t on = static_cast<size_t>(
            std::llround(static_cast<double>(out.samples.size()) * 16000.0 / out.sample_rate));
        std::vector<float> y(on, 0.f);
        const double step = static_cast<double>(out.sample_rate) / 16000.0;
        for (size_t i = 0; i < on; ++i) {
            const double t = i * step;
            const size_t j = static_cast<size_t>(t);
            const double frac = t - j;
            const float a = out.samples[std::min(j, out.samples.size() - 1)];
            const float b = out.samples[std::min(j + 1, out.samples.size() - 1)];
            y[i] = static_cast<float>(a + (b - a) * frac);
        }
        out.samples.swap(y);
        out.sample_rate = 16000;
    }
    return true;
}

}  // namespace ev
