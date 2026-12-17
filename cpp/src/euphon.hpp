#pragma once
// Euphon VAD-R AX650 C++ runtime: 46 inputs / 54 outputs, 44 explicit states kept in NPU buffers.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ax_model.hpp"

namespace ev {

struct FrameOut {
    float vad = 0.f, eot = 0.f, backchannel = 0.f, intensity = 0.f;
    float barge_in = 0.f, speech_rate = 0.f;
    float concept[7] = {0};
    float tone[3] = {0};
    float para[4] = {0};
    float vap[8] = {0};
};

class Euphon {
public:
    bool load(const std::string& path) {
        if (!model_.load(path)) return false;
        auto need_in = [&](const char* name) {
            int idx = model_.input_index(name);
            if (idx < 0) std::fprintf(stderr, "missing input %s\n", name);
            return idx;
        };
        auto need_out = [&](const char* name) {
            int idx = model_.output_index(name);
            if (idx < 0) std::fprintf(stderr, "missing output %s\n", name);
            return idx;
        };
        idx_user_ = need_in("user_chunk");
        idx_agent_ = need_in("agent_chunk");
        idx_vad_ = need_out("vad");
        idx_eot_ = need_out("eot");
        idx_backchannel_ = need_out("backchannel");
        idx_concept_ = need_out("concept");
        idx_intensity_ = need_out("intensity");
        idx_tone_ = need_out("tone");
        idx_barge_ = need_out("barge_in");
        idx_para_ = need_out("para");
        idx_speech_rate_ = need_out("speech_rate");
        idx_vap_ = need_out("vap");
        if (idx_user_ < 0 || idx_agent_ < 0 || idx_vad_ < 0 || idx_eot_ < 0 ||
            idx_backchannel_ < 0 || idx_concept_ < 0 || idx_intensity_ < 0 ||
            idx_tone_ < 0 || idx_barge_ < 0 || idx_para_ < 0 ||
            idx_speech_rate_ < 0 || idx_vap_ < 0)
            return false;
        const size_t ubytes = static_cast<size_t>(model_.in_size(idx_user_));
        const size_t abytes = static_cast<size_t>(model_.in_size(idx_agent_));
        if (ubytes < 320 * sizeof(float) || abytes < 320 * sizeof(float)) {
            std::fprintf(stderr, "audio input buffer too small\n");
            return false;
        }
        pairs_.clear();
        for (AX_U32 i = 0; i < model_.num_inputs(); ++i) {
            std::string name = model_.input_name(i);
            if (name.rfind("in_", 0) != 0) continue;
            std::string oname = "out_" + name.substr(3);
            int oi = model_.output_index(oname);
            if (oi < 0) {
                std::fprintf(stderr, "missing state output %s\n", oname.c_str());
                return false;
            }
            pairs_.push_back({oi, static_cast<int>(i),
                              std::min<size_t>(model_.out_size(oi), model_.in_size(static_cast<int>(i)))});
        }
        if (pairs_.empty()) {
            std::fprintf(stderr, "model has no state tensors\n");
            return false;
        }
        reset_state();
        return true;
    }

    void reset_state() {
        for (auto& p : pairs_) {
            std::memset(model_.in_vir(p.in_idx), 0, p.bytes);
        }
        model_.flush_inputs();
    }

    bool run_frame(const float* user, const float* agent, FrameOut& out) {
        std::memcpy(model_.in_vir(idx_user_), user, 320 * sizeof(float));
        std::memcpy(model_.in_vir(idx_agent_), agent, 320 * sizeof(float));
        model_.flush_inputs();
        if (!model_.run()) return false;
        for (auto& p : pairs_) {
            std::memcpy(model_.in_vir(p.in_idx), model_.out_vir(p.out_idx), p.bytes);
        }
        auto rd = [&](int oi, float* dst, size_t n) {
            std::memcpy(dst, model_.out_vir(oi), n * sizeof(float));
        };
        rd(idx_vad_, &out.vad, 1);
        rd(idx_eot_, &out.eot, 1);
        rd(idx_backchannel_, &out.backchannel, 1);
        rd(idx_concept_, out.concept, 7);
        rd(idx_intensity_, &out.intensity, 1);
        rd(idx_tone_, out.tone, 3);
        rd(idx_barge_, &out.barge_in, 1);
        rd(idx_para_, out.para, 4);
        rd(idx_speech_rate_, &out.speech_rate, 1);
        rd(idx_vap_, out.vap, 8);
        return true;
    }

private:
    struct StatePair {
        int out_idx;
        int in_idx;
        size_t bytes;
    };
    AxModel model_;
    int idx_user_ = -1, idx_agent_ = -1;
    int idx_vad_ = -1, idx_eot_ = -1, idx_backchannel_ = -1, idx_concept_ = -1;
    int idx_intensity_ = -1, idx_tone_ = -1, idx_barge_ = -1, idx_para_ = -1;
    int idx_speech_rate_ = -1, idx_vap_ = -1;
    std::vector<StatePair> pairs_;
};

}  // namespace ev
