#pragma once
// Port of python/euphon_vadr_ax/logic.py + events.py (20 ms frame event logic).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "euphon.hpp"

namespace ev {

constexpr double kFrameS = 0.02;
static const char* kConcepts[7] = {
    "continuer", "agreement", "understanding", "surprise",
    "empathy", "laugh_along", "thinking",
};
static const char* kParaSignals[4] = {
    "user_laugh", "raised_voice", "whisper", "filled_pause",
};

struct LogicConfig {
    float vad_on = 0.5f;
    float vad_off = 0.35f;
    int vad_min_on_ms = 60;
    int vad_min_off_ms = 160;
    float eot_threshold = 0.57f;
    int eot_min_silence_ms = 200;
    int eot_max_silence_ms = 2500;
    float barge_threshold = 0.7f;
    int barge_min_ms = 200;
    float bc_threshold = 0.5f;
    float bc_min_gap_s = 1.5f;
    std::string reaction_rate = "medium";
    int filler_after_ms = 700;
    float para_threshold = 0.5f;
    int para_min_ms = 100;
    bool emit_speech_prob = false;

    int frames(double ms) const {
        int n = static_cast<int>(std::lround(ms / 1000.0 / kFrameS));
        return n < 1 ? 1 : n;
    }
};

inline double round3(double x) { return std::round(x * 1000.0) / 1000.0; }

inline std::string fmt_num(double x) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.3f", x);
    std::string s(buf);
    auto pos = s.find('.');
    if (pos != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0") s = "0";
    if (s.find('.') == std::string::npos) s += ".0";
    return s;
}

struct Event {
    double t;
    std::string type;
    std::vector<std::pair<std::string, std::string>> data;  // preformatted JSON values
    std::string to_json() const {
        std::string s = "{\"t\": " + fmt_num(round3(t)) + ", \"type\": \"" + type + "\"";
        for (const auto& kv : data) s += ", \"" + kv.first + "\": " + kv.second;
        s += "}";
        return s;
    }
};

class EventLogic {
public:
    explicit EventLogic(const LogicConfig& cfg = LogicConfig()) : cfg_(cfg) {}
    void reset() { s_ = State{}; }
    std::vector<Event> step(const FrameOut& p, bool agent_active) {
        auto& c = cfg_;
        auto& s = s_;
        s.t += 1;
        const double now = s.t * kFrameS;
        std::vector<Event> out;
        auto add_num = [&](const char* type, const char* key, double val) {
            Event e{now, type, {}};
            e.data.push_back({key, fmt_num(round3(val))});
            out.push_back(e);
        };
        auto add_str = [&](const char* type, const char* key, const char* val) {
            Event e{now, type, {}};
            e.data.push_back({key, std::string("\"") + val + "\""});
            out.push_back(e);
        };

        if (c.emit_speech_prob) add_num("speech_prob", "p", p.vad);

        bool started = false, ended = false;
        if (!s.in_speech) {
            s.on_count = (p.vad >= c.vad_on) ? s.on_count + 1 : 0;
            if (s.on_count == 1) s.onset = s.t - 1;
            if (s.on_count >= c.frames(c.vad_min_on_ms)) {
                s.in_speech = true; s.off_count = 0; started = true;
                add_num("speech_start", "onset", s.onset * kFrameS);
            }
        } else {
            s.off_count = (p.vad < c.vad_off) ? s.off_count + 1 : 0;
            if (s.off_count == 1) s.offset = s.t - 1;
            if (s.off_count >= c.frames(c.vad_min_off_ms)) {
                s.in_speech = false; s.on_count = 0; ended = true;
                add_num("speech_end", "offset", s.offset * kFrameS);
            }
        }

        if (started) {
            if (agent_active) {
                s.overlap = true; s.overlap_hits = 0; s.overlap_decided = false;
            } else {
                s.turn_open = true;
                s.awaiting_agent = false;
            }
        }
        if (s.overlap && !s.overlap_decided) {
            if (!agent_active) {
                s.overlap = false; s.turn_open = true;
            } else if (s.in_speech) {
                s.overlap_hits = (p.barge_in >= c.barge_threshold) ? s.overlap_hits + 1 : 0;
                if (s.overlap_hits >= c.frames(c.barge_min_ms)) {
                    s.overlap_decided = true; s.turn_open = true;
                    add_num("barge_in", "onset", s.onset * kFrameS);
                }
            }
            if (ended && !s.overlap_decided) {
                s.overlap = false;
                add_num("user_backchannel", "onset", s.onset * kFrameS);
            }
        }
        if (s.overlap && s.overlap_decided && ended) s.overlap = false;

        if (s.turn_open && !s.in_speech && !s.overlap) {
            const double silence_ms = (s.t - s.offset) * kFrameS * 1000.0;
            if (silence_ms >= c.eot_min_silence_ms &&
                (p.eot >= c.eot_threshold || silence_ms >= c.eot_max_silence_ms)) {
                const bool is_model = p.eot >= c.eot_threshold;
                const char* reason = is_model ? "model" : "silence_timeout";
                s.turn_open = false; s.turn_closed_at = s.t; s.awaiting_agent = true;
                Event e{now, "end_of_turn", {}};
                e.data.push_back({"probability", fmt_num(round3(p.eot))});
                e.data.push_back({"reason", std::string("\"") + reason + "\""});
                out.push_back(e);
            }
        }

        if (c.reaction_rate != "off" && s.turn_open && !agent_active && !s.overlap &&
            now - s.last_bc >= c.bc_min_gap_s) {
            double scale = 1.0;
            if (c.reaction_rate == "low") scale = 1.25;
            else if (c.reaction_rate == "high") scale = 0.8;
            const double th = std::min(0.99, static_cast<double>(c.bc_threshold) * scale);
            if (p.backchannel >= th) {
                double concepts[7];
                for (int i = 0; i < 7; ++i) concepts[i] = p.concept[i];
                concepts[6] = -1.0;  // thinking is the filler event
                int best = 0;
                for (int i = 1; i < 7; ++i)
                    if (concepts[i] > concepts[best]) best = i;
                Event e{now, "backchannel", {}};
                e.data.push_back({"concept", std::string("\"") + kConcepts[best] + "\""});
                e.data.push_back({"probability", fmt_num(round3(p.backchannel))});
                out.push_back(e);
                s.last_bc = now;
            }
        }

        if (s.awaiting_agent) {
            if (agent_active || s.in_speech) {
                s.awaiting_agent = false;
            } else if ((s.t - s.turn_closed_at) * kFrameS * 1000.0 >= c.filler_after_ms) {
                s.awaiting_agent = false;
                add_str("filler", "concept", "thinking");
            }
        }

        for (int i = 0; i < 4; ++i) {
            if (p.para[i] >= c.para_threshold) {
                s.para_count[i] += 1;
                if (!s.para_on[i] && s.para_count[i] >= c.frames(c.para_min_ms)) {
                    s.para_on[i] = true;
                    add_num(kParaSignals[i], "probability", p.para[i]);
                }
            } else {
                s.para_count[i] = 0;
                s.para_on[i] = false;
            }
        }
        return out;
    }

private:
    struct State {
        int t = 0;
        bool in_speech = false;
        int on_count = 0;
        int off_count = 0;
        int onset = 0;
        int offset = 0;
        bool turn_open = false;
        int turn_closed_at = -1;
        bool overlap = false;
        int overlap_hits = 0;
        bool overlap_decided = false;
        double last_bc = -1e9;
        bool awaiting_agent = false;
        bool para_on[4] = {false, false, false, false};
        int para_count[4] = {0, 0, 0, 0};
    };
    LogicConfig cfg_;
    State s_;
};

}  // namespace ev
