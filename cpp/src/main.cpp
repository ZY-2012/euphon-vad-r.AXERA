#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "euphon.hpp"
#include "logic.hpp"
#include "wav.hpp"

static const char* kUsage =
    "Usage: %s --model <path> <user.wav> [--agent <agent.wav>] [--config <models/config.json>]\n"
    "          [--bench N] [--summary] [--rate low|medium|high|off] [--speech-prob]\n";

static bool parse_thresholds(const std::string& path, ev::LogicConfig& cfg) {
    std::ifstream f(path);
    if (!f) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto get = [&](const char* key, double& out) -> bool {
        auto p = s.find(std::string("\"") + key + "\"");
        if (p == std::string::npos) return false;
        p = s.find(':', p);
        if (p == std::string::npos) return false;
        char* end = nullptr;
        out = std::strtod(s.c_str() + p + 1, &end);
        return end != s.c_str() + p + 1;
    };
    double v;
    if (get("eot_threshold", v)) cfg.eot_threshold = static_cast<float>(v);
    if (get("eot_min_silence_ms", v)) cfg.eot_min_silence_ms = static_cast<int>(std::lround(v));
    if (get("barge_threshold", v)) cfg.barge_threshold = static_cast<float>(v);
    if (get("bc_threshold", v)) cfg.bc_threshold = static_cast<float>(v);
    return true;
}

int main(int argc, char** argv) {
    std::string model_path = "models/euphon-vad-r.axmodel";
    std::string config_path, user_path, agent_path, rate_override;
    int bench = 1;
    bool summary = false;
    ev::LogicConfig lcfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, kUsage, argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--config") config_path = next();
        else if (a == "--agent") agent_path = next();
        else if (a == "--user") user_path = next();
        else if (a == "--bench") bench = std::stoi(next());
        else if (a == "--rate") rate_override = next();
        else if (a == "--summary") summary = true;
        else if (a == "--speech-prob") lcfg.emit_speech_prob = true;
        else if (a == "-h" || a == "--help") {
            std::fprintf(stdout, kUsage, argv[0]);
            return 0;
        } else if (!a.empty() && a[0] != '-' && user_path.empty()) {
            user_path = a;
        } else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            std::fprintf(stderr, kUsage, argv[0]);
            return 2;
        }
    }
    if (user_path.empty()) {
        std::fprintf(stderr, kUsage, argv[0]);
        return 2;
    }
    if (!config_path.empty()) parse_thresholds(config_path, lcfg);
    if (!rate_override.empty()) lcfg.reaction_rate = rate_override;

    ev::Wav user_wav, agent_wav;
    if (!ev::read_wav(user_path, user_wav)) return 1;
    if (!agent_path.empty()) {
        if (!ev::read_wav(agent_path, agent_wav)) return 1;
    }
    const size_t n = std::max(user_wav.samples.size(), agent_wav.samples.size());
    user_wav.samples.resize(n, 0.f);
    agent_wav.samples.resize(n, 0.f);
    const size_t frames = n / 320;

    ev::Euphon model;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!model.load(model_path)) return 1;
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    ev::EventLogic logic(lcfg);
    std::vector<std::string> final_events;
    std::map<std::string, int> counts;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < bench; ++rep) {
        model.reset_state();
        logic.reset();
        int agent_hang = 0;
        final_events.clear();
        if (rep == 0) counts.clear();
        for (size_t fi = 0; fi < frames; ++fi) {
            const float* u = user_wav.samples.data() + fi * 320;
            const float* a = agent_wav.samples.data() + fi * 320;
            ev::FrameOut fo;
            if (!model.run_frame(u, a, fo)) {
                std::fprintf(stderr, "inference failed at frame %zu\n", fi);
                return 1;
            }
            double sq = 0.0;
            for (int i = 0; i < 320; ++i) sq += static_cast<double>(a[i]) * a[i];
            const double db = 10.0 * std::log10(sq / 320.0 + 1e-12);
            if (db > -50.0) agent_hang = 10;
            else agent_hang = std::max(0, agent_hang - 1);
            for (const auto& e : logic.step(fo, agent_hang > 0)) {
                const std::string js = e.to_json();
                final_events.push_back(js);
                if (rep == 0) counts[e.type] += 1;
            }
        }
    }
    const double total_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double dur = static_cast<double>(n) / 16000.0;
    const double avg_s = total_s / std::max(1, bench);
    std::string base = model_path;
    auto slash = base.find_last_of('/');
    if (slash != std::string::npos) base = base.substr(slash + 1);
    std::fprintf(stderr,
                 "model=%s audio=%.3fs frames=%zu load=%.3fs time=%.4fs per_frame=%.3fms rtf=%.4f\n",
                 base.c_str(), dur, frames, load_s, avg_s,
                 avg_s * 1000.0 / static_cast<double>(std::max<size_t>(1, frames)), avg_s / dur);
    if (summary) {
        std::fprintf(stderr, "events: {");
        bool first = true;
        for (const auto& kv : counts) {
            if (!first) std::fprintf(stderr, ", ");
            first = false;
            std::fprintf(stderr, "\"%s\": %d", kv.first.c_str(), kv.second);
        }
        std::fprintf(stderr, "}\n");
    }
    for (const auto& js : final_events) std::printf("%s\n", js.c_str());
    return 0;
}
