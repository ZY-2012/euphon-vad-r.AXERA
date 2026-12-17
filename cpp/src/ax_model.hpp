#pragma once
// Minimal AX_ENGINE wrapper for Euphon VAD-R (float32 inputs/outputs, direct buffer I/O).
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "ax_engine_api.h"
#include "ax_engine_type.h"
#include "ax_sys_api.h"

namespace ev {

inline bool ax_runtime_init() {
    static bool done = false;
    if (done) return true;
    if (AX_SYS_Init() != 0) {
        std::fprintf(stderr, "AX_SYS_Init failed\n");
        return false;
    }
    AX_ENGINE_NPU_ATTR_T attr;
    std::memset(&attr, 0, sizeof(attr));
    attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
    if (AX_ENGINE_Init(&attr) != 0) {
        std::fprintf(stderr, "AX_ENGINE_Init failed\n");
        return false;
    }
    done = true;
    return true;
}

class AxModel {
public:
    AxModel() = default;
    ~AxModel() { unload(); }
    AxModel(const AxModel&) = delete;
    AxModel& operator=(const AxModel&) = delete;

    bool load(const std::string& path) {
        if (!ax_runtime_init()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "cannot open model %s\n", path.c_str());
            return false;
        }
        f.seekg(0, std::ios::end);
        const size_t n = static_cast<size_t>(f.tellg());
        f.seekg(0, std::ios::beg);
        data_.resize(n);
        if (!f.read(data_.data(), static_cast<std::streamsize>(n))) {
            std::fprintf(stderr, "cannot read model %s\n", path.c_str());
            return false;
        }
        AX_ENGINE_HANDLE_EXTRA_T extra;
        std::memset(&extra, 0, sizeof(extra));
        extra.pName = const_cast<AX_S8*>(reinterpret_cast<const AX_S8*>("euphon_vadr"));
        if (AX_ENGINE_CreateHandleV2(&handle_, data_.data(), static_cast<AX_U32>(n), &extra) != 0 ||
            !handle_) {
            std::fprintf(stderr, "AX_ENGINE_CreateHandleV2 failed: %s\n", path.c_str());
            return false;
        }
        if (AX_ENGINE_CreateContextV2(handle_, &context_) != 0 || !context_) {
            std::fprintf(stderr, "AX_ENGINE_CreateContextV2 failed: %s\n", path.c_str());
            return false;
        }
        if (AX_ENGINE_GetIOInfo(handle_, &info_) != 0 || !info_) {
            std::fprintf(stderr, "AX_ENGINE_GetIOInfo failed: %s\n", path.c_str());
            return false;
        }
        io_ = new AX_ENGINE_IO_T;
        std::memset(io_, 0, sizeof(*io_));
        io_->pInputs = new AX_ENGINE_IO_BUFFER_T[info_->nInputSize];
        io_->pOutputs = new AX_ENGINE_IO_BUFFER_T[info_->nOutputSize];
        std::memset(io_->pInputs, 0, sizeof(AX_ENGINE_IO_BUFFER_T) * info_->nInputSize);
        std::memset(io_->pOutputs, 0, sizeof(AX_ENGINE_IO_BUFFER_T) * info_->nOutputSize);
        io_->nInputSize = info_->nInputSize;
        io_->nOutputSize = info_->nOutputSize;
        for (AX_U32 i = 0; i < info_->nInputSize; ++i) {
            auto& b = io_->pInputs[i];
            b.nSize = info_->pInputs[i].nSize;
            if (AX_SYS_MemAllocCached(reinterpret_cast<AX_U64*>(&b.phyAddr), &b.pVirAddr, b.nSize,
                                      128, reinterpret_cast<const AX_S8*>("euphon")) != 0)
                return false;
            std::memset(b.pVirAddr, 0, b.nSize);
            in_index_[info_->pInputs[i].pName] = static_cast<int>(i);
        }
        for (AX_U32 i = 0; i < info_->nOutputSize; ++i) {
            auto& b = io_->pOutputs[i];
            b.nSize = info_->pOutputs[i].nSize;
            if (AX_SYS_MemAllocCached(reinterpret_cast<AX_U64*>(&b.phyAddr), &b.pVirAddr, b.nSize,
                                      128, reinterpret_cast<const AX_S8*>("euphon")) != 0)
                return false;
            out_index_[info_->pOutputs[i].pName] = static_cast<int>(i);
        }
        return true;
    }

    int input_index(const std::string& name) const {
        auto it = in_index_.find(name);
        return it == in_index_.end() ? -1 : it->second;
    }
    int output_index(const std::string& name) const {
        auto it = out_index_.find(name);
        return it == out_index_.end() ? -1 : it->second;
    }
    AX_U32 in_size(int idx) const { return io_->pInputs[idx].nSize; }
    AX_U32 out_size(int idx) const { return io_->pOutputs[idx].nSize; }
    void* in_vir(int idx) const { return io_->pInputs[idx].pVirAddr; }
    void* out_vir(int idx) const { return io_->pOutputs[idx].pVirAddr; }
    AX_U32 num_inputs() const { return info_->nInputSize; }
    AX_U32 num_outputs() const { return info_->nOutputSize; }
    const char* input_name(AX_U32 i) const { return info_->pInputs[i].pName; }
    const char* output_name(AX_U32 i) const { return info_->pOutputs[i].pName; }

    void flush_inputs() {
        for (AX_U32 i = 0; i < info_->nInputSize; ++i) {
            auto& b = io_->pInputs[i];
            AX_SYS_MflushCache(b.phyAddr, b.pVirAddr, b.nSize);
        }
    }
    void invalidate_outputs() {
        for (AX_U32 i = 0; i < info_->nOutputSize; ++i) {
            auto& b = io_->pOutputs[i];
            AX_SYS_MinvalidateCache(b.phyAddr, b.pVirAddr, b.nSize);
        }
    }
    bool run() {
        if (AX_ENGINE_RunSyncV2(handle_, context_, io_) != 0) return false;
        invalidate_outputs();
        return true;
    }

private:
    void unload() {
        if (io_) {
            for (AX_U32 i = 0; i < io_->nInputSize; ++i)
                if (io_->pInputs[i].pVirAddr)
                    AX_SYS_MemFree(io_->pInputs[i].phyAddr, io_->pInputs[i].pVirAddr);
            for (AX_U32 i = 0; i < io_->nOutputSize; ++i)
                if (io_->pOutputs[i].pVirAddr)
                    AX_SYS_MemFree(io_->pOutputs[i].phyAddr, io_->pOutputs[i].pVirAddr);
            delete[] io_->pInputs;
            delete[] io_->pOutputs;
            delete io_;
            io_ = nullptr;
        }
        if (handle_) {
            AX_ENGINE_DestroyHandle(handle_);
            handle_ = nullptr;
        }
    }

    void* handle_ = nullptr;
    void* context_ = nullptr;
    AX_ENGINE_IO_INFO_T* info_ = nullptr;
    AX_ENGINE_IO_T* io_ = nullptr;
    std::vector<char> data_;
    std::map<std::string, int> in_index_;
    std::map<std::string, int> out_index_;
};

}  // namespace ev
