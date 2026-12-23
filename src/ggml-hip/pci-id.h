#pragma once

#include <cstdint>

// HIP and DXGI can enumerate adapters in different orders. Never infer
// identity from a model name, an ordinal, or the provider alone.
static inline uint32_t ggml_hip_pci_vendor_from_dxgi(
        uint64_t hip_luid, uint64_t adapter_luid, uint32_t vendor_id, bool software) {
    return hip_luid != 0 && hip_luid == adapter_luid && !software && vendor_id == 0x1002u ? vendor_id : 0;
}

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#include <cstring>
#include <memory>
#include "../ggml-backend-dl.h"
#include <dxgi1_4.h>

static inline uint32_t ggml_hip_device_pci_vendor(const char (&hip_luid)[8]) {
    LUID luid = {};
    static_assert(sizeof(luid) == sizeof(hip_luid), "unexpected Windows LUID size");
    std::memcpy(&luid, hip_luid, sizeof(luid));
    if (luid.LowPart == 0 && luid.HighPart == 0) {
        return 0;
    }

    dl_handle_ptr dxgi(LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    const auto create = dxgi ? reinterpret_cast<decltype(&CreateDXGIFactory1)>(
        GetProcAddress(dxgi.get(), "CreateDXGIFactory1")) : nullptr;
    IDXGIFactory4 * factory = nullptr;
    if (!create || FAILED(create(IID_PPV_ARGS(&factory))) || !factory) {
        return 0;
    }
    IDXGIAdapter1 * adapter = nullptr;
    const HRESULT found = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
    factory->Release();
    if (FAILED(found) || !adapter) {
        return 0;
    }
    DXGI_ADAPTER_DESC1 desc = {};
    const HRESULT described = adapter->GetDesc1(&desc);
    adapter->Release();
    if (FAILED(described)) {
        return 0;
    }

    uint64_t requested, observed;
    std::memcpy(&requested, &luid, sizeof(requested));
    std::memcpy(&observed, &desc.AdapterLuid, sizeof(observed));
    return ggml_hip_pci_vendor_from_dxgi(requested, observed, desc.VendorId,
                                        (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0);
}
#endif
