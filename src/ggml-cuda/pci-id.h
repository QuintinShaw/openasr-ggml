#pragma once

#include "ggml-backend.h"
#include <cstdint>
#include <cstring>

// CUDA uses a four-digit PCI domain. NVML may include four more leading
// zeroes. Match the full address, including function, before using the ID.
static inline uint32_t ggml_cuda_pci_vendor_from_nvml(
        const char * cuda_bus, const char * nvml_bus, uint32_t pci_device_id) {
    if (nvml_bus && std::strlen(nvml_bus) == 16 && std::strncmp(nvml_bus, "0000", 4) == 0) {
        nvml_bus += 4;
    }
    uint8_t cuda_id[16], nvml_id[16];
    if (!ggml_backend_memory_encode_pci_bdf_v1(cuda_bus, cuda_id) ||
        !ggml_backend_memory_encode_pci_bdf_v1(nvml_bus, nvml_id) ||
        std::memcmp(cuda_id, nvml_id, sizeof(cuda_id)) != 0) {
        return 0;
    }
    // nvmlPciInfo_t::pciDeviceId combines the device and vendor IDs.
    const uint32_t vendor_id = pci_device_id & 0xffffu;
    // A non-NVIDIA identity from NVML contradicts the CUDA provider.
    return vendor_id == 0x10deu ? vendor_id : 0;
}
