/* Fake libnvidia-ml.so.1 for test harnesses: reports one GPU with plenty of
 * memory, enough for the product's stub engine path to run without a real
 * NVIDIA driver. Not for production use. */
#include <string.h>
#include <stdint.h>

typedef int nvmlReturn_t;
typedef void *nvmlDevice_t;

#define NVML_SUCCESS 0
#define NVML_ERROR_INVALID_ARGUMENT 2
#define NVML_ERROR_NOT_SUPPORTED 3

typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

static int fake_device_marker;
#define FAKE_DEVICE ((nvmlDevice_t)&fake_device_marker)
#define FAKE_MEM_TOTAL (80ULL * 1024 * 1024 * 1024)
#define FAKE_MEM_USED  (1ULL * 1024 * 1024 * 1024)

nvmlReturn_t nvmlInit_v2(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlInitWithFlags(unsigned int flags) { (void)flags; return NVML_SUCCESS; }
nvmlReturn_t nvmlShutdown(void) { return NVML_SUCCESS; }

const char *nvmlErrorString(nvmlReturn_t result) {
    (void)result;
    return "fake nvml error";
}

nvmlReturn_t nvmlSystemGetDriverVersion(char *version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    strncpy(version, "580.00.00", length - 1);
    version[length - 1] = '\0';
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetNVMLVersion(char *version, unsigned int length) {
    if (!version || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    strncpy(version, "12.580.00", length - 1);
    version[length - 1] = '\0';
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion(int *version) {
    if (!version) return NVML_ERROR_INVALID_ARGUMENT;
    *version = 13000;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlSystemGetCudaDriverVersion_v2(int *version) {
    return nvmlSystemGetCudaDriverVersion(version);
}

nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int *deviceCount) {
    if (!deviceCount) return NVML_ERROR_INVALID_ARGUMENT;
    *deviceCount = 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    if (!device) return NVML_ERROR_INVALID_ARGUMENT;
    if (index != 0) return NVML_ERROR_INVALID_ARGUMENT;
    *device = FAKE_DEVICE;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int length) {
    if (device != FAKE_DEVICE || !name || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    strncpy(name, "Fake GPU 0", length - 1);
    name[length - 1] = '\0';
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    if (device != FAKE_DEVICE || !memory) return NVML_ERROR_INVALID_ARGUMENT;
    memory->total = FAKE_MEM_TOTAL;
    memory->used = FAKE_MEM_USED;
    memory->free = FAKE_MEM_TOTAL - FAKE_MEM_USED;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length) {
    if (device != FAKE_DEVICE || !uuid || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
    strncpy(uuid, "GPU-00000000-0000-0000-0000-000000000000", length - 1);
    uuid[length - 1] = '\0';
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, unsigned int sensorType, unsigned int *temp) {
    (void)sensorType;
    if (device != FAKE_DEVICE || !temp) return NVML_ERROR_INVALID_ARGUMENT;
    *temp = 45;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetTopologyCommonAncestor(nvmlDevice_t a, nvmlDevice_t b, unsigned int *path) {
    (void)a; (void)b;
    if (!path) return NVML_ERROR_INVALID_ARGUMENT;
    return NVML_ERROR_NOT_SUPPORTED;
}

nvmlReturn_t nvmlDeviceGetCudaComputeCapability(nvmlDevice_t device, int *major, int *minor) {
    if (device != FAKE_DEVICE || !major || !minor) return NVML_ERROR_INVALID_ARGUMENT;
    *major = 9;
    *minor = 0;
    return NVML_SUCCESS;
}
