// A provider compiled against the previous backend ABI. Only its version is
// valid for the new loader to inspect; its remaining interface is absent.
#if defined(_WIN32)
#define TEST_EXPORT __declspec(dllexport)
#else
#define TEST_EXPORT __attribute__((visibility("default")))
#endif

TEST_EXPORT void * ggml_backend_init(void) {
    static struct { int api_version; } old_registry = { 3 };
    return &old_registry;
}
