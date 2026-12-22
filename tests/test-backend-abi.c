#include "ggml-backend.h"

#include <stdio.h>

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    FILE * old_plugin = fopen(argv[1], "rb");
    if (!old_plugin) return 2;
    fclose(old_plugin);
    if (ggml_backend_load(argv[1]) != NULL) {
        fprintf(stderr, "previous backend ABI was accepted\n");
        return 1;
    }
    if (ggml_backend_load(argv[2]) == NULL) {
        fprintf(stderr, "current CPU backend ABI was rejected\n");
        return 1;
    }
    return 0;
}
