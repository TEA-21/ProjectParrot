idf_component_register(
    SRCS
        "cLLM.c"
    INCLUDE_DIRS
        "."
)

# ---------------------------------------------------------------------------
# Embed model weights and tokenizer directly into the ESP32 SPI Flash image.
#
# The ESP-IDF build system exposes these as linker symbols that your C code
# can access without any file I/O:
#
#   extern const uint8_t model_bin_start[]     asm("_binary_model_bin_start");
#   extern const uint8_t model_bin_end[]       asm("_binary_model_bin_end");
#   extern const uint8_t tokenizer_bin_start[] asm("_binary_tokenizer_bin_start");
#   extern const uint8_t tokenizer_bin_end[]   asm("_binary_tokenizer_bin_end");
#
# The size of each blob is: (end - start) bytes.
# ---------------------------------------------------------------------------
target_add_binary_data(${COMPONENT_LIB} "data/model.bin"     BINARY)
target_add_binary_data(${COMPONENT_LIB} "data/tokenizer.bin" BINARY)
