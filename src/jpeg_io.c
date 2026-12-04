#include "jpeg_io.h"

#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <jpeglib.h>

struct jpeg_error {
    struct jpeg_error_mgr manager;
    jmp_buf jump;
    char* message;
    size_t message_size;
};

struct jpeg_state {
    struct jpeg_decompress_struct decoder;
    struct jpeg_error error;
    FILE* file;
    unsigned char* pixels;
    int created;
};

static void fail_jpeg(j_common_ptr common) {
    struct jpeg_error* error = (struct jpeg_error*)common->err;
    char message[JMSG_LENGTH_MAX];
    (*common->err->format_message)(common, message);
    if (error->message_size) snprintf(error->message, error->message_size, "%s", message);
    longjmp(error->jump, 1);
}

static void jpeg_message(j_common_ptr common, int level) {
    if (level < 0) fail_jpeg(common);
}

static void cleanup_jpeg(struct jpeg_state* state) {
    if (state->created) jpeg_destroy_decompress(&state->decoder);
    if (state->file) fclose(state->file);
    free(state->pixels);
    free(state);
}

int fusion_read_jpeg(const char* path, unsigned char** pixels, size_t* width,
                     size_t* height, char* error, size_t error_size) {
    struct jpeg_state* state = (struct jpeg_state*)calloc(1, sizeof(*state));
    if (!state) {
        if (error_size) snprintf(error, error_size, "Out of memory");
        return 0;
    }
    state->error.message = error;
    state->error.message_size = error_size;
    state->decoder.err = jpeg_std_error(&state->error.manager);
    state->error.manager.error_exit = fail_jpeg;
    state->error.manager.emit_message = jpeg_message;
    if (setjmp(state->error.jump)) {
        cleanup_jpeg(state);
        return 0;
    }
    state->file = fopen(path, "rb");
    if (!state->file) {
        if (error_size) snprintf(error, error_size, "Cannot open JPEG for reading");
        cleanup_jpeg(state);
        return 0;
    }
    jpeg_create_decompress(&state->decoder);
    state->created = 1;
    jpeg_stdio_src(&state->decoder, state->file);
    jpeg_read_header(&state->decoder, TRUE);
    if (state->decoder.data_precision != 8 ||
        (state->decoder.jpeg_color_space != JCS_RGB &&
         state->decoder.jpeg_color_space != JCS_YCbCr &&
         state->decoder.jpeg_color_space != JCS_GRAYSCALE)) {
        if (error_size) snprintf(error, error_size, "Only 8-bit RGB, YCbCr, or grayscale JPEG is supported");
        cleanup_jpeg(state);
        return 0;
    }
    state->decoder.out_color_space = JCS_RGB;
    jpeg_start_decompress(&state->decoder);
    size_t w = state->decoder.output_width;
    size_t h = state->decoder.output_height;
    if (w == 0 || h == 0 || w > SIZE_MAX / 3 || h > SIZE_MAX / (w * 3) ||
        state->decoder.output_components != 3) {
        if (error_size) snprintf(error, error_size, "Invalid JPEG dimensions or output format");
        cleanup_jpeg(state);
        return 0;
    }
    state->pixels = (unsigned char*)malloc(w * h * 3);
    if (!state->pixels) {
        if (error_size) snprintf(error, error_size, "Out of memory");
        cleanup_jpeg(state);
        return 0;
    }
    while (state->decoder.output_scanline < h) {
        JSAMPROW row = state->pixels + (size_t)state->decoder.output_scanline * w * 3;
        jpeg_read_scanlines(&state->decoder, &row, 1);
    }
    jpeg_finish_decompress(&state->decoder);
    *pixels = state->pixels;
    *width = w;
    *height = h;
    state->pixels = NULL;
    cleanup_jpeg(state);
    return 1;
}
