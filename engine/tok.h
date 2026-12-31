// Native tokenizer / chat template / image preprocessing (toks). See tok.c.
#pragma once
#include <stddef.h>
int tok_open(const char *hf_dir);          // <hf_dir>/tokenizer.json
int tok_img_open(const char *hf_dir);      // <hf_dir>/preprocessor_config.json
int *tok_encode(const char *text, size_t len, int *n);
char *tok_decode(const int *ids, int n, size_t *len);
void tok_stream_begin(void);
size_t tok_stream_push(int id, const char **out);
size_t tok_stream_end(const char **out);
// sys_end/usr_end (may be NULL): byte offsets just before the image/user text and just after the user text.
char *tok_chat(const char *system, const char *user_text, int n_img_tokens, int enable_thinking, size_t *sys_end, size_t *usr_end);
// PNG/JPEG -> resized CHW f32 [3][H][W] (HF processor equivalent); *ntok = image tokens; *normalized: see tok.c
float *tok_image(const char *path, int *H, int *W, int *ntok, int *normalized);
