/**
 * cLLM.c  —  Micro-SLM inference on ESP32 via internal SPI Flash
 * ================================================================
 * Architecture : llama2.c Transformer (Q8_0 quantised, Version 2 format)
 * Model        : ~1.3M parameter micro-SLM (dim=128, 4 layers, vocab=2048)
 * Flash layout : model.bin + tokenizer.bin embedded as linker symbols via
 *                target_add_binary_data() in main/CMakeLists.txt.
 *                No SPIFFS, no SD card, no file I/O required at runtime.
 *
 * The ESP-IDF toolchain converts each binary blob into an object file and
 * exposes four symbols per file:
 *
 *   _binary_<name>_start   — pointer to first byte in flash
 *   _binary_<name>_end     — pointer one byte past the last byte
 *
 * where <name> = filename with '.' and '-' replaced by '_'.
 *
 * Usage (UART prompt, 115200 baud):
 *   Flash, open a serial monitor, type a prompt ending with '\n'.
 *   The model generates up to MAX_NEW_TOKENS tokens and prints them.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_heap_caps.h"

/* --------------------------------------------------------------------------
 * Flash-embedded binary symbols
 * These are generated automatically by target_add_binary_data() in
 * main/CMakeLists.txt.  The linker resolves them at link time; no file I/O
 * is needed at runtime.
 * -------------------------------------------------------------------------- */

/* Q8_0 quantised weights (model.bin, version-2 format, ~1.08 MB) */
extern const uint8_t _binary_model_bin_start[]     asm("_binary_model_bin_start");
extern const uint8_t _binary_model_bin_end[]       asm("_binary_model_bin_end");

/* Tokenizer vocabulary table (tokenizer.bin, ~25 KB) */
extern const uint8_t _binary_tokenizer_bin_start[] asm("_binary_tokenizer_bin_start");
extern const uint8_t _binary_tokenizer_bin_end[]   asm("_binary_tokenizer_bin_end");

static const char *TAG = "cLLM";

/* --------------------------------------------------------------------------
 * Inference parameters
 * -------------------------------------------------------------------------- */
#define MAX_NEW_TOKENS   64
#define TEMPERATURE      0.7f
#define TOP_K            20
#define PROMPT_DEFAULT   "<user> Hello! <bot>"

/* --------------------------------------------------------------------------
 * Global quantisation group size (set from header, used in matmul)
 * -------------------------------------------------------------------------- */
static int GS = 0;

/* --------------------------------------------------------------------------
 * Model structs (mirror runq.c)
 * -------------------------------------------------------------------------- */
typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} Config;

typedef struct {
    int8_t  *q;   /* quantised int8 values  */
    float   *s;   /* per-group scale factors */
} QuantizedTensor;

typedef struct {
    QuantizedTensor *q_tokens;           /* (vocab_size, dim) — quantised */
    float           *token_embedding_table; /* dequantised copy in DRAM    */
    float           *rms_att_weight;
    float           *rms_ffn_weight;
    QuantizedTensor *wq, *wk, *wv, *wo;
    QuantizedTensor *w1, *w2, *w3;
    float           *rms_final_weight;
    QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
    float *x, *xb, *xb2, *hb, *hb2;
    QuantizedTensor xq, hq;
    float *q, *k, *v;
    float *att;
    float *logits;
    float *key_cache;
    float *value_cache;
} RunState;

typedef struct {
    Config             config;
    TransformerWeights weights;
    RunState           state;
} Transformer;

/* --------------------------------------------------------------------------
 * Tokenizer structs
 * -------------------------------------------------------------------------- */
#define MAX_VOCAB 2048

typedef struct {
    char  *str;
    float  score;
} TokenEntry;

typedef struct {
    TokenEntry vocab[MAX_VOCAB];
    int        vocab_size;
    int        max_token_length;
} Tokenizer;

/* --------------------------------------------------------------------------
 * Memory helpers
 * -------------------------------------------------------------------------- */
static void *alloc_dram(size_t sz) {
    void *p = heap_caps_malloc(sz, MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    if (!p) {
        ESP_LOGE(TAG, "malloc failed for %u bytes", (unsigned)sz);
        abort();
    }
    return p;
}

/* --------------------------------------------------------------------------
 * QuantizedTensor pointer initialisation — walks the flash pointer
 * -------------------------------------------------------------------------- */
static QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
    QuantizedTensor *res = alloc_dram(n * sizeof(QuantizedTensor));
    for (int i = 0; i < n; i++) {
        res[i].q = (int8_t *)*ptr;
        *ptr = (int8_t *)*ptr + size_each;
        res[i].s = (float  *)*ptr;
        *ptr = (float  *)*ptr + size_each / GS;
    }
    return res;
}

/* --------------------------------------------------------------------------
 * Map transformer weights from flash pointer (no memcpy for weights)
 * -------------------------------------------------------------------------- */
static void memory_map_weights(TransformerWeights *w, Config *p,
                                void *ptr, uint8_t shared_classifier) {
    int head_size = p->dim / p->n_heads;
    float *fptr = (float *)ptr;

    w->rms_att_weight   = fptr; fptr += p->n_layers * p->dim;
    w->rms_ffn_weight   = fptr; fptr += p->n_layers * p->dim;
    w->rms_final_weight = fptr; fptr += p->dim;

    ptr = (void *)fptr;

    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);

    /* Dequantise token embeddings into DRAM (needed for fast lookup) */
    w->token_embedding_table = alloc_dram(p->vocab_size * p->dim * sizeof(float));
    for (int i = 0; i < p->vocab_size * p->dim; i++) {
        w->token_embedding_table[i] =
            (float)w->q_tokens->q[i] * w->q_tokens->s[i / GS];
    }

    w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads    * head_size));
    w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * head_size) * p->dim);
    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

    w->wcls = shared_classifier
              ? w->q_tokens
              : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
}

/* --------------------------------------------------------------------------
 * Build transformer directly from flash blob (no file I/O)
 * -------------------------------------------------------------------------- */
static void build_transformer_from_flash(Transformer *t) {
    const uint8_t *data = _binary_model_bin_start;
    size_t file_size    = (size_t)(_binary_model_bin_end - _binary_model_bin_start);

    ESP_LOGI(TAG, "model.bin in flash: %u bytes (%.2f KB)",
             (unsigned)file_size, file_size / 1024.0f);

    /* Parse version-2 header (256 bytes) */
    uint32_t magic;
    memcpy(&magic, data, sizeof(uint32_t));
    if (magic != 0x616b3432u) {
        ESP_LOGE(TAG, "Bad magic number 0x%08X (expected 0x616b3432)", magic);
        abort();
    }
    int version;
    memcpy(&version, data + 4, sizeof(int));
    if (version != 2) {
        ESP_LOGE(TAG, "Bad version %d (expected 2)", version);
        abort();
    }
    memcpy(&t->config, data + 8, sizeof(Config));

    uint8_t shared_classifier;
    memcpy(&shared_classifier, data + 8 + sizeof(Config), sizeof(uint8_t));
    int group_size;
    memcpy(&group_size, data + 8 + sizeof(Config) + 1, sizeof(int));
    GS = group_size;

    ESP_LOGI(TAG, "Config: dim=%d hidden=%d layers=%d heads=%d kv_heads=%d "
             "vocab=%d seq=%d  GS=%d  shared_cls=%d",
             t->config.dim, t->config.hidden_dim, t->config.n_layers,
             t->config.n_heads, t->config.n_kv_heads, t->config.vocab_size,
             t->config.seq_len, GS, shared_classifier);

    /* Point weights into the flash blob, skipping the 256-byte header */
    void *weights_ptr = (void *)(data + 256);
    memory_map_weights(&t->weights, &t->config, weights_ptr, shared_classifier);

    /* Allocate run-state buffers in DRAM */
    Config *p = &t->config;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    RunState *s = &t->state;
    s->x          = alloc_dram(p->dim         * sizeof(float));
    s->xb         = alloc_dram(p->dim         * sizeof(float));
    s->xb2        = alloc_dram(p->dim         * sizeof(float));
    s->hb         = alloc_dram(p->hidden_dim  * sizeof(float));
    s->hb2        = alloc_dram(p->hidden_dim  * sizeof(float));
    s->xq.q       = alloc_dram(p->dim         * sizeof(int8_t));
    s->xq.s       = alloc_dram(p->dim / GS    * sizeof(float));
    s->hq.q       = alloc_dram(p->hidden_dim  * sizeof(int8_t));
    s->hq.s       = alloc_dram(p->hidden_dim / GS * sizeof(float));
    s->q          = alloc_dram(p->dim         * sizeof(float));
    s->k          = alloc_dram(kv_dim          * sizeof(float));
    s->v          = alloc_dram(kv_dim          * sizeof(float));
    s->att        = alloc_dram(p->n_heads * p->seq_len * sizeof(float));
    s->logits     = alloc_dram(p->vocab_size   * sizeof(float));
    s->key_cache  = alloc_dram(p->n_layers * p->seq_len * kv_dim * sizeof(float));
    s->value_cache= alloc_dram(p->n_layers * p->seq_len * kv_dim * sizeof(float));
}

/* --------------------------------------------------------------------------
 * Build tokenizer from flash blob
 * -------------------------------------------------------------------------- */
static void build_tokenizer_from_flash(Tokenizer *tok) {
    const uint8_t *data = _binary_tokenizer_bin_start;
    size_t file_size    = (size_t)(_binary_tokenizer_bin_end - _binary_tokenizer_bin_start);

    ESP_LOGI(TAG, "tokenizer.bin in flash: %u bytes", (unsigned)file_size);

    const uint8_t *p = data;

    /* First 4 bytes: max_token_length (uint32) */
    uint32_t max_len;
    memcpy(&max_len, p, sizeof(uint32_t)); p += 4;
    tok->max_token_length = (int)max_len;
    tok->vocab_size       = MAX_VOCAB;

    for (int i = 0; i < MAX_VOCAB && p < data + file_size; i++) {
        float score;
        uint32_t token_len;
        memcpy(&score,     p, sizeof(float));    p += 4;
        memcpy(&token_len, p, sizeof(uint32_t)); p += 4;

        tok->vocab[i].score = score;
        tok->vocab[i].str   = alloc_dram(token_len + 1);
        memcpy(tok->vocab[i].str, p, token_len);
        tok->vocab[i].str[token_len] = '\0';
        p += token_len;
    }
    ESP_LOGI(TAG, "Tokenizer loaded: %d tokens, max_len=%d",
             tok->vocab_size, tok->max_token_length);
}

/* --------------------------------------------------------------------------
 * Tokenizer: encode a string into token IDs
 * -------------------------------------------------------------------------- */
static int tokenize(Tokenizer *tok, const char *text, int *tokens, int max_tokens) {
    int n = 0;
    /* Byte-fallback: each character/byte becomes one token if no better match.
     * Simple greedy approach: try to match the longest vocab string at each pos. */
    int len = (int)strlen(text);
    for (int i = 0; i < len && n < max_tokens; ) {
        int best = -1, best_len = 0;
        for (int v = 0; v < tok->vocab_size; v++) {
            int vl = (int)strlen(tok->vocab[v].str);
            if (vl > best_len && vl <= (len - i) &&
                memcmp(tok->vocab[v].str, text + i, vl) == 0) {
                best = v;
                best_len = vl;
            }
        }
        if (best >= 0) {
            tokens[n++] = best;
            i += best_len;
        } else {
            /* Unknown byte — skip */
            i++;
        }
    }
    return n;
}

/* --------------------------------------------------------------------------
 * Tokenizer: decode a token ID back to string
 * -------------------------------------------------------------------------- */
static const char *decode_token(Tokenizer *tok, int token_id) {
    if (token_id < 0 || token_id >= tok->vocab_size) return "?";
    return tok->vocab[token_id].str;
}

/* --------------------------------------------------------------------------
 * Neural-net math helpers
 * -------------------------------------------------------------------------- */
static void rmsnorm(float *o, float *x, float *weight, int size) {
    float ss = 0.0f;
    for (int j = 0; j < size; j++) ss += x[j] * x[j];
    ss = 1.0f / sqrtf(ss / size + 1e-5f);
    for (int j = 0; j < size; j++) o[j] = weight[j] * (ss * x[j]);
}

static void softmax(float *x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < size; i++) { x[i] = expf(x[i] - max_val); sum += x[i]; }
    for (int i = 0; i < size; i++) x[i] /= sum;
}

static void quantize_vec(QuantizedTensor *qx, float *x, int n) {
    float Q_MAX = 127.0f;
    int num_groups = n / GS;
    for (int g = 0; g < num_groups; g++) {
        float wmax = 0.0f;
        for (int i = 0; i < GS; i++) {
            float v = fabsf(x[g * GS + i]);
            if (v > wmax) wmax = v;
        }
        float scale = wmax / Q_MAX;
        qx->s[g] = scale;
        for (int i = 0; i < GS; i++) {
            qx->q[g * GS + i] = (int8_t)roundf(x[g * GS + i] / scale);
        }
    }
}

static void matmul_q(float *xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        int in = i * n;
        for (int j = 0; j <= n - GS; j += GS) {
            int32_t ival = 0;
            for (int k = 0; k < GS; k++)
                ival += (int32_t)x->q[j + k] * (int32_t)w->q[in + j + k];
            val += (float)ival * w->s[(in + j) / GS] * x->s[j / GS];
        }
        xout[i] = val;
    }
}

/* --------------------------------------------------------------------------
 * Transformer forward pass (single token at position pos)
 * -------------------------------------------------------------------------- */
static float *forward(Transformer *transformer, int token, int pos) {
    Config             *p = &transformer->config;
    TransformerWeights *w = &transformer->weights;
    RunState           *s = &transformer->state;
    float *x = s->x;
    int    dim    = p->dim;
    int    kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int    head_size = dim / p->n_heads;
    int    kv_mul    = p->n_heads / p->n_kv_heads;

    /* Token embedding */
    memcpy(x, w->token_embedding_table + token * dim, dim * sizeof(float));

    /* Transformer layers */
    for (int l = 0; l < p->n_layers; l++) {
        /* Attention pre-norm */
        rmsnorm(s->xb, x, w->rms_att_weight + l * dim, dim);

        /* QKV */
        quantize_vec(&s->xq, s->xb, dim);
        matmul_q(s->q, &s->xq, &w->wq[l], dim, dim);
        matmul_q(s->k, &s->xq, &w->wk[l], dim, kv_dim);
        matmul_q(s->v, &s->xq, &w->wv[l], dim, kv_dim);

        /* RoPE */
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq   = 1.0f / powf(10000.0f, (float)head_dim / (float)head_size);
            float val    = (float)pos * freq;
            float fcr    = cosf(val), fci = sinf(val);
            int rotn = (i < kv_dim) ? 2 : 1;
            for (int v = 0; v < rotn; v++) {
                float *vec = (v == 0) ? s->q : s->k;
                float v0 = vec[i], v1 = vec[i + 1];
                vec[i]     = v0 * fcr - v1 * fci;
                vec[i + 1] = v0 * fci + v1 * fcr;
            }
        }

        /* KV cache write */
        int loff = l * p->seq_len * kv_dim;
        memcpy(s->key_cache   + loff + pos * kv_dim, s->k, kv_dim * sizeof(float));
        memcpy(s->value_cache + loff + pos * kv_dim, s->v, kv_dim * sizeof(float));

        /* Multi-head attention */
        for (int h = 0; h < p->n_heads; h++) {
            float *q_h   = s->q + h * head_size;
            float *att_h = s->att + h * p->seq_len;

            for (int t = 0; t <= pos; t++) {
                float *k_t = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q_h[i] * k_t[i];
                att_h[t] = score / sqrtf((float)head_size);
            }
            softmax(att_h, pos + 1);

            float *xb_h = s->xb + h * head_size;
            memset(xb_h, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *v_t = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float  a   = att_h[t];
                for (int i = 0; i < head_size; i++) xb_h[i] += a * v_t[i];
            }
        }

        /* Output projection */
        quantize_vec(&s->xq, s->xb, dim);
        matmul_q(s->xb2, &s->xq, &w->wo[l], dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb2[i];

        /* FFN pre-norm */
        rmsnorm(s->xb, x, w->rms_ffn_weight + l * dim, dim);
        quantize_vec(&s->xq, s->xb, dim);
        matmul_q(s->hb,  &s->xq, &w->w1[l], dim, p->hidden_dim);
        matmul_q(s->hb2, &s->xq, &w->w3[l], dim, p->hidden_dim);

        /* SwiGLU */
        for (int i = 0; i < p->hidden_dim; i++) {
            float val = s->hb[i];
            val *= 1.0f / (1.0f + expf(-val));   /* silu */
            val *= s->hb2[i];
            s->hb[i] = val;
        }

        quantize_vec(&s->hq, s->hb, p->hidden_dim);
        matmul_q(s->xb, &s->hq, &w->w2[l], p->hidden_dim, dim);
        for (int i = 0; i < dim; i++) x[i] += s->xb[i];
    }

    /* Final norm + classifier */
    rmsnorm(x, x, w->rms_final_weight, dim);
    quantize_vec(&s->xq, x, dim);
    matmul_q(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
    return s->logits;
}

/* --------------------------------------------------------------------------
 * Sampling: top-k with temperature
 * -------------------------------------------------------------------------- */
static int sample(float *logits, int vocab_size, float temperature, int top_k) {
    /* Scale by temperature */
    for (int i = 0; i < vocab_size; i++) logits[i] /= temperature;

    /* Find top-k indices */
    int   top_ids[64]; /* top_k <= 64 */
    float top_val[64];
    if (top_k > 64) top_k = 64;

    for (int i = 0; i < top_k; i++) { top_ids[i] = -1; top_val[i] = -1e38f; }
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > top_val[top_k - 1]) {
            top_val[top_k - 1] = logits[i];
            top_ids[top_k - 1] = i;
            /* bubble up */
            for (int j = top_k - 1; j > 0 && top_val[j] > top_val[j-1]; j--) {
                float tv = top_val[j];   top_val[j] = top_val[j-1];   top_val[j-1] = tv;
                int   ti = top_ids[j];   top_ids[j] = top_ids[j-1];   top_ids[j-1] = ti;
            }
        }
    }

    /* Softmax over top-k */
    float sum = 0.0f;
    float mx  = top_val[0];
    for (int i = 0; i < top_k; i++) { top_val[i] = expf(top_val[i] - mx); sum += top_val[i]; }
    for (int i = 0; i < top_k; i++) top_val[i] /= sum;

    /* Sample */
    float r = (float)esp_random() / (float)UINT32_MAX;
    float cum = 0.0f;
    for (int i = 0; i < top_k; i++) {
        cum += top_val[i];
        if (r < cum) return top_ids[i];
    }
    return top_ids[top_k - 1];
}

/* --------------------------------------------------------------------------
 * Generate response for a given prompt string
 * -------------------------------------------------------------------------- */
static void generate(Transformer *t, Tokenizer *tok,
                     const char *prompt, int max_new_tokens) {
    int prompt_tokens[256];
    int n_prompt = tokenize(tok, prompt, prompt_tokens, 256);

    if (n_prompt == 0) {
        printf("[cLLM] Empty prompt.\n");
        return;
    }

    printf("[cLLM] Prompt tokens: %d\n", n_prompt);

    int  pos   = 0;
    int  token = prompt_tokens[0];
    int  next  = -1;

    /* EOS token ID: find </s> in vocab */
    int eos_token = 1; /* default for SentencePiece BPE */
    for (int i = 0; i < tok->vocab_size; i++) {
        if (strcmp(tok->vocab[i].str, "</s>") == 0) { eos_token = i; break; }
    }

    /* Print prompt echo */
    printf("\n--- Output ---\n%s", prompt);
    fflush(stdout);

    for (int step = 0; step < n_prompt + max_new_tokens - 1; step++) {
        float *logits = forward(t, token, pos);
        pos++;

        if (step < n_prompt - 1) {
            next = prompt_tokens[step + 1];
        } else {
            next = sample(logits, t->config.vocab_size, TEMPERATURE, TOP_K);
        }

        if (next == eos_token) break;

        /* Print generated token */
        if (step >= n_prompt - 1) {
            printf("%s", decode_token(tok, next));
            fflush(stdout);
        }

        token = next;

        /* Yield to watchdog */
        if (pos % 8 == 0) vTaskDelay(1);
    }
    printf("\n--- End ---\n\n");
}

/* --------------------------------------------------------------------------
 * Main application task
 * -------------------------------------------------------------------------- */
static void llm_task(void *arg) {
    ESP_LOGI(TAG, "=== ESP32 Micro-SLM starting ===");
    ESP_LOGI(TAG, "Free heap before model load: %u bytes",
             (unsigned)esp_get_free_heap_size());

    /* Load transformer from flash */
    static Transformer transformer;
    build_transformer_from_flash(&transformer);

    /* Load tokenizer from flash */
    static Tokenizer tokenizer;
    build_tokenizer_from_flash(&tokenizer);

    ESP_LOGI(TAG, "Free heap after model load : %u bytes",
             (unsigned)esp_get_free_heap_size());
    ESP_LOGI(TAG, "Ready — generating response to default prompt...\n");

    /* Run one generation pass with the default prompt */
    generate(&transformer, &tokenizer, PROMPT_DEFAULT, MAX_NEW_TOKENS);

    /* Interactive UART loop */
    char input_buf[256];
    while (1) {
        printf("Enter prompt (max 255 chars): ");
        fflush(stdout);

        int c, idx = 0;
        while ((c = getchar()) != '\n' && c != EOF && idx < 254) {
            input_buf[idx++] = (char)c;
        }
        input_buf[idx] = '\0';

        if (idx > 0) {
            generate(&transformer, &tokenizer, input_buf, MAX_NEW_TOKENS);
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

/* --------------------------------------------------------------------------
 * app_main — ESP-IDF entry point
 * -------------------------------------------------------------------------- */
void app_main(void) {
    /* Run inference in a dedicated FreeRTOS task with sufficient stack */
    xTaskCreatePinnedToCore(
        llm_task,
        "llm_task",
        32768,   /* 32 KB stack — transformer state needs headroom */
        NULL,
        5,
        NULL,
        1        /* Pin to core 1 (APP_CPU), leaving core 0 for system */
    );
}
