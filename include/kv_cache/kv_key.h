#ifndef TN_KV_KEY_H
#define TN_KV_KEY_H

/*
 * kv_key.h — what decides the K/V of a prompt's positions besides its
 * tokens and their positions.
 *
 * Three request inputs change the K/V the model writes for the same
 * tokens: the LoRA adapter, the activation steering, and the tenant's
 * cache_salt (which changes nothing in the math but must keep tenants
 * apart). A fourth is the server's: a prefill device (--device openvino)
 * computes a prompt's K/V with other arithmetic than the CPU. Every KV
 * cache keys on the whole KvKey: the live prefix record (PrefixCache.key),
 * the prompt store's snapshots (PromptStoreEntry.key), the paged block
 * cache (kv_pool_register/lookup) and the disk store (kvstore_key). An input added
 * here therefore reaches all three caches at once; one that is left out
 * of KvKey is reused across requests that differ in it.
 *
 * All zero: the base model, no salt, no steering, the CPU's arithmetic. gen_params_kv_key()
 * builds the key of a generation. Standalone: depends only on libc.
 */

typedef struct {
    unsigned long long lora;    /* LoRAWeights.id (the file's SHA-256), 0 = the base model */
    unsigned long long salt;    /* the request's cache_salt key, 0 = none */
    unsigned long long steer;   /* steer_use_key() of its steering, 0 = unsteered; in-process only (see there) */
    unsigned long long dev;     /* the prefill device (GenerationParams.kv_dev), 0 = the CPU */
} KvKey;

/* 1 when a and b name the same KV: every field equal. */
static inline int kv_key_equal(KvKey a, KvKey b) {
    return a.lora == b.lora && a.salt == b.salt && a.steer == b.steer && a.dev == b.dev;
}

#endif /* TN_KV_KEY_H */
