#ifndef DAVROS_ENGINE_JOB_SPEC_H
#define DAVROS_ENGINE_JOB_SPEC_H

/*
 * engine/job_spec — an engine job's request half as bytes
 * (docs/design/engine-process.md section 1, 2026-12-19).
 *
 * Under --isolate-engine the engine runs in a child process, so a job
 * crosses from the server to the engine as a JobSpec: the part of an
 * EngineJob the request fills in before engine_admit() (its kind, public
 * id, prompt, priority, best-of and tree-search settings) and its
 * GenerationParams, with every pointer the job holds turned into the bytes
 * it points at. The child builds a fresh EngineJob from them and admits it
 * as a request proc would.
 *
 * Both ends run the same binary (the child is this program re-executed),
 * so plain-value structs (GenerationParams, MctsOptions) cross as their
 * bytes; the header records their sizes and job_spec_read() refuses a spec
 * whose sizes differ. No pointer crosses: each pointer field is written as
 * the string or array it names, or left to the reader, as follows.
 *
 *   - Strings and arrays (the prompt, the messages, tools, template, stop
 *     strings, logit bias, stop token ids, token-id prompt, session id, the
 *     lazy grammar's trigger words, tree search's step delimiter) are
 *     copied. The reader's copies live in the JobSpecRead and are valid
 *     until job_spec_release().
 *   - The compiled grammar is rebuilt from its GBNF text, which the writer
 *     gets in JobSpecRefs (a compiled grammar does not keep its source).
 *     The parent compiled the same text before admission, so a bad schema
 *     already had its 400; a compile that fails here fails the read.
 *   - Objects that exist only where the engine runs are named, not sent:
 *     the LoRA adapter and the served model by the names in JobSpecRefs,
 *     the control vector by its name (SteerVec.name, "" for the default
 *     sum), and the pooled output by a JOB_SPEC_WANT_* flag. The reader
 *     sets gp.lora, gp.steer.v and gp.pool_out itself from what
 *     JobSpecRead reports; job_spec_read() leaves them NULL. The prefix
 *     cache, the prompt store and the disk KV store (gp.kv_store, with
 *     gp.kv_dev, the device that computes the KV) are not named: the
 *     reader's side sets them from use_cache and its own devices, as the
 *     server does in process. The writer's side has neither.
 *   - What the engine owns while it holds the job (gp.stats, gp.abort,
 *     gp.progress, the queue links, the core view) is not sent; the reader
 *     gets a job zeroed there, as a request's job is before engine_admit().
 *
 * A caller-defined payload (JobSpecRefs.payload) rides along unchanged:
 * the request data an exclusive job's body reads (a chat request's
 * messages for vision and tree search, an embeddings job's inputs).
 */

#include "engine/engine.h"

#include <stddef.h>

/* What the writer needs besides the job, because the job cannot give it. */
typedef struct JobSpecRefs {
    const char *grammar_text;   /* GBNF of job->gp.grammar; NULL iff no grammar */
    const char *lora_name;      /* the adapter of job->gp.lora; NULL iff none */
    const char *model_id;       /* the served model the job runs; NULL: the primary */
    const void *payload;        /* caller-defined request data, copied; NULL: none */
    size_t      payload_len;
} JobSpecRefs;

/* Child-side objects the reader must give the job (JobSpecRead.want): the
 * writer's job had them set. */
#define JOB_SPEC_WANT_POOL_OUT  2u   /* gp.pool_out: an output of the model's width */

/* What job_spec_read() found that the caller resolves, and the storage the
 * job's pointers refer to. Zero it before the first read. */
typedef struct JobSpecRead {
    const char *lora_name;      /* NULL: base model */
    const char *steer_name;     /* NULL: no steering; "": the default sum */
    const char *model_id;       /* NULL: the primary */
    const void *payload;
    size_t      payload_len;
    unsigned    want;
    /* Owned: */
    unsigned char *arena;       /* the spec's copy every string and array points into */
    const char   **messages;    /* gp.roles then gp.contents */
    struct GbnfGrammar *grammar;
} JobSpecRead;

/* Encodes job's request half and refs as one malloc'd buffer (*out, *len).
 * Returns 0, or -1 when memory runs out or refs disagrees with the job (a
 * grammar without its text, an adapter without its name). */
int job_spec_write(const EngineJob *job, const JobSpecRefs *refs, unsigned char **out,
                   size_t *len);

/* Decodes buf into job, which it zeroes first; job's pointers then point
 * into rd, which owns them until job_spec_release(). Returns 0, or -1 with
 * the reason in err (a truncated or malformed spec, sizes from another
 * build, a grammar that does not compile, out of memory). */
int job_spec_read(const void *buf, size_t len, EngineJob *job, JobSpecRead *rd, char *err,
                  size_t err_cap);

/* Frees what job_spec_read() allocated into rd (a zeroed rd is fine). */
void job_spec_release(JobSpecRead *rd);

#endif /* DAVROS_ENGINE_JOB_SPEC_H */
