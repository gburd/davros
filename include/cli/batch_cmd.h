#ifndef DAVROS_CLI_BATCH_CMD_H
#define DAVROS_CLI_BATCH_CMD_H

/*
 * cli/batch_cmd — `davros batch <in.jsonl> <out.jsonl> --model ...`
 * (ROADMAP 3.17, 2026-11-21): runs a file in OpenAI's Batch API input format
 * through the server's engine and writes OpenAI's output format.
 *
 * Each input line is {"custom_id", "method": "POST", "url", "body"} with url
 * /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/responses,
 * /v1/messages, or on an encoder /v1/rerank, /v1/systemone and
 * /v1/systemone/batch. The server runs in this process on a loopback port
 * (port 0, the kernel's choice) that answers only those routes, and only with
 * a random API key made for the run (other local users can reach the port
 * but get 401; config writes are off). Every line goes to it as an
 * ordinary request, --parallel lines at a time (one at a time on an
 * encoder, which runs one request at a time), so a batch line is answered
 * exactly as the same request to `davros --server` would be (batched with
 * --parallel N). A line whose body is over the server's 8 MiB is not sent
 * and says so. Each output line is
 *   {"id": "batch_req_<n>", "custom_id", "response": {"status_code",
 *    "request_id", "body"}, "error": null}
 * or, for a line that could not be sent (not JSON, a method other than
 * POST, an unknown url), "response": null and "error": {"code", "message"}.
 * Output lines come in input order.
 */

#include "api/api_server.h"

/* The batch paths from argv: "batch" at argv[1], then in and out. Returns 1
 * and removes the three words from argv (argc updated) when argv is a batch
 * command, 0 when it is not, -1 (message printed) when it is malformed. */
int batch_cmd_take_args(int *argc, char **argv, const char **in_path, const char **out_path);

/* Runs the batch on a server set up in ctx (as main sets it up for
 * --server): starts it on a free loopback port, sends the lines with
 * `parallel` in flight, writes out_path, stops the server. Returns the
 * process exit code: 0 when every line got an HTTP answer (whatever its
 * status), 1 when the files could not be read or written or the server
 * did not start. */
int batch_cmd_run(ApiContext *ctx, const char *in_path, const char *out_path, int parallel);

#endif /* DAVROS_CLI_BATCH_CMD_H */
