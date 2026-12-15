#ifndef TN_TOOL_CALLS_H
#define TN_TOOL_CALLS_H

/*
 * api/tool_calls — OpenAI tools for the model families davros runs
 * (2026-11-16, ROADMAP 3.4). Formats, as llama.cpp's common/chat.cpp and
 * the families' own templates write them:
 *
 *   TOOL_FMT_HERMES        Qwen2.5 / Qwen3 (and any template using
 *                          <tool_call>): <tool_call>\n{"name": N,
 *                          "arguments": {...}}\n</tool_call>, one per call
 *   TOOL_FMT_LLAMA3        Llama 3.1+: the whole reply is {"name": N,
 *                          "parameters": {...}} (optionally "type":
 *                          "function"), or <|python_tag|> then that JSON or
 *                          a built-in call name.call(key="value", ...)
 *   TOOL_FMT_MISTRAL       Mistral / Mixtral: [TOOL_CALLS][{"name": N,
 *                          "arguments": {...}, "id": "abcdefghi"}, ...]
 *   TOOL_FMT_MISTRAL_ARGS  newer Mistral templates: [TOOL_CALLS]N[ARGS]{...}
 *                          (and [CALL_ID]id before [ARGS]), repeated
 *   TOOL_FMT_GEMMA4        Gemma 4: <|tool_call>call:N{key:value,...}<tool_call|>,
 *                          one per call; keys bare, strings in <|"|>...<|"|>
 *                          (llama.cpp's common/parsers/gemma4.cpp)
 *   TOOL_FMT_QWEN_XML      Qwen3.5/3.6, Qwen3-Coder, Qwen4, Nemotron 3 Nano:
 *                          <tool_call>\n<function=N>\n<parameter=K>\nV\n
 *                          </parameter>\n</function>\n</tool_call>, one per call;
 *                          V is text, typed by the tool's parameter schema
 *                          (tool_stream_set_tools); Qwen3-Coder sometimes
 *                          leaves out <tool_call> (tool_template_bare_calls)
 *   TOOL_FMT_HARMONY       GPT-OSS (harmony): messages
 *                          [<|start|>assistant]<|channel|>C<|message|>BODY<|end|>,
 *                          the reply's first header already in the prompt;
 *                          analysis is reasoning, final and commentary without
 *                          a recipient are content, and a call names its
 *                          recipient (` to=functions.N`, in the role or the
 *                          channel header), may say `<|constrain|>json`, and
 *                          ends at <|call|> (llama.cpp's common/parsers/gpt-oss.cpp)
 *   TOOL_FMT_DEEPSEEK      DeepSeek V3 / R1 / V3.1: <｜tool▁calls▁begin｜>, then per call
 *                          <｜tool▁call▁begin｜>[function<｜tool▁sep｜>]N then
 *                          <｜tool▁sep｜>{...} (V3.1) or \n```json\n{...}\n``` (V3, R1),
 *                          <｜tool▁call▁end｜>, then <｜tool▁calls▁end｜>
 *                          (SGLang's deepseekv3_detector.py, deepseekv31_detector.py)
 *   TOOL_FMT_KIMI          Kimi-K2: <|tool_calls_section_begin|>, then per call
 *                          <|tool_call_begin|>functions.N:I<|tool_call_argument_begin|>{...}
 *                          <|tool_call_end|>, then <|tool_calls_section_end|>
 *                          (llama.cpp's common/parsers/kimi-k2.cpp)
 *   TOOL_FMT_GLM           GLM-4.5/4.6/4.7: <tool_call>N[\n]<arg_key>K</arg_key>[\n]
 *                          <arg_value>V</arg_value>...</tool_call>, V typed by the
 *                          schema as TOOL_FMT_QWEN_XML's (SGLang's glm4_moe_detector.py)
 *   TOOL_FMT_COMMAND_R     Command-R / Command-R+ (and aya-23's tool_use template):
 *                          Action:\n```json\n[{"tool_name": N, "parameters": {...}}, ...]
 *                          ```; a `directly-answer` call (the template's "no tool
 *                          needed") is dropped unless that tool is offered
 *   TOOL_FMT_COMMAND_R7B   Command-R7B / Cohere2: <|START_ACTION|>[{"tool_call_id": I,
 *                          "tool_name": N, "parameters": {...}}, ...]<|END_ACTION|>;
 *                          answers in <|START_RESPONSE|>...<|END_RESPONSE|> (Cohere2MoE:
 *                          <|START_TEXT|>...<|END_TEXT|>), wrappers the stream drops
 *                          (llama.cpp's common/parsers/cohere2moe.cpp)
 *   TOOL_FMT_GRANITE       Granite 3.x: <|tool_call|>[{"name": N, "arguments": {...}}, ...],
 *                          the list ending the call (vLLM's parser/granite.py)
 *   TOOL_FMT_LFM2          LFM2 / LFM2.5: <|tool_call_start|>[N(k=V, ...), ...]<|tool_call_end|>,
 *                          V a Python or JSON literal (llama.cpp's common/parsers/lfm2.cpp)
 *   TOOL_FMT_LLAMA4        Llama 4: the whole reply is [N(k=V, ...), ...], maybe inside
 *                          <|python_start|> ... <|python_end|> (vLLM's
 *                          llama4_pythonic_tool_parser.py)
 *   TOOL_FMT_MINIMAX       MiniMax-M2: <minimax:tool_call>\n<invoke name="N"><parameter
 *                          name="K">V</parameter>...</invoke>\n...</minimax:tool_call>,
 *                          several calls per section, V typed as TOOL_FMT_QWEN_XML's
 *                          (SGLang's minimax_m2.py)
 *   TOOL_FMT_GIGACHAT      GigaChat3: content<|message_sep|>\n\nfunction call<|role_sep|>\n
 *                          {"name": N, "arguments": {...}}; TOOL_FMT_GIGACHAT31 (GigaChat3.1):
 *                          content<|function_call|> then that JSON; either marker is read
 *                          in both; one call per turn (SGLang's gigachat3_detector.py)
 *   TOOL_FMT_DSML          DeepSeek V3.2: <｜DSML｜function_calls>, then per call
 *                          <｜DSML｜invoke name="N"><｜DSML｜parameter name="K" string="true">V
 *                          </｜DSML｜parameter>...</｜DSML｜invoke> (string="false": V is JSON),
 *                          then </｜DSML｜function_calls>; TOOL_FMT_DSML4 (V4): the same in
 *                          <｜DSML｜tool_calls> (SGLang's deepseekv32_detector.py)
 *   TOOL_FMT_PHI4          Phi-4-mini: <|tool_call|>[{"name": N, "arguments": {...}}, ...]
 *                          <|/tool_call|> (the model's output; its card shows only the
 *                          prompt side: the tools in the system message between <|tool|>
 *                          and <|/tool|>)
 *   TOOL_FMT_INKLING       Inkling 2: the reply is message blocks, each
 *                          <|message_model|>, a kind and <|end_message|>:
 *                          <|content_thinking|> (reasoning), <|content_text|> (content)
 *                          or N<|content_invoke_tool_json|>{"name": N, "args": {...}}
 *                          (a call); the markers are dropped and the thinking goes to
 *                          the reasoning (keep_reasoning), else it stays in the content
 *                          with its markers
 *
 * A template that names none of these markers gets TOOL_FMT_HERMES when its
 * vocabulary has the <tool_call> token, likewise for <|python_tag|> and
 * [TOOL_CALLS], and else TOOL_FMT_HERMES as a generic form.
 *
 * Request side: tools are checked and normalised to OpenAI's array form,
 * assistant tool_calls in the history get their arguments as JSON objects
 * (the templates write them with tojson), and tool_choice "required" or a
 * named function becomes a grammar. Response side: ToolStream splits the
 * generated text into content and tool calls as it arrives.
 */

#include "tokenizer/tokenizer.h"
#include "sampling/gbnf_lazy.h"
#include <stddef.h>

#define TOOL_MAX_TOOLS    128
#define TOOL_MAX_NAME     64
#define TOOL_MAX_CALLS    64      /* calls kept per reply */
#define TOOL_MAX_PENDING  (1u << 20)   /* bytes of a call held while it is incomplete */

typedef enum {
    TOOL_FMT_HERMES = 1,
    TOOL_FMT_LLAMA3,
    TOOL_FMT_MISTRAL,
    TOOL_FMT_MISTRAL_ARGS,
    TOOL_FMT_GEMMA4,
    TOOL_FMT_QWEN_XML,
    TOOL_FMT_HARMONY,
    TOOL_FMT_DEEPSEEK,
    TOOL_FMT_KIMI,
    TOOL_FMT_GLM,
    TOOL_FMT_COMMAND_R,
    TOOL_FMT_COMMAND_R7B,
    TOOL_FMT_GRANITE,
    TOOL_FMT_LFM2,
    TOOL_FMT_LLAMA4,
    TOOL_FMT_MINIMAX,
    TOOL_FMT_GIGACHAT,
    TOOL_FMT_GIGACHAT31,
    TOOL_FMT_DSML,
    TOOL_FMT_DSML4,
    TOOL_FMT_PHI4,
    TOOL_FMT_INKLING
} ToolFormat;

ToolFormat tool_format_detect(const char *chat_template, const Tokenizer *tok);
/* 1 when the template names the `tools` variable (it can show the model
 * the tools it is offered). */
int tool_template_reads_tools(const char *chat_template);
/* 1 when a call of format f under this template may also start at the full
 * "<function=N>" opener of an offered tool N, without "<tool_call>" before it:
 * TOOL_FMT_QWEN_XML under a template that never writes <think> (Qwen3-Coder's;
 * llama.cpp's common/parsers/qwen3-coder.cpp decides it the same way). */
int tool_template_bare_calls(ToolFormat f, const char *chat_template);
const char *tool_format_name(ToolFormat f);

/* Checks a request's "tools" (legacy: "functions", a list of function
 * objects) and returns them as compact JSON in OpenAI's form
 * [{"type": "function", "function": {"name", "description"?, "parameters"?}}].
 * Names are 1..64 of [a-zA-Z0-9_-], distinct, at most TOOL_MAX_TOOLS tools.
 * NULL with the reason in err. */
char *tools_normalize(const char *tools_json, int legacy, char *err, size_t err_size);

/* 1 when the normalised tools have a function called name. */
int tools_have(const char *tools_json, const char *name);

/* The request's messages for chat_template_render: every assistant
 * tool_calls[].function.arguments that is a JSON text becomes that value,
 * an assistant's reasoning_content is also given as "thinking" (the name
 * gpt-oss's template reads), and system_prompt (if any) goes first unless
 * a system message does. With system_tools (the normalised tools), the
 * first system message (one with empty content when there is none) also
 * gets "tools": the function objects as one JSON text, the form Phi-4-mini's
 * template reads there. NULL with the reason in err. */
char *tool_messages_json(const char *messages_json, const char *system_prompt,
                         const char *system_tools, char *err, size_t err_size);

/* 1 when the template reads Cohere's legacy tool shape (aya-23's GGUF
 * tool_use template): it names parameter_definitions and never `function`. */
int tool_template_wants_cohere_tools(const char *chat_template);

/* The normalised tools in Cohere's legacy shape, for such a template:
 * [{"name", "description", "parameter_definitions": {K: {"description",
 * "type", "required"}}}], each type the Python form Command-R+'s tool_use
 * template writes (json_to_python_type: str, float, int, bool, List[T],
 * Dict[str, T], Union[...], else Any) and required from the schema's
 * required list. NULL out of memory or on malformed input. */
char *tools_cohere_legacy(const char *tools_json);

/* GBNF for tool_choice "required" (only = NULL: any tool) or a named tool
 * (only = its name): one call, or one or more with `parallel` where the
 * format has them. With `think` (the template writes <think>, or Gemma 4's
 * <|channel>thought), a reasoning block <think>...</think> (Gemma 4:
 * <|channel>thought...<channel|>) may come first. NULL with the reason in err. */
char *tool_grammar(ToolFormat f, const char *tools_json, const char *only, int parallel, int think,
                   char *err, size_t err_size);

/* GBNF for tool_choice auto (row 3-108): a call from its marker
 * (tool_grammar_trigger) to its end, which the sampler applies only once
 * the reply writes the marker (sampling/gbnf_lazy.h). One call per
 * marker, or with `parallel` every call of a section where one marker
 * opens them all (Mistral's [TOOL_CALLS], DeepSeek's and Kimi's
 * sections). Harmony's starts at the recipient " to=functions.".
 * bare_calls (tool_template_bare_calls()): a Qwen3-Coder call may also
 * start at "<function=" with its "</tool_call>" optional, which its
 * trigger's alt arms. NULL with the reason in err. */
char *tool_grammar_lazy(ToolFormat f, const char *tools_json, int parallel, int bare_calls,
                        char *err, size_t err_size);

/* What arms tool_grammar_lazy()'s grammar for format f, with the
 * template's reasoning block (tmpl may be NULL). */
GbnfTrigger tool_grammar_trigger(ToolFormat f, const char *tmpl);

/* 1 when a normalised tool sets function.strict true (OpenAI: its
 * arguments must follow its schema). */
int tools_strict(const char *tools_json);

typedef struct {
    char *id;
    char *name;
    char *arguments;   /* compact JSON text */
} ToolCall;

struct JsonValue;

/* Splits generated text into content and tool calls, fed piece by piece:
 * content comes out as soon as it cannot be the start of a call, a call
 * once it is complete. Text that looked like a call and was not (malformed
 * JSON) comes back as content. */
typedef struct {
    ToolFormat fmt;
    char      *buf;            /* held text */
    size_t     len, cap;
    size_t     fed;            /* bytes the last tool_stream_feed added (buf's tail) */
    int        mode;           /* where in the reply (tool_calls.c) */
    char      *content;        /* content ready to send */
    size_t     clen, ccap;
    ToolCall   calls[TOOL_MAX_CALLS];
    int        n_calls;
    unsigned long long seed;   /* call ids */
    int        oom;
    struct JsonValue *tools;   /* the offered tools (TOOL_FMT_QWEN_XML, _GLM, _MINIMAX), or NULL */
    /* TOOL_FMT_HARMONY with keep_reasoning: analysis messages go here
     * instead of into content (reasoning_format deepseek); so do
     * TOOL_FMT_INKLING's thinking blocks. */
    int        keep_reasoning;
    int        calls_off;      /* _HARMONY, _COMMAND_R7B, _INKLING with no tools offered: calls
                                * are content */
    int        bare_calls;     /* _QWEN_XML: tool_template_bare_calls() */
    int        hm_body;        /* in a message's body: its side (tool_calls.c), or 0 */
    char      *reason;
    size_t     rlen, rcap;
} ToolStream;

void tool_stream_init(ToolStream *ts, ToolFormat f, unsigned long long id_seed);
/* The normalised tools (tools_normalize) whose parameter schemas type the
 * values of TOOL_FMT_QWEN_XML, TOOL_FMT_GLM and TOOL_FMT_MINIMAX calls; without them every
 * value is a string.
 * Call before the first feed. Returns 0, or -1 when the text does not parse
 * (out of memory). */
int tool_stream_set_tools(ToolStream *ts, const char *tools_json);
void tool_stream_feed(ToolStream *ts, const char *text, size_t n);
/* The end of the reply: whatever is held becomes calls or content. */
void tool_stream_finish(ToolStream *ts);
/* Takes the content ready to send (heap, NULL when none); clears it. */
char *tool_stream_take_content(ToolStream *ts);
/* The same for the reasoning (TOOL_FMT_HARMONY or _INKLING with keep_reasoning). */
char *tool_stream_take_reasoning(ToolStream *ts);
void tool_stream_free(ToolStream *ts);

/* calls[from..to) as a JSON array: {"index"?, "id", "type": "function",
 * "function": {"name", "arguments"}}; index (from 0) only with
 * with_index (streamed deltas). Heap, NULL out of memory. */
char *tool_calls_json(const ToolCall *calls, int from, int to, int with_index);

#endif /* TN_TOOL_CALLS_H */
