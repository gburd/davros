#ifndef DAVROS_CONFIG_H
#define DAVROS_CONFIG_H

/*
 * config/davros_config — persistent configuration (Phase 40.1, 2026-10-21).
 *
 * One precedence order everywhere: CLI flag > environment > config file >
 * built-in default. The engine's flag parser stays the single source of
 * validation: settings from the file and from DAVROS_* environment variables are
 * turned into ordinary flag tokens that are placed *before* the user's own
 * argv, so a flag given on the command line wins (value flags are last-wins).
 *
 * File: $DAVROS_CONFIG, else $XDG_CONFIG_HOME/davros/config.toml, else
 * ~/.config/davros/config.toml. Format: a flat TOML subset —
 *     key = "string" | 123 | 1.5 | true | false | ["a", "b"]
 * one per line, `#` comments. Keys are the CLI flag names without "--"
 * (`threads`, `kv-type`, ...). Environment: DAVROS_<KEY> with '-' -> '_' and
 * upper case (DAVROS_THREADS, DAVROS_KV_TYPE); a list value from the environment is
 * one item.
 */

#include <stddef.h>

typedef enum {
    DAVROS_CFG_STRING = 0,
    DAVROS_CFG_INT,
    DAVROS_CFG_FLOAT,
    DAVROS_CFG_BOOL,      /* true -> the flag is passed; false -> omitted */
    DAVROS_CFG_LIST       /* repeatable flag: one token pair per item */
} DavrosCfgType;

typedef struct {
    const char *key;        /* flag name without "--" */
    DavrosCfgType   type;
    const char *group;      /* "model", "generation", "server", ... (list/wizard grouping) */
    const char *help;
    const char *choices;    /* "|"-separated allowed values, or NULL */
    double      min, max;   /* numeric range when min < max */
    int         secret;     /* value masked by `davros config list` */
} DavrosCfgKey;

#define DAVROS_CFG_MAX_VALUE 65536   /* bytes per value (a system prompt can be long) */
#define DAVROS_CFG_MAX_ITEMS 16      /* items per list key */

/* Where a setting's effective value comes from (Phase 40.3, 2026-10-22). */
typedef enum {
    DAVROS_SRC_DEFAULT = 0,
    DAVROS_SRC_FILE,
    DAVROS_SRC_ENV,
    DAVROS_SRC_CLI
} DavrosCfgSource;

typedef struct {
    const DavrosCfgKey *key;
    int   set;                     /* value present */
    int   src;                     /* DavrosCfgSource of the value (CLI: flag given, value not held) */
    int   n;                       /* items (1 for scalars) */
    char *v[DAVROS_CFG_MAX_ITEMS];     /* malloc'd raw values (strings unquoted) */
} DavrosCfgEntry;

typedef struct {
    DavrosCfgEntry *entries;    /* one per schema key, schema order */
    int         n;
} DavrosConfig;

/* Schema (static table). */
const DavrosCfgKey *davros_config_schema(int *n);
const DavrosCfgKey *davros_config_find_key(const char *key);

/* Default file path. Returns 0, or -1 when no location can be derived. */
int davros_config_path(char *buf, size_t n);

int  davros_config_init(DavrosConfig *c);           /* all unset */
void davros_config_free(DavrosConfig *c);

/* Validates one value for a key (type, choices, range). Returns 0, or -1 and
 * writes a reason to err. */
int davros_config_validate(const DavrosCfgKey *k, const char *value, char *err, size_t errn);

/* Sets / appends / unsets a value after validation. LIST keys: set replaces
 * the list with one item, add appends. Returns 0 or -1 (err filled). */
int davros_config_set(DavrosConfig *c, const char *key, const char *value, char *err, size_t errn);
int davros_config_add(DavrosConfig *c, const char *key, const char *value, char *err, size_t errn);
int davros_config_unset(DavrosConfig *c, const char *key);
const DavrosCfgEntry *davros_config_get(const DavrosConfig *c, const char *key);

/* Parses TOML-subset text into c (on top of what it holds). Unknown keys and
 * bad lines are reported to `warn` (may be NULL) and skipped; returns the
 * number of values loaded. */
int davros_config_parse(DavrosConfig *c, const char *text, void (*warn)(const char *msg));
/* Reads path (missing file = 0 values, not an error). Returns values loaded or -1. */
int davros_config_load(DavrosConfig *c, const char *path, void (*warn)(const char *msg));

/* Serialises set entries (schema order). Returns malloc'd text. */
char *davros_config_format(const DavrosConfig *c);
/* Atomic write (tmp + rename), parent dirs created, mode 0600 (may hold an
 * API key). Returns 0 or -1. */
int davros_config_save(const DavrosConfig *c, const char *path);
/* Creates path's missing parent directories, mode 0700 (POSIX; a no-op
 * elsewhere). For writers that do their own file I/O (api_config_save). */
void davros_config_mkdir_parents(const char *path);

/* Overlays DAVROS_* environment variables (getenv). Returns values applied. */
int davros_config_apply_env(DavrosConfig *c, void (*warn)(const char *msg));

/* Builds argv = { argv[0], <config tokens...>, argv[1..argc-1] } with config
 * tokens from c. *out_argv is malloc'd (strings point into c / argv), free
 * with free(). Returns the new argc, or -1. */
int davros_config_merge_argv(const DavrosConfig *c, int argc, char **argv, char ***out_argv);

/* "default" | "file" | "env" | "cli". */
const char *davros_config_source_name(int src);

/* Marks every schema key given as a flag in argv[1..] (the user's own flags)
 * as DAVROS_SRC_CLI. Returns the number of keys marked. */
int davros_config_mark_cli(DavrosConfig *c, int argc, char **argv);

/* Process-wide record of the configuration the engine started with, for
 * reporting (GET /v1/config). `c` must outlive all readers; NULL clears it.
 * path may be NULL (no config location); file_used is 0 when the file and
 * environment were skipped (--no-config / DAVROS_NO_CONFIG). */
void davros_config_publish(const DavrosConfig *c, const char *path, int file_used);
/* Source of `key` in the published config ("default" when none / unknown). */
const char *davros_config_active_source(const char *key);
/* Path of the published config file, or NULL. */
const char *davros_config_active_path(void);
/* 1 when the published config read the file and environment. */
int davros_config_active_file_used(void);

#endif /* DAVROS_CONFIG_H */
