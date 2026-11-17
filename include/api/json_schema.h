#ifndef TN_JSON_SCHEMA_H
#define TN_JSON_SCHEMA_H

/*
 * api/json_schema — JSON Schema to a GBNF grammar (2026-11-16, ROADMAP 3.4).
 *
 * The subset llama.cpp's common/json-schema-to-grammar.cpp handles, with
 * the same rule shapes: type (one or a list), properties, required,
 * additionalProperties, items, minItems, maxItems, enum, const, anyOf,
 * oneOf, minLength, maxLength, format (date, time, date-time, uuid), $ref
 * to "#/$defs/..." or "#/definitions/...", and the annotations (title,
 * description, default, examples, $schema, $id, $comment, deprecated,
 * readOnly, writeOnly). Any other keyword is refused with its name, so a
 * request never gets output that silently ignores part of its schema.
 *
 * Objects carry only the named properties, in schema order (members that
 * additionalProperties would also allow are not generated, except for an
 * object with no properties, which becomes a map), so the output always
 * validates, with one exception: oneOf is generated as anyOf (as llama.cpp
 * does), so a value matching two overlapping alternatives can come out.
 * "required" may only name properties the schema defines (the grammar
 * could not generate the others). Whitespace follows llama.cpp's `space`.
 */

#include "api/json_value.h"
#include <stddef.h>

typedef struct SchemaGbnf SchemaGbnf;

/* A grammar under construction, holding llama.cpp's `space` rule. NULL out
 * of memory. */
SchemaGbnf *schema_gbnf_new(void);
void schema_gbnf_free(SchemaGbnf *sg);

/* Adds the rules for `schema` ($refs resolve against `root`, the document
 * the schema came from) under a name derived from `name`. Returns the rule
 * name (owned by sg), or NULL on an error (schema_gbnf_error says which). */
const char *schema_gbnf_add(SchemaGbnf *sg, const JsonValue *schema, const JsonValue *root,
                            const char *name);

/* Adds a rule with a body written in GBNF (it may name rules added before).
 * `name` is used as given. Returns 0, or -1 on an error. */
int schema_gbnf_rule(SchemaGbnf *sg, const char *name, const char *body);

/* Writes `s` (n bytes) as a GBNF string literal into a heap string, e.g.
 * for schema_gbnf_rule bodies. NULL out of memory. */
char *schema_gbnf_literal(const char *s, size_t n);

/* The grammar text (heap), or NULL on an error. sg stays usable. */
char *schema_gbnf_text(SchemaGbnf *sg);

const char *schema_gbnf_error(const SchemaGbnf *sg);

/* The whole schema as a grammar whose root is the schema. Returns heap GBNF
 * text, or NULL with the reason in err (naming the keyword when one is not
 * supported). */
char *json_schema_to_gbnf(const JsonValue *schema, char *err, size_t err_size);

#endif /* TN_JSON_SCHEMA_H */
