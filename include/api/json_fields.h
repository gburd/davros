#ifndef TN_JSON_FIELDS_H
#define TN_JSON_FIELDS_H

/*
 * json_fields.h — read individual top-level fields of a small JSON object
 * (for the simple endpoints: watermark detect, config). Shares the
 * string/number decoding of json_parse.c.
 */

/* Heap copy of a top-level string field, or NULL if absent / not a string. */
char *json_field_string(const char *json_body, const char *key);

/* 1 and *out set if the top-level field exists and is a number, else 0. */
int json_field_number(const char *json_body, const char *key, double *out);

/* 1 and *out (0/1) set if the top-level field exists and is a boolean, else 0. */
int json_field_bool(const char *json_body, const char *key, int *out);

/* Heap copy of a top-level number field's literal text ("0.7", "-1"), so a
 * value can be stored exactly as sent; NULL if absent / not a number. */
char *json_field_number_text(const char *json_body, const char *key);

/* Top-level array of strings: up to max heap copies into out[]. Returns the
 * count, or -1 if absent / not an array of strings (nothing allocated). */
int json_field_string_list(const char *json_body, const char *key, char **out, int max);

/* Top-level array of integers (exact, no fraction or exponent): up to max
 * into out[]. Returns the count, -1 if absent / not such an array, -2 if it
 * holds more than max. */
int json_field_int_list(const char *json_body, const char *key, long long *out, int max);

/* A completions "prompt" given as token ids: [id, ...] (one prompt) or
 * [[id, ...], ...]. Returns the number of prompts, each one's ids in a heap
 * array ids[i] of lens[i] entries (caller frees them); 0 when the field is
 * absent or not token ids (a string, or an array of strings); -1 when
 * malformed (an id that is not a non-negative integer, or a mix of shapes);
 * -2 for more than max prompts. Nothing is left allocated on -1 or -2. */
int json_field_token_prompts(const char *json_body, const char *key, int **ids, int *lens, int max);

#endif /* TN_JSON_FIELDS_H */
