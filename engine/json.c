// Minimal JSON parser: enough for config.json and the weights manifest (~10^5 entries).
#include "engine.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { const char *p, *e; } jp;

static void ws(jp *s) { while (s->p < s->e && (*s->p == ' ' || *s->p == '\n' || *s->p == '\r' || *s->p == '\t')) s->p++; }

static char *pstr(jp *s) {  // at opening quote
  s->p++;
  const char *st = s->p; size_t n = 0;
  while (s->p < s->e && *s->p != '"') { if (*s->p == '\\') s->p++; s->p++; n++; }
  char *o = malloc(n + 1), *w = o;
  for (const char *q = st; q < s->p; q++) {
    if (*q == '\\') {
      q++;
      switch (*q) { case 'n': *w++ = '\n'; break; case 't': *w++ = '\t'; break;
        case 'u': *w++ = '?'; q += 4; break; default: *w++ = *q; }
    } else *w++ = *q;
  }
  *w = 0; s->p++;
  return o;
}

static int pval(jp *s, jval *v);

static int pcoll(jp *s, jval *v, int obj) {
  s->p++;
  int cap = 8, n = 0;
  jval *k = malloc(sizeof(jval) * cap); const char **keys = obj ? malloc(sizeof(char *) * cap) : NULL;
  ws(s);
  if (*s->p == (obj ? '}' : ']')) { s->p++; goto done; }
  for (;;) {
    if (n == cap) { cap *= 2; k = realloc(k, sizeof(jval) * cap); if (obj) keys = realloc(keys, sizeof(char *) * cap); }
    ws(s);
    if (obj) { if (*s->p != '"') return -1; keys[n] = pstr(s); ws(s); if (*s->p != ':') return -1; s->p++; }
    if (pval(s, &k[n])) return -1;
    n++; ws(s);
    if (*s->p == ',') { s->p++; continue; }
    if (*s->p == (obj ? '}' : ']')) { s->p++; break; }
    return -1;
  }
done:
  v->t = obj ? J_OBJ : J_ARR; v->kids = k; v->keys = keys; v->n = n;
  return 0;
}

static int pval(jp *s, jval *v) {
  ws(s); memset(v, 0, sizeof *v);
  char c = *s->p;
  if (c == '{') return pcoll(s, v, 1);
  if (c == '[') return pcoll(s, v, 0);
  if (c == '"') { v->t = J_STR; v->str = pstr(s); return 0; }
  if (!strncmp(s->p, "true", 4)) { v->t = J_BOOL; v->num = 1; s->p += 4; return 0; }
  if (!strncmp(s->p, "false", 5)) { v->t = J_BOOL; v->num = 0; s->p += 5; return 0; }
  if (!strncmp(s->p, "null", 4)) { v->t = J_NULL; s->p += 4; return 0; }
  if (!strncmp(s->p, "Infinity", 8)) { v->t = J_NUM; v->num = INFINITY; s->p += 8; return 0; }
  if (!strncmp(s->p, "NaN", 3)) { v->t = J_NUM; v->num = NAN; s->p += 3; return 0; }
  char *end; v->num = strtod(s->p, &end);
  if (end == s->p) return -1;
  v->t = J_NUM; s->p = end; return 0;
}

jval *json_parse(const char *text, size_t len) {
  jp s = {text, text + len}; jval *v = malloc(sizeof *v);
  return pval(&s, v) ? NULL : v;
}

jval *json_get(const jval *o, const char *key) {
  if (!o || o->t != J_OBJ) return NULL;
  for (int i = 0; i < o->n; i++) if (!strcmp(o->keys[i], key)) return &o->kids[i];
  return NULL;
}

double json_num(const jval *o, const char *key, double d) {
  jval *v = json_get(o, key);
  return (v && (v->t == J_NUM || v->t == J_BOOL)) ? v->num : d;
}
