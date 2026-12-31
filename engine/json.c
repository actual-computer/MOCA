// Minimal JSON parser: enough for config.json and the weights manifest (~10^5 entries).
#include "engine.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { const char *p, *e; int depth; } jp;

static void ws(jp *s) { while (s->p < s->e && (*s->p == ' ' || *s->p == '\n' || *s->p == '\r' || *s->p == '\t')) s->p++; }

static int phex4(const char *p) {
  int v = 0;
  for (int i = 0; i < 4; i++) {
    int c = p[i];
    if (c >= '0' && c <= '9') c -= '0';
    else if (c >= 'a' && c <= 'f') c -= 'a' - 10;
    else if (c >= 'A' && c <= 'F') c -= 'A' - 10;
    else return -1;
    v = (v << 4) | c;
  }
  return v;
}

static char *put_utf8(char *w, uint32_t cp) {
  if (cp < 0x80) *w++ = (char)cp;
  else if (cp < 0x800) { *w++ = (char)(0xc0 | (cp >> 6)); *w++ = (char)(0x80 | (cp & 0x3f)); }
  else if (cp < 0x10000) { *w++ = (char)(0xe0 | (cp >> 12)); *w++ = (char)(0x80 | ((cp >> 6) & 0x3f)); *w++ = (char)(0x80 | (cp & 0x3f)); }
  else { *w++ = (char)(0xf0 | (cp >> 18)); *w++ = (char)(0x80 | ((cp >> 12) & 0x3f)); *w++ = (char)(0x80 | ((cp >> 6) & 0x3f)); *w++ = (char)(0x80 | (cp & 0x3f)); }
  return w;
}

static char *pstr(jp *s) {  // at opening quote
  if (s->p >= s->e || *s->p != '"') return NULL;
  s->p++;
  const char *st = s->p;
  while (s->p < s->e && *s->p != '"') {
    if (*s->p == '\\') { s->p++; if (s->p >= s->e) return NULL; }
    s->p++;
  }
  if (s->p >= s->e) return NULL;
  char *o = malloc((size_t)(s->p - st) + 1), *w = o;
  for (const char *q = st; q < s->p; q++) {
    if (*q == '\\' && q + 1 < s->p) {
      q++;
      switch (*q) {
        case 'n': *w++ = '\n'; break; case 'r': *w++ = '\r'; break; case 't': *w++ = '\t'; break;
        case 'b': *w++ = '\b'; break; case 'f': *w++ = '\f'; break;
        case 'u':
          if (q + 4 < s->p) {
            int h = phex4(q + 1); q += 4;
            if (h >= 0) {
              uint32_t cp = (uint32_t)h;
              if (cp >= 0xd800 && cp <= 0xdbff && q + 6 < s->p && q[1] == '\\' && q[2] == 'u') {
                int lo = phex4(q + 3);
                if (lo >= 0xdc00 && lo <= 0xdfff) { cp = 0x10000 + (((cp - 0xd800) << 10) | (uint32_t)(lo - 0xdc00)); q += 6; }
              }
              if (!cp) { free(o); return NULL; }   // C strings: a NUL would silently cut the text
              w = put_utf8(w, cp);
            } else *w++ = '?';
          } else *w++ = '?';
          break;
        default: *w++ = *q;
      }
    } else *w++ = *q;
  }
  *w = 0; s->p++;
  return o;
}

static int pval(jp *s, jval *v);

static int pcoll(jp *s, jval *v, int obj) {
  s->p++;
  int cap = 8, n = 0;
  jval *k = calloc(cap, sizeof(jval)); const char **keys = obj ? calloc(cap, sizeof(char *)) : NULL;
  v->t = obj ? J_OBJ : J_ARR; v->kids = k; v->keys = keys; v->n = 0;
  ws(s);
  if (s->p < s->e && *s->p == (obj ? '}' : ']')) { s->p++; return 0; }
  for (;;) {
    if (n == cap) {
      cap *= 2; k = realloc(k, sizeof(jval) * cap); v->kids = k;
      if (obj) { keys = realloc(keys, sizeof(char *) * cap); v->keys = keys; }
    }
    ws(s);
    if (s->p >= s->e) return -1;
    if (obj) {
      if (*s->p != '"') return -1;
      char *ks = pstr(s); if (!ks) return -1;
      keys[n] = ks; memset(&k[n], 0, sizeof(jval)); v->n = n + 1;
      ws(s); if (s->p >= s->e || *s->p != ':') return -1;
      s->p++;
    } else { memset(&k[n], 0, sizeof(jval)); v->n = n + 1; }
    if (pval(s, &k[n])) return -1;
    n++; ws(s);
    if (s->p < s->e && *s->p == ',') { s->p++; continue; }
    if (s->p < s->e && *s->p == (obj ? '}' : ']')) { s->p++; break; }
    return -1;
  }
  return 0;
}

static int pval(jp *s, jval *v) {
  ws(s); memset(v, 0, sizeof *v);
  if (s->p >= s->e) return -1;
  size_t rem = (size_t)(s->e - s->p);
  char c = *s->p;
  if (c == '{' || c == '[') { if (s->depth >= 256) return -1; s->depth++; int r = pcoll(s, v, c == '{'); s->depth--; return r; }
  if (c == '"') { char *str = pstr(s); if (!str) return -1; v->t = J_STR; v->str = str; return 0; }
  if (rem >= 4 && !strncmp(s->p, "true", 4)) { v->t = J_BOOL; v->num = 1; s->p += 4; return 0; }
  if (rem >= 5 && !strncmp(s->p, "false", 5)) { v->t = J_BOOL; v->num = 0; s->p += 5; return 0; }
  if (rem >= 4 && !strncmp(s->p, "null", 4)) { v->t = J_NULL; s->p += 4; return 0; }
  if (rem >= 8 && !strncmp(s->p, "Infinity", 8)) { v->t = J_NUM; v->num = INFINITY; s->p += 8; return 0; }
  if (rem >= 3 && !strncmp(s->p, "NaN", 3)) { v->t = J_NUM; v->num = NAN; s->p += 3; return 0; }
  char *end; v->num = strtod(s->p, &end);
  if (end == s->p || end > s->e) return -1;
  v->t = J_NUM; s->p = end; return 0;
}

static void jfree_val(jval *v) {
  if (v->t == J_STR) free((void *)v->str);
  else if (v->t == J_ARR || v->t == J_OBJ) {
    for (int i = 0; i < v->n; i++) {
      if (v->keys) free((void *)v->keys[i]);
      jfree_val(&v->kids[i]);
    }
    free(v->kids); free(v->keys);
  }
}

void json_free(jval *v) { if (!v) return; jfree_val(v); free(v); }

jval *json_parse(const char *text, size_t len) {
  jp s = {text, text + len, 0}; jval *v = calloc(1, sizeof *v);
  if (pval(&s, v)) { json_free(v); return NULL; }
  return v;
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
