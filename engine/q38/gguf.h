#pragma once
#include <stdint.h>
#include <stddef.h>
typedef struct {
    char name[128];
    uint32_t type, rank;
    uint64_t dim[4], offset, bytes;
} QTensor;
typedef struct {
    const uint8_t *data;
    size_t length, count;
    QTensor *tensors;
} QShard;
int q_open(QShard *, const char *);
void q_close(QShard *);
typedef enum { Q_TEXT, Q_VISION, Q_MTP } QSchema;
// Two parsed shards for text, one for either auxiliary model.
int q_schema(const QShard *, QSchema);
int q_open_aux(QShard *, const char *, QSchema);
const QTensor *q_find(const QShard *, const char *);
