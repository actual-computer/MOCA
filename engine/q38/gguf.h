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
const QTensor *q_find(const QShard *, const char *);
