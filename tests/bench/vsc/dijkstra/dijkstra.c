#include <stdio.h>
#include <stdlib.h>

#define W 700L
#define SOURCES 24
#define INF (1L << 60)

static long push(long *heap, long size, long key) {
    long i = size;
    heap[i] = key;
    while (i > 0) {
        long parent = (i - 1) >> 1;
        if (heap[parent] <= heap[i]) break;
        long t = heap[parent];
        heap[parent] = heap[i];
        heap[i] = t;
        i = parent;
    }
    return size + 1;
}

static long pop(long *heap, long size) {
    long last = size - 1;
    heap[0] = heap[last];
    long i = 0;
    for (;;) {
        long l = 2 * i + 1;
        if (l >= last) break;
        long c = l;
        if (l + 1 < last && heap[l + 1] < heap[l]) c = l + 1;
        if (heap[i] <= heap[c]) break;
        long t = heap[c];
        heap[c] = heap[i];
        heap[i] = t;
        i = c;
    }
    return last;
}

static long dijkstra(const long *cost, long *dist, long *heap, long n, long w, long src) {
    for (long i = 0; i < n; i++) dist[i] = INF;
    dist[src] = 0;
    long size = push(heap, 0, src);
    long settled = 0;
    while (size > 0) {
        long top = heap[0];
        size = pop(heap, size);
        long u = top & 0xFFFFF;
        long d = top >> 20;
        if (d > dist[u]) continue;
        settled++;
        long x = u % w;
        if (x > 0) {
            long nd = d + cost[u - 1];
            if (nd < dist[u - 1]) { dist[u - 1] = nd; size = push(heap, size, (nd << 20) | (u - 1)); }
        }
        if (x < w - 1) {
            long nd = d + cost[u + 1];
            if (nd < dist[u + 1]) { dist[u + 1] = nd; size = push(heap, size, (nd << 20) | (u + 1)); }
        }
        if (u >= w) {
            long nd = d + cost[u - w];
            if (nd < dist[u - w]) { dist[u - w] = nd; size = push(heap, size, (nd << 20) | (u - w)); }
        }
        if (u + w < n) {
            long nd = d + cost[u + w];
            if (nd < dist[u + w]) { dist[u + w] = nd; size = push(heap, size, (nd << 20) | (u + w)); }
        }
    }
    return settled;
}

int main(void) {
    long n = W * W;
    long *cost = malloc(n * sizeof(long)), *dist = malloc(n * sizeof(long));
    long *heap = malloc((4 * n + 8) * sizeof(long));
    for (long i = 0; i < n; i++) cost[i] = 1 + (((i * 2654435761L) >> 7) % 9);
    long total = 0, far = 0, settled = 0;
    for (long s = 0; s < SOURCES; s++) {
        settled += dijkstra(cost, dist, heap, n, W, (s * 104729) % n);
        for (long i = 0; i < n; i++) {
            total += dist[i];
            if (dist[i] > far) far = dist[i];
        }
    }
    printf("%ld\n%ld\n%ld\n", settled, total, far);
    return 0;
}
