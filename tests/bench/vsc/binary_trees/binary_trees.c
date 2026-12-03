#include <stdio.h>
#include <stdlib.h>

#define DEPTH 20
#define REPS 20

typedef struct Node {
    long value;
    struct Node *left, *right;
} Node;

static Node *build(int depth, long value) {
    if (depth == 0) return NULL;
    Node *n = malloc(sizeof(Node));
    n->value = value;
    n->left = build(depth - 1, value * 2);
    n->right = build(depth - 1, value * 2 + 1);
    return n;
}

static long walk(const Node *node) {
    if (!node) return 0;
    return node->value + walk(node->left) + walk(node->right);
}

static void release(Node *node) {
    if (!node) return;
    release(node->left);
    release(node->right);
    free(node);
}

int main(void) {
    long total = 0;
    for (int rep = 0; rep < REPS; rep++) {
        Node *tree = build(DEPTH, 1);
        total = (total + walk(tree)) % 1000000007L;
        release(tree);
    }
    printf("%d\n%ld\n", DEPTH, total);
    return 0;
}
