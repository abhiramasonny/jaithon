// Checks that the shape cache keeps a live class and drops a dead one across collections of either mark epoch.
#include "common/common.h"
#include "vm/gc.h"
#include "vm/object/object.h"
#include "vm/vm.h"

#include <stdio.h>
#include <stdlib.h>

static int gFailures = 0;
static int gChecks = 0;

static void expect(bool ok, const char *what, int round) {
    gChecks++;
    if (ok) return;
    fprintf(stderr, "FAIL: collection %d: %s\n", round, what);
    gFailures++;
}

int main(void) {
    setenv("JAITHON_NO_JIT", "1", 1);
    jaiVMInit();

    ObjClass *live = jaiClassNew(jaiStringInternC("ShapeCacheLive"), NULL);
    jaiPushRoot(OBJ_VAL(live));
    expect(live->shapeId != 0, "the live class has a shape id", 0);
    jaiClassRememberShape(live);

    for (int round = 1; round <= 4; round++) {
        uint64_t before = vm.gc->collections;
        jaiGCCollect();
        expect(vm.gc->collections == before + 1, "the collection ran", round);
        ObjClass *found = NULL;
        expect(jaiClassForShape(live->shapeId, &found) && found == live,
               "the live class is still found by its shape", round);
        if (gFailures != 0) break;
    }

    if (gFailures == 0) {
        ObjClass *dead = jaiClassNew(jaiStringInternC("ShapeCacheDead"), NULL);
        uint32_t deadShape = dead->shapeId;
        jaiClassRememberShape(dead);
        for (int round = 5; round <= 6; round++) {
            jaiGCCollect();
            ObjClass *found = NULL;
            expect(!jaiClassForShape(deadShape, &found),
                   "the dead class is gone from the cache", round);
            if (gFailures != 0) break;
        }
    }

    printf("shape cache across collections: %d checks, %d failures\n",
           gChecks, gFailures);
    return gFailures == 0 ? 0 : 1;
}
