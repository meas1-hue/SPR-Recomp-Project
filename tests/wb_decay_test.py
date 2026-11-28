"""CPU check of the narrowed write-back's written extent in vk_memory.c (wb_limit, wb_learn); no Vulkan device.

Usage: python tests/wb_decay_test.py --cc /path/to/clang --deps /path/to/runtime/deps

Why it matters (issue #46): Raiders' tile shaders bind a 53 MiB span and write about its first 1.6 MiB, so each
write-back compares only up to the learned extent (hwm) plus a margin. hwm used to only grow: one write near the end of
the span left every later write-back comparing all 53 MiB for the rest of the session (35 fps against 55 in the
reporter's runs). With TOTK_WB_DECAY=1, hwm must come back down after WB_DECAY_FULLS whole compares that find nothing
past half of it, and must not come down while writes still reach that far. In every mode, a whole compare must still come
every WB_FULL_EVERY-th write-back, because that is what bounds how late GPU bytes past the narrowed end reach guest
memory. Without the knob, the old behaviour must stay exactly as it was.

The fixture includes vk_memory.c itself and drives the two functions with the extents a write-back would find. It does
not run a real write-back, so it says nothing about the time saved in a game.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

FIXTURE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vk_memory.c"

static unsigned checks, failures;
#define CHECK(c) do { checks++; if (!(c)) { failures++; fprintf(stderr, "wb check line %d\n", __LINE__); } } while (0)

int rt_knob(const char *name, const char *def) {   // the same reading as perf.c rt_knob, from the environment
    char key[64];
    snprintf(key, sizeof key, "TOTK_%s", name);
    const char *e = getenv(key);
    if (!e || !*e) e = def;
    return !strcmp(e, "ab") ? 2 : strcmp(e, "0") != 0;
}
void rt_log(const char *fmt, ...) { (void)fmt; }

#define SPAN_ADDR 0x582f87000ull
#define SPAN_SIZE 56000128ull            /* the span of issue #46 */
#define MIB (1ull << 20)

// One write-back of the span that finds differing bytes up to `written` (0: none); returns the bytes it compared.
static uint64_t write_back(uint64_t written) {
    WbSpan *sp;
    uint64_t lim = wb_limit(SPAN_ADDR, SPAN_SIZE, &sp);
    CHECK(sp != NULL);
    uint64_t last = written < lim ? written : lim;   // a compare only finds what lies below its limit
    wb_learn(sp, lim == SPAN_SIZE, last);
    return lim;
}
static uint64_t hwm(void) { WbSpan *sp; wb_limit(SPAN_ADDR, SPAN_SIZE, &sp); sp->n--; return sp->hwm; }

int main(int argc, char **argv) {
    int decay = argc > 1 && !strcmp(argv[1], "decay");
    // the game's usual pattern: about 1.6 MiB written each time
    for (int i = 0; i < 16; i++) write_back(1600 * 1024);
    CHECK(hwm() == 1600 * 1024);
    // one write reaches the end of the span (a transition, a clear): the extent grows to all of it at once
    write_back(SPAN_SIZE);
    CHECK(hwm() == SPAN_SIZE);
    // back to the usual pattern for 8 x WB_FULL_EVERY x 2 write-backs
    int fulls = 0, n = WB_DECAY_FULLS * WB_FULL_EVERY * 2;
    uint64_t compared_least = SPAN_SIZE;   // the narrowest compare of the last WB_FULL_EVERY write-backs
    for (int i = 0; i < n; i++) {
        uint64_t lim = write_back(1600 * 1024);
        fulls += lim == SPAN_SIZE;
        if (i >= n - WB_FULL_EVERY && lim < compared_least) compared_least = lim;
    }
    if (decay) {
        CHECK(hwm() == 1600 * 1024);                 // came back down to what the game writes
        CHECK(compared_least < 4 * MIB);             // so narrowed write-backs compare ~2 MiB again, not 53 MiB
    } else {
        CHECK(hwm() == SPAN_SIZE);                   // without the knob, as before: it stays at the whole span
        CHECK(compared_least == SPAN_SIZE);
    }
    // in either mode a whole compare still comes every WB_FULL_EVERY-th write-back: the late-bytes bound holds
    CHECK(fulls >= n / WB_FULL_EVERY);
    int gap = 0, worst = 0;
    for (int i = 0; i < 64; i++) {
        if (write_back(1600 * 1024) == SPAN_SIZE) gap = 0; else if (++gap > worst) worst = gap;
    }
    CHECK(worst <= WB_FULL_EVERY - 1);

    // a write past the narrowed end is found by the next whole compare at the latest, and raises the extent at once
    for (int i = 0; i < WB_FULL_EVERY; i++) write_back(SPAN_SIZE);
    CHECK(hwm() == SPAN_SIZE);
    // writes that keep reaching past half the extent must keep it where it is
    for (int i = 0; i < n; i++) write_back(SPAN_SIZE * 3 / 4);
    CHECK(hwm() == SPAN_SIZE);

    // a write past the extent always raises it at once, in both modes
    if (decay) {
        for (int i = 0; i < n * 2; i++) write_back(1600 * 1024);
        CHECK(hwm() == 1600 * 1024);
        for (int i = 0; i < WB_FULL_EVERY; i++) write_back(20 * MIB);   // the next whole compare sees it
        CHECK(hwm() == 20 * MIB);
    }
    printf("%u checks, %u failures\n", checks, failures);
    return failures != 0;
}
'''

CASES = [  # (TOTK_WB_DECAY, mode the fixture checks)
    (None, 'keep'),
    ('0', 'keep'),
    ('ab', 'keep'),
    ('1', 'decay'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC') or shutil.which('clang'))
    parser.add_argument('--deps', type=Path, default=ROOT / 'runtime/deps')
    args = parser.parse_args()
    if not args.cc:
        parser.error('pass --cc with the project Clang executable')
    include = args.deps / 'include' if (args.deps / 'include').is_dir() else args.deps
    vma = next((p.parent for p in include.rglob('vk_mem_alloc.h')), None) if include.is_dir() else None
    if vma is None:
        parser.error('--deps must contain vk_mem_alloc.h (directly or under include/)')
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'wb_fixture.c'
        src.write_text(FIXTURE)
        exe = Path(tmp) / ('wb_fixture.exe' if os.name == 'nt' else 'wb_fixture')
        command = [args.cc, '-std=gnu11', '-O1', '-w', f'-I{ROOT / "runtime"}', f'-I{include}', f'-I{vma}',
                   '-Wl,--unresolved-symbols=ignore-all', str(src), '-o', str(exe)]
        built = subprocess.run(command, capture_output=True, text=True, timeout=180)
        assert built.returncode == 0, built.stdout + built.stderr
        for value, mode in CASES:
            env = {k: v for k, v in os.environ.items() if k not in ('TOTK_WB_DECAY', 'DKB_WB_NARROW')}
            if value is not None:
                env['TOTK_WB_DECAY'] = value
            ran = subprocess.run([str(exe), mode], capture_output=True, text=True, timeout=20, env=env)
            count = re.search(r'(\d+) checks, (\d+) failures', ran.stdout)
            assert count and int(count[2]) == 0 and ran.returncode == 0, (value, ran.stdout + ran.stderr)
            print(f'TOTK_WB_DECAY={value!s:5} -> {mode}: {count[1]} checks pass')
    print('write-back extent decay: ok')


if __name__ == '__main__':
    main()
