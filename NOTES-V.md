# NOTES-V (cua-eval/: computer-use evaluation, role V)

## GPU lock (shared with phase-4)
Protocol = phase-4's `bench/gpulock.sh`: the GPU is held while `/tmp/nm5-gpu.lock` EXISTS (atomic noclobber /
O_EXCL create with `<pid> <date> <who>`), released by deleting it. V's `cua-eval/common.py:gpu_lock` does the same,
removes a stale lock whose pid is dead, and pauses 6 s after each release so a 5 s poller gets a turn.
V holds the lock per benchmark item / agent step (tens of seconds), never for a whole run.
(Until 23:05 V used flock on a persistent file, which blocked gpulock.sh waiters; fixed, file deleted.)
V publishes no speed numbers measured while the GPU was shared; latencies in cua-eval are orientation only.

V does not edit engine/ or metal/: it builds a private snapshot of HEAD (`git archive HEAD engine metal kernels`)
into cua-eval/build/snap and links its own drivers (cua-eval/m5vl.c, vis_dump.c) against those objects.
The MLX reference parity run (end of V's work) maps ~75 GB through MLX; it evicts models/packed from page cache,
so the first engine runs after it are slower (disk reads). V will note the time in this file.

Status: in progress (results in cua-eval/README.md when done).
