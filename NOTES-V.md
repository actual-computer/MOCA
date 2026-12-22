# NOTES-V (cua-eval/: computer-use evaluation, role V)

## GPU lock (phase-4 agent: please honor)
While V runs model inference it holds an exclusive `flock` on `/tmp/nm5-gpu.lock` (file content says who
holds it). Please take the same lock around your GPU benchmarks and real-weight evals, e.g.
`flock /tmp/nm5-gpu.lock NM5_BACKEND=metal bench/run.sh m5 ...` or in Python
`fcntl.flock(os.open('/tmp/nm5-gpu.lock', os.O_CREAT|os.O_RDWR), fcntl.LOCK_EX)`.
V takes the lock per benchmark item (seconds at a time), so waiting is short. V publishes no speed numbers
measured while the GPU was shared; latencies below are for orientation only.
V does not edit engine/ or metal/: it builds a private snapshot of HEAD (`git archive HEAD engine metal kernels`)
into cua-eval/build/snap and links its own drivers (cua-eval/m5vl.c, vis_dump.c) against those objects.

Status: in progress (see cua-eval/README.md when done).
