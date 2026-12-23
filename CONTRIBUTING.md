# Contributing to MOCA

MOCA (Metal Open Computer Agent) is Actual Computer's from-scratch C + Metal inference engine for NVIDIA Nemotron 3.5 Super VL on Apple M5 Max.

- **There is no review SLA.** Maintainers review open pull requests periodically. A pull request that arrives with the evidence below can be picked up quickly; one without it usually cannot.
- **CI does not run on pull requests from forks.** Build and test jobs run for maintainers' pull requests only, so a pull request from a fork shows no CI results. Two labels are applied automatically from the description and commits: `needs-evidence` and `needs-dco` (see below). Each is removed once an update to the pull request fixes it.
- **Issues are off; Discussions are on.** Use Discussions for questions and proposals. Report security problems privately (see [SECURITY.md](SECURITY.md)).

## What a pull request needs

The [pull request template](.github/pull_request_template.md) asks for these; empty sections get the `needs-evidence` label.

- **Hardware and OS** for every measurement: Apple silicon SoC, macOS version, Xcode / Metal toolchain version, and build flags.
- **Exact commands**, so a maintainer can rerun them.
- **Correctness:** `make test` output. For kernel or numerics changes, include accuracy gate results (`engine/test/eval_real.sh` top-1 agreement and mean KL vs `CONTRACT.md` v1.1). For changes described as bitwise identical, include sha256 hashes of logits or outputs before and after.
- **Performance:** Interleaved before/after benchmarks on an idle M5 Max (best of 3), reporting both what got faster and what got slower. Write "not a performance change" if it is not one.
- **A regression test** for bug fixes, failing before the fix and passing after.
- One focused change per pull request.

## Sign-off and license

Contributions are accepted under the Apache-2.0 license of this repository. Every commit needs a [Developer Certificate of Origin](https://developercertificate.org/) sign-off (`git commit -s`), certifying that you have the right to submit it under that license. Commits without one get the `needs-dco` label.

## AI assistance

AI-assisted contributions are fine. Say how AI was used in the pull request, review every line yourself, and be ready to explain it. You are responsible for the change however it was produced.

## Stale pull requests

A pull request with no activity for 30 days is marked stale and closed 14 days later. Reopen it with updated evidence whenever you like.
