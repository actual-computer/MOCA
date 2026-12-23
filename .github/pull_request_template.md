<!--
Thanks for the pull request. Please read CONTRIBUTING.md first: maintainers pick up changes that arrive with the
evidence below. Empty sections get the `needs-evidence` label.
Every commit needs a DCO sign-off (`git commit -s`).
-->

## What changed

<!-- What the change does and why. Link a discussion if there is one. -->

## Hardware and OS

<!-- Every machine you measured on: Apple silicon SoC, macOS version, Xcode / Metal toolchain version, build flags. -->

## Commands

<!-- The exact commands you ran (build, tests, benchmarks), so someone else can rerun them. -->

## Correctness

<!--
- `make test` output.
- For kernel or numerics changes: accuracy gate results (`engine/test/eval_real.sh` top-1 agreement and mean KL vs CONTRACT.md v1.1).
- For changes you describe as bitwise identical: sha256 of the logits or outputs, before and after.
-->

## Performance

<!--
Interleaved before/after benchmarks on an idle M5 Max (best of 3). Say what got slower too.
Write "not a performance change" if it is not one.
-->

## Checklist

- [ ] Every commit is signed off (DCO).
- [ ] I have the right to contribute this under the Apache-2.0 license.
- [ ] I described any AI assistance I used.
