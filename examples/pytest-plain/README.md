# pytest-plain example

A tiny pytest suite (no plugins) that exercises real PyTensor
compilation, for self-dogfooding the pytensor-cache actions. The
tests build small graphs in the default compile mode and check them
against NumPy, so the compile cache under `base_compiledir` gains
real numba objects.

## What a consumer needs

The restore and save step pair around the test step, plus the two
portability env vars:

```yaml
env:
  NUMBA_CPU_NAME: generic
  PYTENSOR_FLAGS: base_compiledir=${{ github.workspace }}/.pytensor
steps:
  - name: Restore PyTensor compile cache
    id: pytensor-cache
    uses: williambdean/pytensor-cache/restore@v0.2.0
    with:
      python-version: "3.13"
  - name: Run tests
    run: pytest examples/pytest-plain
  - name: Save PyTensor compile cache slice
    uses: williambdean/pytensor-cache/save@v0.2.0
    with:
      toolchain-hash: ${{ steps.pytensor-cache.outputs.hash }}
      artifact-name: pytensor-cache-py3.13-plain
```

This repo's own CI runs the same pair with `uses: ./restore` and
`uses: ./save`; see the `pytest-plain` job in
`.github/workflows/examples.yml`.

## What is deliberately not part of the action

- Sharding tool choice: this example shards nothing. Consumers pick
  pytest-split, pytest-xdist, or neither.
- Runner choice: any runner with the pinned toolchain works; the
  restore action computes the toolchain hash on the runner.

The action only restores and saves the compile cache.
