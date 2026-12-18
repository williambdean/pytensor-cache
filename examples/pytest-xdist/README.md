# pytest-xdist example

A tiny pytest suite run under pytest-xdist workers. Workers compile
concurrently into the same compile directory, so this style also
exercises the cache's behavior under in-job parallelism.

## What a consumer needs

The restore and save step pair around the test step, plus the two
portability env vars. The only xdist-specific part is the `-n`
argument on the pytest line:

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
    run: pytest examples/pytest-xdist -n 2
  - name: Save PyTensor compile cache slice
    uses: williambdean/pytensor-cache/save@v0.2.0
    with:
      toolchain-hash: ${{ steps.pytensor-cache.outputs.hash }}
      artifact-name: pytensor-cache-py3.13-xdist
```

This repo's own CI runs the same pair with `uses: ./restore` and
`uses: ./save`; see the `pytest-xdist` job in
`.github/workflows/examples.yml`.

## What is deliberately not part of the action

- Sharding tool choice: the worker count and distribution strategy
  are the consumer's; the action never runs pytest itself.
- Runner choice: any runner with the pinned toolchain works; the
  restore action computes the toolchain hash on the runner.

The action only restores and saves the compile cache.
