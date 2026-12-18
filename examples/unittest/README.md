# unittest example

A tiny suite on the stdlib unittest runner, no pytest installed. It
shows the cache actions do not assume any particular test runner:
anything that compiles PyTensor between restore and save benefits.

## What a consumer needs

The restore and save step pair around the test command, plus the two
portability env vars:

```yaml
env:
  NUMBA_CPU_NAME: generic
  PYTENSOR_FLAGS: base_compiledir=${{ github.workspace }}/.pytensor
steps:
  - name: Restore PyTensor compile cache
    id: pytensor-cache
    uses: williambdean/pytensor-cache/restore@v0.3.0
    with:
      python-version: "3.13"
  - name: Run tests
    run: python -m unittest discover -s examples/unittest
  - name: Save PyTensor compile cache slice
    uses: williambdean/pytensor-cache/save@v0.3.0
    with:
      toolchain-hash: ${{ steps.pytensor-cache.outputs.hash }}
      artifact-name: pytensor-cache-py3.13-unittest
```

This repo's own CI runs the same pipeline with `uses: ./restore`,
`uses: ./save`, and `uses: ./combine`; see the `unittest` and
`combine_pytensor_cache` jobs in `.github/workflows/examples.yml`.


Restore and save alone never produce a cross-run hit: restores
read only `actions/cache` entries, and the union a later run can
hit is published only by the single-writer combine job. Add one
combine job consuming the slice pattern with the `combine`
action; see the root README for its inputs.

## What is deliberately not part of the action

- Sharding tool choice: unittest has no sharding story here, and the
  action has no opinion about one.
- Runner choice: any runner with the pinned toolchain works.

The action only restores and saves the compile cache.
