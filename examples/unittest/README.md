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
    uses: williambdean/pytensor-cache/restore@v0.2.0
    with:
      python-version: "3.13"
  - name: Run tests
    run: python -m unittest discover -s examples/unittest
  - name: Save PyTensor compile cache slice
    uses: williambdean/pytensor-cache/save@v0.2.0
    with:
      toolchain-hash: ${{ steps.pytensor-cache.outputs.hash }}
      artifact-name: pytensor-cache-py3.13-unittest
```

This repo's own CI runs the same pair with `uses: ./restore` and
`uses: ./save`; see the `unittest` job in
`.github/workflows/examples.yml`.

## What is deliberately not part of the action

- Sharding tool choice: unittest has no sharding story here, and the
  action has no opinion about one.
- Runner choice: any runner with the pinned toolchain works.

The action only restores and saves the compile cache.
