# pytest-split example

A tiny pytest suite sharded across CI jobs with pytest-split. Each
shard compiles only the graphs its tests touch, yet compiled objects
are content-addressed, so the union over all shards covers the whole
suite. That split-invariance is exactly the property the cache
actions depend on.

## What a consumer needs

The restore and save step pair per shard, plus the two portability
env vars. The shard matrix is the consumer's:

```yaml
strategy:
  matrix:
    group: [1, 2]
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
    run: pytest examples/pytest-split --splits 2 --group ${{ matrix.group }}
  - name: Save PyTensor compile cache slice
    uses: williambdean/pytensor-cache/save@v0.2.0
    with:
      toolchain-hash: ${{ steps.pytensor-cache.outputs.hash }}
      artifact-name: pytensor-cache-py3.13-split-${{ matrix.group }}
```

This repo's own CI runs the same pair with `uses: ./restore` and
`uses: ./save`; see the `pytest-split` job in
`.github/workflows/examples.yml`. Without a durations file the split
is by collection order, which is enough for the example.

## What is deliberately not part of the action

- Sharding tool choice: the shard count, the grouping algorithm, and
  any durations file are the consumer's. The cache key carries only
  the toolchain, never the group.
- Runner choice: any runner with the pinned toolchain works.

The action only restores and saves the compile cache.
