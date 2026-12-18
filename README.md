# pytensor-cache

Reusable composite GitHub Actions to persist PyTensor/numba compile caches across CI jobs.

## TLDR

PyMC/PyTensor CI recompiles the same numba objects on every job: with the test
suite sharded across groups, each shard pays for the compiles it needs and
nothing is shared. These actions make the cache split-invariant: compiled
modules are content-addressed and the union over all groups covers the whole
suite, so the cache key carries only the toolchain (pytensor, numba, llvmlite,
numpy versions) and never the group. Two small env vars make the cache
portable across runner generations:

```yaml
env:
  NUMBA_CPU_NAME: generic
  PYTENSOR_FLAGS: base_compiledir=${{ github.workspace }}/.pytensor
```

## Actions

| Action | What it does |
| --- | --- |
| [`restore`](restore/) | Computes the toolchain hash and restores the matching compile cache. Outputs the hash and the number of restored numba objects. |
| [`save`](save/) | Archives the files this job compiled fresh (newer than the pre-test marker) and uploads them as an artifact for the combine job to union. |

### Inputs

#### restore

| Input | Required | Default | Description |
| --- | --- | --- | --- |
| `python-version` | yes | — | Python version the cache is keyed on |
| `path` | no | `.pytensor` | Path to the PyTensor/numba compile cache directory (`base_compiledir`) |

| Output | Description |
| --- | --- |
| `hash` | Toolchain hash the cache was keyed on |
| `restored` | Number of numba objects in the restored cache |

#### save

| Input | Required | Default | Description |
| --- | --- | --- | --- |
| `toolchain-hash` | yes | — | Toolchain hash the cache was keyed on (from `restore`'s `hash` output) |
| `artifact-name` | yes | — | Name for the uploaded artifact |
| `path` | no | `.pytensor` | Path to the PyTensor/numba compile cache directory (`base_compiledir`) |

## Buy-in ladder

### Step 1: restore and save in each test job

Add the env vars above, then restore before tests and save after:

```yaml
- name: Restore PyTensor compile cache
  id: pytensor-cache
  uses: williambdean/pytensor-cache/restore@v0.1.0
  with:
    python-version: ${{ matrix.python-version }}
- name: Run tests
  run: pytest --splits 6 --group ${{ matrix.group }} --durations-path .test_durations
- name: Report PyTensor compile delta
  if: always()
  env:
    RESTORED: ${{ steps.pytensor-cache.outputs.restored }}
  run: |
    after=$(ls .pytensor/numba/*.nbc 2>/dev/null | wc -l | tr -d ' ')
    before=${RESTORED:-0}
    echo "restored numba objects: $before"
    echo "fresh numba compiles:   $((after - before))"
- name: Save PyTensor compile cache slice
  if: success()
  uses: williambdean/pytensor-cache/save@v0.1.0
  with:
    toolchain-hash: ${{ steps.pytensor-cache.outputs.hash }}
    artifact-name: pytensor-cache-py${{ matrix.python-version }}-${{ matrix.group }}
```

With this alone, restores still read only `actions/cache` entries, which means
re-runs of the same workflow run (the run-id exact key) — the per-group
artifacts exist but nobody unions them yet.

### Step 2 (optional): the single-writer combine job

One job downloads every group's slice, unions them over the previous cache
entry, and publishes under a run-suffixed key, so a save can never conflict
with the entry restores are reading. Superseded entries are swept after a
successful save, leaving exactly one entry per os and python. Note the
[10 GB per-repo cache limit](https://docs.github.com/en/actions/how-tos/caching-dependencies#usage-limits)
on GitHub Actions: the union keeps it well under because each job
uploads only what it compiled fresh.

Adapted from the real thing running in
[pymc-labs/pymc-marketing](https://github.com/pymc-labs/pymc-marketing/blob/main/.github/workflows/test.yml)
(`combine_pytensor_cache` job):

```yaml
combine_pytensor_cache:
  needs: [test]
  if: ${{ !cancelled() }}
  runs-on: ubuntu-latest
  permissions:
    actions: write
    contents: read
  steps:
    - name: Download group snapshots
      uses: actions/download-artifact@v8.0.2
      with:
        pattern: pytensor-cache-py3.14-*
        path: parts
    - name: Read toolchain hash
      id: toolchain
      run: |
        # Each snapshot ships the toolchain hash its producing job
        # computed post-install, so combine keys on what the jobs
        # actually ran, not on its own (absent) environment
        shopt -s nullglob
        for t in parts/*/pytensor-cache.tgz; do
          tar xzf "$t" toolchain-hash.txt && break
        done
        shopt -u nullglob
        H=$(head -1 toolchain-hash.txt)
        echo "hash=$H" >> "$GITHUB_OUTPUT"
    - name: Restore current union for this toolchain
      uses: actions/cache/restore@55cc8345863c7cc4c66a329aec7e433d2d1c52a9 # v6.1.0
      with:
        path: .pytensor
        key: pytensor-compiled-${{ runner.os }}-py3.14-${{ steps.toolchain.outputs.hash }}-${{ github.run_id }}
        restore-keys: |
          pytensor-compiled-${{ runner.os }}-py3.14-${{ steps.toolchain.outputs.hash }}-
    - name: Union group snapshots
      run: |
        # Archives store members as .pytensor/..., so extract at the
        # workspace root; -C .pytensor would nest at .pytensor/.pytensor
        # and publish an entry PyTensor never reads
        mkdir -p .pytensor
        shopt -s nullglob
        for t in parts/*/pytensor-cache.tgz; do
          tar xzf "$t"
        done
        shopt -u nullglob
        count=$(ls -A .pytensor | wc -l | tr -d ' ')
        nbc=$(ls .pytensor/numba/*.nbc 2>/dev/null | wc -l | tr -d ' ')
        echo "union: ${count} entries, ${nbc} numba objects"
        if [ "${count}" -eq 0 ]; then
          echo "::error::union is empty; refusing to publish a cache PyTensor cannot read"
          exit 1
        fi
    - name: Save combined PyTensor compile cache
      if: github.event_name == 'push'
      uses: actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9 # v6.1.0
      with:
        path: .pytensor
        key: pytensor-compiled-${{ runner.os }}-py3.14-${{ steps.toolchain.outputs.hash }}-${{ github.run_id }}
    - name: Delete superseded cache entries
      if: github.event_name == 'push'
      env:
        GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
        KEEP_KEY: pytensor-compiled-${{ runner.os }}-py3.14-${{ steps.toolchain.outputs.hash }}-${{ github.run_id }}
        KEY_PREFIX: pytensor-compiled-${{ runner.os }}-py3.14-
      run: |
        gh cache list \
          --key "$KEY_PREFIX" \
          --json key -R "$GITHUB_REPOSITORY" --limit 100 \
          | jq -r --arg keep "$KEEP_KEY" '.[].key | select(. != $keep)' \
          | xargs -r -n1 gh cache delete -R "$GITHUB_REPOSITORY" \
          || echo "::warning::cache cleanup skipped (delete failed or raced)"
```

Only `main` ever writes the cache, so feature-branch runs restore the newest
published union and their fresh compiles are lost on failure — acceptable,
because a cold run is correct and only main's cache lineage matters.

## Related best practices (not provided here)

The action only moves the compile cache around. Other test-suite
speed practices that pair well with it are documented elsewhere;
these links are pointers, not features of this repo:

- Pruning redundant tests outright, before optimizing anything:
  a pass that removed 310 redundant tests without losing coverage in
  [test: remove 310 redundant tests without losing coverage
  (pymc-labs/pymc-marketing PR #3403)](https://github.com/pymc-labs/pymc-marketing/pull/3403).
- Mocking `pm.sample` with prior draws for structural tests:
  [`pymc.testing` API docs
  (pymc)](https://www.pymc.io/projects/docs/en/stable/api/testing.html).
- Parallelizing tests within one job:
  [pytest-xdist docs](https://pytest-xdist.readthedocs.io/en/stable/).
- Sharding tests across CI jobs:
  [pytest-split](https://github.com/jerrybaby42/pytest-split).

## License

[MIT](LICENSE)
