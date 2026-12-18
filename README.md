[![ci](https://github.com/williambdean/pytensor-cache/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/williambdean/pytensor-cache/actions/workflows/ci.yml)
[![examples](https://github.com/williambdean/pytensor-cache/actions/workflows/examples.yml/badge.svg?branch=main)](https://github.com/williambdean/pytensor-cache/actions/workflows/examples.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![type: composite action](https://img.shields.io/badge/type-composite_action-blue)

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

The toolchain hash is computed from the versions the live environment's own
Python interpreter reports, so the actions work with uv, pip/venv, conda, and
pixi environments alike.

## Actions

| Action | What it does |
| --- | --- |
| [`restore`](restore/) | Computes the toolchain hash and restores the matching compile cache. Outputs the hash and the number of restored numba objects. |
| [`save`](save/) | Archives the files this job compiled fresh (newer than the pre-test marker) and uploads them as an artifact for the combine job to union. |
| [`combine`](combine/) | Downloads every group's slice, unions them over the current cache entry, and publishes the result under a run-suffixed key. The only cache writer. |

### Inputs

#### restore

| Input | Required | Default | Description |
| --- | --- | --- | --- |
| `python-version` | yes | none | Python version the cache is keyed on |
| `path` | no | `.pytensor` | Path to the PyTensor/numba compile cache directory (`base_compiledir`) |

| Output | Description |
| --- | --- |
| `hash` | Toolchain hash the cache was keyed on |
| `restored` | Number of numba objects in the restored cache |

#### save

| Input | Required | Default | Description |
| --- | --- | --- | --- |
| `toolchain-hash` | yes | none | Toolchain hash the cache was keyed on (from `restore`'s `hash` output) |
| `artifact-name` | yes | none | Name for the uploaded artifact |
| `path` | no | `.pytensor` | Path to the PyTensor/numba compile cache directory (`base_compiledir`) |

#### combine

| Input | Required | Default | Description |
| --- | --- | --- | --- |
| `artifact-pattern` | yes | none | Pattern matching the slice artifacts uploaded by `save` |
| `python-version` | yes | none | Python version the cache is keyed on |
| `path` | no | `.pytensor` | Path to the PyTensor/numba compile cache directory (`base_compiledir`) |
| `toolchain-hash` | no | read from slices | Toolchain hash to key the cache on; defaults to the hash each slice recorded |
| `save` | no | `'true'` | Whether to publish the union and sweep superseded entries (`'true'` or `'false'`) |

| Output | Description |
| --- | --- |
| `hash` | Toolchain hash the union was keyed on |
| `combined` | Number of numba objects in the published union |

## Buy-in ladder

### Step 1: restore, save, and combine

Add the env vars above, then restore before tests and save after in each
test job:

```yaml
- name: Restore PyTensor compile cache
  id: pytensor-cache
  uses: williambdean/pytensor-cache/restore@v0.3.0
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
  uses: williambdean/pytensor-cache/save@v0.3.0
  with:
    toolchain-hash: ${{ steps.pytensor-cache.outputs.hash }}
    artifact-name: pytensor-cache-py${{ matrix.python-version }}-${{ matrix.group }}
```

and add one single-writer combine job that unions the slices:

```yaml
combine_pytensor_cache:
  needs: [test]
  if: ${{ !cancelled() }}
  runs-on: ubuntu-latest
  permissions:
    actions: write
    contents: read
  steps:
    - name: Combine group snapshots
      id: pytensor-cache-combine
      uses: williambdean/pytensor-cache/combine@v0.3.0
      with:
        artifact-pattern: pytensor-cache-py3.14-*
        python-version: "3.14"
        save: ${{ github.event_name == 'push' }}
    - name: Report combined-object count
      env:
        COMBINED: ${{ steps.pytensor-cache-combine.outputs.combined }}
      run: echo "combined numba objects: $COMBINED"
```

Restore and save alone never produce a cross-run hit: restores read only
`actions/cache` entries, and only the combine job publishes one, so the
per-group artifacts exist but nobody unions them yet (our own examples runs
showed this, and the same point raises the format-drift angle in
[juanitorduz's review of the pymc-marketing adoption PR](https://github.com/pymc-labs/pymc-marketing/pull/3608#pullrequestreview-2758689409)).
Because restore, save, and combine ship in one repo version, the key recipe,
the slice archive layout, and the union step cannot drift apart silently.

The combine job is the only cache writer: it downloads every group's slice,
unions them over the previous cache entry, and publishes under a run-suffixed
key, so a save can never conflict with the entry restores are reading.
Superseded entries are swept after a successful save, leaving exactly one
entry per os and python. Note the
[10 GB per-repo cache limit](https://docs.github.com/en/actions/how-tos/caching-dependencies#usage-limits)
on GitHub Actions: the union keeps it well under because each job
uploads only what it compiled fresh. It is adapted from the real thing
running in
[pymc-labs/pymc-marketing](https://github.com/pymc-labs/pymc-marketing/blob/main/.github/workflows/test.yml)
(`combine_pytensor_cache` job).

Only `main` ever writes the cache, so feature-branch runs restore the newest
published union and their fresh compiles are lost on failure; acceptable,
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
