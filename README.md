[![ci](https://github.com/williambdean/pytensor-cache/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/williambdean/pytensor-cache/actions/workflows/ci.yml)
[![examples](https://github.com/williambdean/pytensor-cache/actions/workflows/examples.yml/badge.svg?branch=main)](https://github.com/williambdean/pytensor-cache/actions/workflows/examples.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/williambdean/pytensor-cache/badge)](https://api.scorecard.dev/projects/github.com/williambdean/pytensor-cache)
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
| [`combine`](combine/) | Downloads every group's slice, validates every slice member against an allowlist before extraction, unions them over the current cache entry, and publishes the result under a run-suffixed key. The only cache writer. |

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
  # Pin by commit SHA, not by the mutable tag; see
  # "Pin by commit SHA" below
  uses: williambdean/pytensor-cache/restore@0f7045205094db0bd198ed9ede5ebcae261cedb1 # v0.3.0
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
  uses: williambdean/pytensor-cache/save@0f7045205094db0bd198ed9ede5ebcae261cedb1 # v0.3.0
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
      uses: williambdean/pytensor-cache/combine@0f7045205094db0bd198ed9ede5ebcae261cedb1 # v0.3.0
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

## Threat model and trust

A published cache is executable content for later runs: PyTensor and
numba load the compiled objects it stores, so trusting a cache entry is
trusting the branch that saved it. A security audit of
[v0.3.0](https://github.com/williambdean/pytensor-cache/releases/tag/v0.3.0)
(December 2026) drove the hardening described here; the summary of what
the actions trust and what they check:

- What a saved cache inherits: whatever the jobs of the saving run
  compiled, so a restored cache executes native code produced by the
  saving branch. Whoever can push code to the branch with `save: true`
  controls what later runs execute. This is GitHub's standard cache
  trust model; the actions narrow it, they do not remove it.
- Who can publish: only a run's combine job writes a cache entry, and
  only when its `save` input is `true`. The recommended wiring gates
  that on pushes to the default branch, so pull-request and fork runs
  restore but never publish.
- Fork-PR isolation, from two directions: the combine job downloads
  same-run artifacts only (no `run-id` override, no cross-run path), so
  a fork PR cannot plant a slice into a later main run's union; and
  caches written during a pull_request run are scoped to that PR and
  invisible to main's runs.
- What combine validates: before anything is extracted, every slice
  member is checked against an allowlist (relative paths inside the
  cache directory, regular files and directories only), and extraction
  runs Python tarfile's `data` filter; absolute paths, `..` components,
  symlinks, hardlinks, and special files (devices, fifos) are rejected
  before anything is written. System tar defaults are never trusted
  with the published content. The recorded toolchain hash must be 16
  hex chars before the cache is keyed on it.
- What combine does not validate: it does not verify that slice
  contents are plausible compiler output (a bogus `.nbc` passes the
  union's object-count guard, and other regular files ride along), and
  it does not verify the recorded toolchain hash against the live
  toolchain (a wrong-but-well-formed hash publishes under a key no
  restore ever matches while the sweep deletes the older entries;
  self-inflicted and self-healing). The artifact pattern is
  caller-controlled: any same-run artifact matching it that contains a
  file named `pytensor-cache.tgz` can contribute files, so keep the
  pattern tight.
- Known limitations: the sweep lists at most 100 entries under its key
  prefix, so with more than 100 live entries the oldest ones are left
  behind (dead weight, not poison); two concurrent main pushes can each
  sweep the other's fresh entry, costing one cold cache run
  (self-healing); and if listing the cache entries fails, the sweep now
  fails the step instead of skipping silently.

## Pin by commit SHA

Mutable tags resolve fresh on every run, so a moved or re-pointed tag
silently swaps the code your workflows execute. Pin each action to a
full commit SHA with the version as a comment, and let a Dependabot
`github-actions` config keep the pins moving:

```yaml
  uses: williambdean/pytensor-cache/restore@<full-commit-sha> # v0.3.1
```

The pinned SHAs in the ladder above track the release they name.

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
