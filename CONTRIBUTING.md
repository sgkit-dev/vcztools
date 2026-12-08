# Contributing to vcztools

## Development setup

We use [uv](https://docs.astral.sh/uv/) for dependency management.

Clone the repository and install all development dependencies:

```bash
git clone https://github.com/sgkit-dev/vcztools.git
cd vcztools
uv sync --group dev
```

Build the C extension module:

```bash
uv run python setup.py build_ext --inplace
```

## Running tests

```bash
uv run pytest
```

Note: some tests require `bcftools` and `plink` to be installed
(available via conda-forge and bioconda).

All BGEN tests use the maintained `bgen-limix>=4.15,<5` backend through
its public `BgenFile` and `BgenMetafile` APIs. It is included in the test
dependencies; no separate environment is needed.

```bash
uv run pytest tests/test_bgen.py tests/test_bgen_validation.py tests/test_bgen_probability.py
```

BGEN exporter tests use native decoding and independently calculated expected
bytes, without requiring a bio2zarr BGEN importer. Full VCZ -> BGEN -> VCZ
integration coverage belongs in bio2zarr, which consumes vcztools for that
test direction. The existing bio2zarr development dependency here remains
for VCF fixtures and other pre-existing tests; BGEN export has no runtime
dependency on bio2zarr.

The locked public bgen-limix backend provides both general and specialized
legacy layout-2 encoding interfaces. No development wheel is needed.
Capability-gate tests also cover backends missing the required interfaces;
encoding must fail before creating a payload or sidecars.

```bash
uv run pytest tests/test_bgen_native_encoding.py tests/test_bgen_native_interface.py tests/test_bgen_probability.py
```

## Linting

We use [prek](https://github.com/prek-dev/prek) for pre-commit linting,
configured in `prek.toml`. Install it as a pre-commit hook:

```bash
uv run prek install
```

Run all checks manually:

```bash
uv run --only-group=lint prek -c prek.toml run --all-files
```

If local results differ from CI, run `uv run prek cache clean`.

## C code

C source files are in `lib/`. C code is formatted with `clang-format`
(enforced by prek). Run the C unit tests:

```bash
cd lib
meson setup -Db_coverage=true build
ninja -C build test
```

## Pull requests

- Create a branch from `main`
- Ensure all CI checks pass
- Add a changelog entry if appropriate
- Say in the pull request what you were doing with vcztools when you needed
  the change (see [AI-assisted contributions](#ai-assisted-contributions))

## AI-assisted contributions

You are welcome to use LLMs to generate code contributions. Contributions of
any kind from vcztools users are welcome if it helps you do your work better.
However, as a rule we discourage automated contributions based purely on code
scanning, because these create a significant maintainer overhead and are often
solving "problems" that don't really exist. Please limit such contributions to
clear bug fixes in documented workflows.

We expect contributions to come from your own use of vcztools, or from wanting
to get involved in the project and learn how it works. This applies to open
issues too: an open issue is not an invitation to submit a fix for it. Many
issues are notes between developers or need discussion before any code is
written, and the limiting factor is usually maintainer time for review, not
writing the code. Pull requests that pick issues from the tracker without
either motivation take more of that time than they save, however well
intentioned, and we may close them without a detailed review. If you would
like to get involved you are very welcome: start with one issue, and comment
on it in your own words to say what interests you before opening a pull
request. We will help you find a good place to start.

You must fully understand and take responsibility for everything you submit,
including any AI-generated material. Review the entire change yourself and
be ready to explain why it is needed and how you checked it. Address
feedback from reviewers.

If you use a coding agent, [AGENTS.md](AGENTS.md) has the instructions it
needs for working in this repository.
