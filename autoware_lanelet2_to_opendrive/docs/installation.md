# Installation

This guide explains how to install the `autoware-lanelet2-to-opendrive` package
either directly on a host or inside the project's Docker image.

## System Requirements

### Operating System

Linux on x86_64 or aarch64. Every dependency installs from a prebuilt wheel:
the Lanelet2 Python API (`lanelet2` and `autoware_lanelet2_extension_python`)
comes from [`simple-lanelet2`](https://pypi.org/project/simple-lanelet2/), a
manylinux wheel, so no system Boost, apt packages or C++ toolchain are needed.
CI runs on Ubuntu 22.04.

### Python Version

- **Python 3.10** (exactly 3.10, not 3.11+) — pinned by `requires-python = ">=3.10,<3.11"`
  in `pyproject.toml`, the only version the lock file resolves and CI tests.
  `simple-lanelet2` itself is an abi3 wheel for Python 3.9+, so the pin no
  longer comes from the Lanelet2 bindings.

### Package Manager

- **uv** 0.9.7 or newer.

## Installing uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For other installation methods, see the
[uv documentation](https://docs.astral.sh/uv/).

## Installing the Package

### From Source (host install)

```bash
git clone https://github.com/tier4/autoware_lanelet2_to_opendrive.git
cd autoware_lanelet2_to_opendrive

# Sync workspace dependencies from uv.lock (reproducible).
uv sync --dev
```

The repository is a `uv` workspace whose only member is this package.

To run any of the console scripts:

```bash
uv run convert input_map_path=/path/to/map.osm
uv run preprocess-lanelet config.yaml
uv run analyze output.xodr input.osm
uv run qc-validate output.xodr
uv run carla-import-test output.xodr --map-name my_map
```

### Docker

The repository also ships a multi-stage `Dockerfile` and `docker-compose.yml`
whose profiles mirror the CI jobs, for running without installing anything on
the host.

```bash
# Open an interactive shell with the workspace bind-mounted.
docker compose --profile dev run --rm dev

# Run the slim convert image directly (uses the `convert` console script).
docker compose --profile convert run --rm convert input_map_path=/io/map.osm
```

See the [docker docs in the repo root](https://github.com/tier4/autoware_lanelet2_to_opendrive/blob/master/docs/docker.md)
for the full reference of profiles (`dev`, `test`, `lint`, `qc`, `carla`,
`convert`).

### CARLA extra (optional)

The CARLA client is required only by `carla-import-test` (and the `carla`
docker-compose profile that runs it). It is the optional `carla` extra of this
package, which installs [`typesafe-carla`](https://pypi.org/project/typesafe-carla/):
the CARLA 0.10.0 (UE5) PythonAPI as a prebuilt extension module, imported as
`typesafe_carla.carla`.

```bash
uv sync --dev --extra carla
```

`uv sync --dev` (without an extra) is sufficient for converting maps,
running unit tests, building docs, and the QC pipeline; the extra is only
needed when actually running `carla-import-test`.

## Verifying Installation

```bash
uv run python -c "import autoware_lanelet2_to_opendrive; print('OK')"
uv run convert --help
```

## Dependencies

The runtime dependencies declared in
[`autoware_lanelet2_to_opendrive/pyproject.toml`](https://github.com/tier4/autoware_lanelet2_to_opendrive/blob/master/autoware_lanelet2_to_opendrive/pyproject.toml)
are:

- `simple-lanelet2` (>=1.4.0) — the `lanelet2` and `autoware_lanelet2_extension_python` packages (Lanelet2 with Autoware regulatory-element extensions), as one prebuilt wheel
- `scipy` (>=1.9.0) — spline fitting and numerical primitives
- `lxml` (>=5.2.2) — OpenDRIVE XML serialization
- `mgrs` (>=1.5.0) — MGRS ↔ lat/lon conversion
- `tqdm` (>=4.67.1) — progress bars
- `pyyaml` (>=6.0.0) — YAML parsing for preprocessing configs
- `hydra-core` (>=1.3.2) — CLI configuration
- `asam-qc-opendrive` (>=1.0.0) — ASAM QC checker (used by `analyze` / `qc-validate`)
- `pyxodr` (>=0.1.3) — OpenDRIVE structural validation

Console scripts registered in `[project.scripts]`:

| Script | Module | Purpose |
|--------|--------|---------|
| `convert` | `autoware_lanelet2_to_opendrive.main:main` | Lanelet2 → OpenDRIVE conversion (Hydra CLI) |
| `preprocess-lanelet` | `autoware_lanelet2_to_opendrive.preprocess_lanelet:main` | Standalone preprocessing of `.osm` files |
| `analyze` | `autoware_lanelet2_to_opendrive.analyze_xodr:main` | ASAM QC + lanelet/road mapping cross-validation |
| `qc-validate` | `autoware_lanelet2_to_opendrive.qc_validate:main` | ASAM QC checker on a standalone `.xodr` |
| `carla-import-test` | `autoware_lanelet2_to_opendrive.carla_import_test:main` | Smoke-test `.xodr` import into a running CARLA server |

## Troubleshooting

### `SystemError` on `import lanelet2`

Usually caused by a stale `lanelet2` from PyPI (or from the former
`lanelet2-python-api-for-autoware` dependency) co-installed with
`simple-lanelet2`. Reset the venv:

```bash
rm -rf .venv
uv sync --dev
```

## Next Steps

- [Usage Guide](usage.md) — run conversions
- [Development Guide](development.md) — contributing workflow
