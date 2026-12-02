# AMR Hub TRE Docker Image

This directory contains the Docker configuration used to build a self-contained AMR Hub environment for deployment within a Trusted Research Environment (TRE).

The image includes:

- Python 3.13
- uv package manager
- AMR Hub Python package
- Project dependencies locked via `uv.lock`
- Project examples
- Empty simulation output directory

The image is designed to run without internet access once built.

## Directory Structure

The resulting container contains the following directories:

```text
/app
├── examples
│   ├── simple.py
│   ├── floorplan_extractor.py
│   └── solara_app.py
├── simulation_outputs
└── python-code
    ├── src
    ├── tests
    ├── pyproject.toml
    └── uv.lock
```

## Building the Image

From the repository root:

```bash
docker build \
  -f docker/tre/Dockerfile \
  -t amr-hub-tre:latest \
  .
```

## Running Tests

To verify that the image has been built correctly:

```bash
docker run --rm amr-hub-tre:latest -m pytest
```

All tests should pass successfully.

## Exploring the Container

Start an interactive Python session:

```bash
docker run -it --rm amr-hub-tre:latest
```

Because the image's default command is:

```bash
uv run python
```

this will start a Python interpreter inside the container.

## Running Examples

### Prepare TRE events and run the simulation smoke test

Build from the repository root with `docker build -f docker/tre/Dockerfile -t amr-hub-tre:tre .`.
Inside the TRE, keep the source DuckDB database, room mappings, and floorplan
in `$HOME/data`. Copy the example YAML configs into `$HOME/config` and put
generated files in `$HOME/outputs`. Create the directories before running.
Keep site files out of the build context and the repository.

- In `tre-location-events.yml`, set `source_db` under `/data`, set
  `simulation_config` to `/workspace/config/simulation.candidate.yml`, and
  choose a new `output_db` path under `/outputs`. Set the source tables,
  columns, roster labels, and read-only room mapping query for your data.
- In `simulation.candidate.yml`, point `buildings_path` into `/data` and
  `location_data.path` to the preparation config's `output_db`. Use
  `location_timeseries` as the table. Enter start and end as UTC clock times
  without offsets. Optional `study_scope.excluded_room_codes` and
  `study_scope.excluded_room_prefixes` exclude events, not floorplan geometry.

```sh
docker run --rm -t --network none \
  -v "$HOME/config:/workspace/config:ro" \
  -v "$HOME/data:/data:ro" \
  -v "$HOME/outputs:/outputs:rw" \
  amr-hub-tre:tre /app/examples/prepare_tre_location_events.py \
  --config /workspace/config/tre-location-events.yml

docker run --rm --network none \
  -v "$HOME/config:/workspace/config:ro" \
  -v "$HOME/data:/data:ro" \
  -v "$HOME/outputs:/outputs:ro" \
  amr-hub-tre:tre /app/examples/run_smoke.py \
  --config /workspace/config/simulation.candidate.yml
```

The audit covers activity with parseable timestamps in the selected window.
Roster boundaries can lie outside that window. A completed smoke test confirms
that prepared inputs load and the model runs, not that trajectories are valid.
Keep the audit and logs in the TRE. To check both commands with synthetic inputs
in the built image, run `docker run --rm --network none amr-hub-tre:tre -m pytest tests/test_tre_workflow.py`.

List available examples:

```bash
docker run --rm amr-hub-tre:latest ls /app/examples
```

Run an example:

```bash
docker run --rm amr-hub-tre:latest \
  uv run python /app/examples/<example_file>.py
```

Replace `<example_file>.py` with the desired example.

## Exporting the Image

To create a portable image archive suitable for transfer into a TRE:

```bash
docker save amr-hub-tre:latest -o amr-hub-tre.tar
```

Verify the archive:

```bash
ls -lh amr-hub-tre.tar
```

## Loading the Image

On the target system:

```bash
docker load -i amr-hub-tre.tar
```

Verify the installation:

```bash
docker run --rm amr-hub-tre:latest -m pytest
```

## Simulation Outputs

The image creates the directory:

```text
/app/simulation_outputs
```

for storing simulation outputs.

In production deployments, this directory may be replaced by a mounted host directory:

```bash
docker run \
  -v /path/to/output:/app/simulation_outputs \
  amr-hub-tre:latest \
  /app/examples/<example_file>.py
```

This allows simulation results to persist outside the container.

## Reproducibility

Dependencies are installed using:

```bash
uv sync --frozen
```

which ensures that package versions exactly match those recorded in `uv.lock`.

This guarantees that the environment used within the TRE is reproducible and consistent with local development and continuous integration environments.
