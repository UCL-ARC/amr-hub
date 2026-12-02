"""Run the TRE commands against wholly synthetic inputs."""

import subprocess
import sys
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_tre_workflow(tmp_path: Path) -> None:
    """Prepare a scoped database, then run the simulation from that database."""
    source, output = (tmp_path / name for name in ("source.duckdb", "output.duckdb"))
    simulation, preparation = (tmp_path / name for name in ("sim.yml", "prep.yml"))
    simulation_settings = yaml.safe_load(
        Path("tests/inputs/simulation_config.yml").read_text(encoding="utf-8")
    )
    simulation_settings.update(
        {
            "buildings_path": "tests/inputs/location_pipeline_buildings.yml",
            "start_time": "2024-01-01 09:00:00",
            "end_time": "2024-01-01 09:00:05",
            "study_scope": {"excluded_room_prefixes": ["B08NN002"]},
        }
    )
    simulation_settings["location_data"]["path"] = str(output)
    simulation.write_text(yaml.safe_dump(simulation_settings), encoding="utf-8")
    settings = yaml.safe_load(
        (ROOT / "config/tre-location-events.example.yml").read_text(encoding="utf-8")
    )
    settings.update(
        {
            "paths": {
                "source_db": str(source),
                "simulation_config": str(simulation),
                "output_db": str(output),
            },
            "model": {"patient_building": "BETA", "patient_floor": 8},
            "tables": {
                "staffevents": "data.staffevents",
                "interactiontypes": "ref.types",
                "department": "ref.beds",
                "doors": "ref.doors",
            },
            "interaction_classes": dict(
                zip(
                    settings["interaction_classes"],
                    ["flowsheet", "door", "roster", "workstation"],
                    strict=True,
                )
            ),
            "roster": {
                "start_interaction_type": "start",
                "end_interaction_type": "end",
            },
            "room_code_mappings_query": (
                "SELECT roomCode, roomName, bedName FROM ref.rooms"
            ),
        }
    )
    for columns in settings["columns"].values():
        columns.update({name: name for name in columns})
    preparation.write_text(yaml.safe_dump(settings), encoding="utf-8")

    with duckdb.connect(str(source)) as db:
        db.execute("""
            CREATE SCHEMA data;
            CREATE SCHEMA ref;
            CREATE TABLE ref.types (
                interaction_type_id INTEGER, interaction_class VARCHAR,
                interaction_name VARCHAR
            );
            INSERT INTO ref.types VALUES (1,'roster','start'),(2,'roster','end'),
                (3,'flowsheet','patient'),(4,'door','access');
            CREATE TABLE data.staffevents (
                patient_id VARCHAR, staff_id VARCHAR, timestamp TIMESTAMP,
                interaction_type_id INTEGER, location_id VARCHAR, shift_id INTEGER
            );
            INSERT INTO data.staffevents VALUES
                (NULL,'staff-a','2024-01-01 08:00:00',1,NULL,1),
                (NULL,'staff-a','2024-01-01 08:00:00',1,NULL,1),
                (NULL,'staff-a','2024-01-01 10:00:00',2,NULL,1),
                (NULL,'staff-b','2024-01-01 08:00:00',1,NULL,2),
                (NULL,'staff-b','2024-01-01 08:01:00',1,NULL,2),
                (NULL,'staff-b','2024-01-01 10:00:00',2,NULL,2),
                ('patient-x','staff-a','2024-01-01 09:00:00',3,'bed',1),
                ('patient-x','staff-a','2024-01-01 09:00:00',3,'bed',1),
                (NULL,'staff-a','2024-01-01 09:00:01',4,'door',1),
                (NULL,'staff-a','2024-01-01 09:00:02',3,'bed',1),
                ('patient-x',NULL,'2024-01-01 09:00:03',3,'bed',1),
                ('patient-x','staff-b','2024-01-01 09:00:04',3,'bed',2),
                ('patient-x','staff-a','2024-01-01 09:00:05',3,'bed',1);
            CREATE TABLE ref.beds AS SELECT 'bed' AS location_id, 'NN01-01' AS bed_name;
            CREATE TABLE ref.doors AS SELECT 'door' AS location_id,
                'BETA 8TH FLR B08NN002 DOOR' AS description;
            CREATE TABLE ref.rooms AS SELECT 'B08NN001' AS roomCode,
                'Nursery 1' AS roomName, 'Cot 1' AS bedName;
        """)

    source_before = source.read_bytes()
    prepared = _run("prepare_tre_location_events.py", preparation)
    assert source.read_bytes() == source_before
    assert "Skipped 1 roster worker-shift pairs: conflicting boundaries" in prepared
    assert "Collapsed 1 exact duplicate source events" in prepared
    with duckdb.connect(str(output), read_only=True) as db:
        assert db.execute("SELECT event_type FROM location_timeseries").fetchall() == [
            ("attend_patient",),
        ]
        counts = db.execute(
            "SELECT resolution_status, COUNT(*) "
            "FROM location_reconciliation_audit GROUP BY 1"
        ).fetchall()
        assert dict(counts) == {
            "resolved": 1,
            "outside_study_scope": 1,
            "missing_patient_id": 1,
            "missing_staff_id": 1,
            "hcw_not_rostered": 1,
        }
    assert "Completed 5/5 ticks" in _run("run_smoke.py", simulation)


def _run(script: str, config: Path) -> str:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "examples" / script), "--config", str(config)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout
