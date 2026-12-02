"""Tests for automated roster-filtered location-data preparation."""

from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import yaml

from amr_hub_abm.config import (
    LocationTimeseriesDataConfig,
    LocationTimeseriesDataFormat,
    SimulationConfig,
    sim_config,
)
from amr_hub_abm.data_ingestion import (
    EventPreparationStatus,
    RosterFilterStatus,
    build_simulation_location_database,
    build_synthetic_location_inputs,
    prepare_simulation_location_data,
)
from amr_hub_abm.exceptions import InvalidDefinitionError, LocationDataValidationError
from amr_hub_abm.location_data import read_location_timeseries
from amr_hub_abm.simulation_factory import create_simulation


def location_pipeline_config() -> SimulationConfig:
    """Return the normal simulation contract with the pipeline spatial fixture."""
    config_data = dict(sim_config.config_data)
    config_data["buildings_path"] = "tests/inputs/location_pipeline_buildings.yml"
    return replace(sim_config, config_data=config_data)


def location_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create mixed source records with resolved and intentionally excluded rows."""
    inputs = build_synthetic_location_inputs(
        building="BETA",
        floor=8,
        patient_room="B08NN001",
        door_room="B08NN002",
    )
    events = inputs.events.copy()
    events.loc[events["event_type"] == "occupy_content", "event_type"] = "workstation"
    events = pd.concat(
        [
            events,
            pd.DataFrame(
                [
                    {
                        "eventID": "outside-shift",
                        "locationID": "patient-reference",
                        "hcw_id": 1,
                        "timestamp": pd.Timestamp("2024-01-01 12:00:00"),
                        "event_type": "attend_patient",
                        "patient_id": 5,
                        "door_id": pd.NA,
                        "content_type": pd.NA,
                    },
                    {
                        "eventID": "unrostered",
                        "locationID": "door-reference",
                        "hcw_id": 2,
                        "timestamp": pd.Timestamp("2024-01-01 09:05:00"),
                        "event_type": "door_access",
                        "patient_id": pd.NA,
                        "door_id": pd.NA,
                        "content_type": pd.NA,
                    },
                    {
                        "eventID": "outside-window",
                        "locationID": "door-reference",
                        "hcw_id": 1,
                        "timestamp": pd.Timestamp("2024-01-02 12:00:00"),
                        "event_type": "door_access",
                        "patient_id": pd.NA,
                        "door_id": pd.NA,
                        "content_type": pd.NA,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    return (
        events.drop(columns="eventID"),
        inputs.bed_references,
        inputs.room_code_mappings,
        inputs.door_references,
    )


def roster() -> pd.DataFrame:
    """Return one shift that covers the two initially resolved events."""
    return pd.DataFrame(
        {
            "hcw_id": [1],
            "shift_start": [pd.Timestamp("2024-01-01 08:00:00")],
            "shift_end": [pd.Timestamp("2024-01-01 09:10:00")],
        }
    )


def test_pipeline_filters_events_and_writes_simulator_database(tmp_path: Path) -> None:
    """Resolved, rostered events round-trip through the simulator DuckDB contract."""
    events, bed_references, room_code_mappings, door_references = location_inputs()
    output_path = tmp_path / "prepared-events.duckdb"

    report = build_simulation_location_database(
        events,
        bed_references,
        room_code_mappings,
        door_references,
        roster(),
        location_pipeline_config(),
        output_path,
        patient_building="BETA",
        patient_floor=8,
        rng_generator=np.random.default_rng(0),
    )

    assert report.location_timeseries["event_sequence"].tolist() == [1, 2]
    ordering = (
        report.audit[["timestamp", "source_event_id"]].to_records(index=False).tolist()
    )
    assert ordering == sorted(ordering)
    assert report.audit["resolution_status"].value_counts().to_dict() == {
        "resolved": 2,
        "reference_not_found": 1,
        "room_not_in_model": 1,
        EventPreparationStatus.WORKSTATION_DEFERRED: 1,
        RosterFilterStatus.OUTSIDE_ROSTERED_SHIFT: 1,
        RosterFilterStatus.HCW_NOT_ROSTERED: 1,
        RosterFilterStatus.OUTSIDE_SIMULATION_WINDOW: 1,
    }
    database_events = read_location_timeseries(
        LocationTimeseriesDataConfig(
            format=LocationTimeseriesDataFormat.DUCKDB,
            path=output_path,
        )
    )
    assert database_events["event_sequence"].tolist() == [1, 2]

    simulation_config = replace(
        location_pipeline_config(),
        location_data=LocationTimeseriesDataConfig(
            format=LocationTimeseriesDataFormat.DUCKDB,
            path=output_path,
        ),
    )
    simulation = create_simulation(simulation_config)
    assert len(simulation.agents) == 2

    with duckdb.connect(str(output_path), read_only=True) as connection:
        audit_count = connection.execute(
            "SELECT COUNT(*) FROM location_reconciliation_audit"
        ).fetchone()
    assert audit_count == (8,)


def test_pipeline_requires_at_least_one_rostered_resolved_event() -> None:
    """A run with only excluded records cannot create simulator input."""
    events, bed_references, room_code_mappings, door_references = location_inputs()
    empty_roster = roster().iloc[0:0]

    with pytest.raises(
        LocationDataValidationError, match="No resolved location events"
    ):
        prepare_simulation_location_data(
            events,
            bed_references,
            room_code_mappings,
            door_references,
            empty_roster,
            location_pipeline_config(),
            patient_building="BETA",
            patient_floor=8,
            rng_generator=np.random.default_rng(0),
        )


def test_pipeline_rejects_invalid_roster_intervals() -> None:
    """Malformed roster data remains a hard input failure."""
    events, bed_references, room_code_mappings, door_references = location_inputs()
    invalid_roster = roster().assign(shift_end=pd.Timestamp("2024-01-01 08:00:00"))

    with pytest.raises(InvalidDefinitionError, match="increasing shift interval"):
        prepare_simulation_location_data(
            events,
            bed_references,
            room_code_mappings,
            door_references,
            invalid_roster,
            location_pipeline_config(),
            patient_building="BETA",
            patient_floor=8,
            rng_generator=np.random.default_rng(0),
        )


def test_pipeline_collapses_exact_duplicate_source_events() -> None:
    """Repeated records use one generated provenance key and retain their count."""
    events, bed_references, room_code_mappings, door_references = location_inputs()
    events = pd.concat([events, events.iloc[[0]]], ignore_index=True)

    report = prepare_simulation_location_data(
        events,
        bed_references,
        room_code_mappings,
        door_references,
        roster(),
        location_pipeline_config(),
        patient_building="BETA",
        patient_floor=8,
        rng_generator=np.random.default_rng(0),
    )

    assert len(report.audit) == 8
    assert report.audit.loc[0, "source_record_count"] == 2
    assert len(report.audit.loc[0, "source_event_id"]) == 64


@pytest.mark.parametrize("selector", ["excluded_room_codes", "excluded_room_prefixes"])
def test_pipeline_applies_scope_and_preserves_resolution_audit(
    tmp_path: Path, selector: str
) -> None:
    """Scope exclusions persist in DuckDB without deleting model geometry."""
    events, beds, mappings, doors = location_inputs()
    config = location_pipeline_config()
    data = dict(config.config_data)
    data["study_scope"] = {selector: ["b08nn002"]}
    config = replace(config, config_data=data)
    output = tmp_path / "scoped.duckdb"
    report = build_simulation_location_database(
        events,
        beds,
        mappings,
        doors,
        roster(),
        config,
        output,
        patient_building="BETA",
        patient_floor=8,
        rng_generator=np.random.default_rng(0),
    )
    assert report.location_timeseries["event_type"].tolist() == ["attend_patient"]
    excluded = report.audit.loc[report.audit["model_room_code"] == "B08NN002"]
    assert set(excluded["resolution_status"]) == {"outside_study_scope"}
    assert set(excluded["location_resolution_status"]) == {"resolved"}
    with duckdb.connect(str(output), read_only=True) as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM location_reconciliation_audit "
            "WHERE resolution_status = 'outside_study_scope'"
        ).fetchone() == (3,)
    simulation = create_simulation(
        replace(config, location_data=replace(config.location_data, path=output))
    )
    assert {room.name for room in simulation.rooms} >= {"B08NN001", "B08NN002"}


def test_scope_excludes_nonmodel_codes_without_hiding_missing_references() -> None:
    """Missing geometry is auditable separately from deliberate study exclusion."""
    events, beds, mappings, doors = location_inputs()
    doors = doors.copy()
    doors.loc[doors["locationID"] == "door-reference", "descriptiveDoorName"] = (
        "BETA 8TH FLR B08C777 DOOR"
    )
    config = location_pipeline_config()
    data = dict(config.config_data)
    data["study_scope"] = {"excluded_room_codes": ["B08C777"]}
    report = prepare_simulation_location_data(
        events,
        beds,
        mappings,
        doors,
        roster(),
        replace(config, config_data=data),
        patient_building="BETA",
        patient_floor=8,
        rng_generator=np.random.default_rng(0),
    )
    excluded = report.audit.loc[report.audit["model_room_code"] == "B08C777"]
    assert len(excluded) == 3
    assert set(excluded["resolution_status"]) == {"outside_study_scope"}
    assert set(excluded["location_resolution_status"]) == {"room_not_in_model"}
    assert "reference_not_found" in set(report.audit["resolution_status"])


def test_simulation_rejects_prepared_events_that_bypass_study_filter(
    tmp_path: Path,
) -> None:
    """Adding scope to a simulation cannot silently reuse an unfiltered database."""
    events, beds, mappings, doors = location_inputs()
    config = location_pipeline_config()
    output = tmp_path / "unfiltered.duckdb"
    build_simulation_location_database(
        events,
        beds,
        mappings,
        doors,
        roster(),
        config,
        output,
        patient_building="BETA",
        patient_floor=8,
        rng_generator=np.random.default_rng(0),
    )
    data = dict(config.config_data)
    data["study_scope"] = {"excluded_room_codes": ["B08NN002"]}
    with pytest.raises(LocationDataValidationError, match=r"outside.*study scope"):
        create_simulation(
            replace(
                config,
                config_data=data,
                location_data=replace(config.location_data, path=output),
            )
        )


@pytest.mark.parametrize("door_count", [0, 2])
def test_scope_keeps_original_door_failure_in_audit(
    tmp_path: Path, door_count: int
) -> None:
    """Excluded rooms do not require invented door access to classify their events."""
    events, beds, mappings, doors = location_inputs()
    building = yaml.safe_load(
        Path("tests/inputs/location_pipeline_buildings.yml").read_text()
    )
    model_rooms = building["building"]["floors"][0]["rooms"]
    if door_count == 0:
        model_rooms.append(
            {
                "name": "B08NN003",
                "doors": [],
                "walls": [[6, 0, 8, 0], [8, 0, 8, 2], [8, 2, 6, 2], [6, 2, 6, 0]],
            }
        )
    else:
        model_rooms[2]["name"] = "B08NN003"
    building_path = tmp_path / "building.yml"
    building_path.write_text(yaml.safe_dump(building))
    doors = doors.copy()
    doors.loc[doors["locationID"] == "door-reference", "descriptiveDoorName"] = (
        "BETA 8TH FLR B08NN003 DOOR"
    )
    config = location_pipeline_config()
    data = dict(config.config_data)
    data.update(
        buildings_path=str(building_path),
        study_scope={"excluded_room_codes": ["B08NN003"]},
    )
    report = prepare_simulation_location_data(
        events,
        beds,
        mappings,
        doors,
        roster(),
        replace(config, config_data=data),
        patient_building="BETA",
        patient_floor=8,
        rng_generator=np.random.default_rng(0),
    )
    excluded = report.audit.loc[report.audit["model_room_code"] == "B08NN003"]
    assert set(excluded["resolution_status"]) == {"outside_study_scope"}
    expected = "room_has_no_doors" if door_count == 0 else "ambiguous_doors"
    assert set(excluded["location_resolution_status"]) == {expected}


def test_pipeline_rejects_all_scope_excluded_events() -> None:
    """A wholly excluded study must not produce an empty simulator database."""
    events, beds, mappings, doors = location_inputs()
    config = location_pipeline_config()
    data = dict(config.config_data)
    data["study_scope"] = {"excluded_room_prefixes": ["B08"]}
    with pytest.raises(
        LocationDataValidationError, match="No resolved location events"
    ):
        prepare_simulation_location_data(
            events,
            beds,
            mappings,
            doors,
            roster(),
            replace(config, config_data=data),
            patient_building="BETA",
            patient_floor=8,
            rng_generator=np.random.default_rng(0),
        )
