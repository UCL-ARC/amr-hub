"""Test suite for infection module."""

from amr_hub_abm.agent.enums import InfectionStatus
from amr_hub_abm.infection.enums import PathogenName
from amr_hub_abm.infection.infection import Host, Infection, Pathogen, PathogenStrain


def test_host_initialization() -> None:
    """Test standard initialization of the Host class."""
    host = Host()
    assert len(host.infections) == 0
    assert len(host.resistance) == 0


def test_infection_initialization() -> None:
    """Test standard initialization of the Infection class."""
    infection = Infection()
    assert len(infection.hosts) == 0
    assert len(infection.active_infections) == 0
    assert list(infection.active_infections.columns) == [
        "pathogen",
        "host_index",
        "load",
        "status",
    ]
    assert len(infection.archived_infections) == 0
    assert list(infection.archived_infections.columns) == [
        "pathogen",
        "host_index",
        "load",
        "status",
    ]
    # init with host
    infection = Infection(host_number=1)
    assert len(infection.hosts) == 1


def test_infection_addition_and_removal() -> None:
    """Test adding and removing an infection from the active infections dataframe."""
    infection = Infection(host_number=1)
    host = infection.hosts[0]
    pathogen = Pathogen(
        name=PathogenName.E_COLI, strain=PathogenStrain(strain_id=0, resistance={})
    )
    # add infection
    infection_index = infection.add_active_infection(
        pathogen=pathogen,
        host_index=0,
        load=100,
        status=InfectionStatus.EXPOSED,
    )
    assert len(infection.active_infections) == 1
    assert len(host.infections) == 1
    assert len(infection.archived_infections) == 0
    # remove infection (archive by default)
    infection.remove_active_infection(infection_index)
    assert len(infection.active_infections) == 0
    assert len(host.infections) == 0
    assert len(infection.archived_infections) == 1
    archived_infection = infection.archived_infections.iloc[0]
    assert archived_infection["pathogen"] is pathogen
    assert archived_infection["status"] == InfectionStatus.EXPOSED


def test_infection_removal_without_archive() -> None:
    """Test removing an active infection without archiving."""
    infection = Infection(host_number=1)
    host = infection.hosts[0]
    pathogen = Pathogen(
        name=PathogenName.E_COLI, strain=PathogenStrain(strain_id=0, resistance={})
    )
    # add infection
    infection_index = infection.add_active_infection(
        pathogen=pathogen,
        host_index=0,
        load=100,
        status=InfectionStatus.EXPOSED,
    )
    assert len(infection.active_infections) == 1
    assert len(host.infections) == 1
    assert len(infection.archived_infections) == 0
    # remove infection (without archiving)
    infection.remove_active_infection(infection_index, archive=False)
    assert len(infection.active_infections) == 0
    assert len(host.infections) == 0
    assert len(infection.archived_infections) == 0


def test_multiple_infections_remove_independently() -> None:
    """Test that removing one infection does not affect others."""
    infection = Infection(host_number=2)
    host_a = infection.hosts[0]
    host_b = infection.hosts[1]
    pathogen_a = Pathogen(
        name=PathogenName.E_COLI,
        strain=PathogenStrain(strain_id=0, resistance={}),
    )
    pathogen_b = Pathogen(
        name=PathogenName.K_PNEUMONIAE,
        strain=PathogenStrain(strain_id=0, resistance={}),
    )
    # add two infections to two different hosts
    infection_a_idx = infection.add_active_infection(
        pathogen=pathogen_a,
        host_index=0,
        load=100,
        status=InfectionStatus.INFECTIOUS,
    )
    infection_b_idx = infection.add_active_infection(
        pathogen=pathogen_b,
        host_index=1,
        load=150,
        status=InfectionStatus.RECOVERED,
    )
    assert len(infection.active_infections) == 2
    assert host_a.infections[0] == 0
    assert host_b.infections[0] == 1
    # remove first infection
    infection.remove_active_infection(infection_a_idx)
    assert len(infection.active_infections) == 1
    assert len(host_a.infections) == 0
    assert host_b.infections[0] == 1
    assert len(infection.archived_infections) == 1
    assert infection.active_infections.loc[infection_b_idx]["pathogen"] is pathogen_b
    # remove second infection
    infection.remove_active_infection(infection_b_idx)
    assert len(infection.active_infections) == 0
    assert len(host_a.infections) == 0
    assert len(host_b.infections) == 0
    assert len(infection.archived_infections) == 2
