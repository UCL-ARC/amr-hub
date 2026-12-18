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
    # init with host
    infection = Infection(host_number=1)
    assert len(infection.hosts) == 1


def test_infection_addition_and_removal() -> None:
    """Test adding and removing an infection from the active infections dataframe."""
    infection = Infection(host_number=1)
    host_index = 0
    host = infection.hosts[host_index]
    pathogen = Pathogen(
        name=PathogenName.E_COLI, strain=PathogenStrain(strain_id=0, resistance={})
    )
    # add infection
    infection_index = infection.add_active_infection(
        pathogen=pathogen,
        host_index=host_index,
        load=100,
        status=InfectionStatus.EXPOSED,
    )
    assert len(infection.active_infections) == 1
    assert len(host.infections) == 1
    # remove infection
    infection.remove_active_infection(infection_index)
    assert len(infection.active_infections) == 0
    assert len(host.infections) == 0
