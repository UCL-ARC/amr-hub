"""Test suite for infection module."""

from amr_hub_abm.infection.enums import PathogenName
from amr_hub_abm.infection.infection import Host, Infection


def test_host_initialization() -> None:
    """Test standard initialization of the Host class."""
    host = Host()
    assert len(host.pathogens) == 0
    assert len(host.resistance) == 0


def test_infection_initialization() -> None:
    """Test standard initialization of the Infection class."""
    infection = Infection()
    assert len(infection.hosts) == 0
    assert len(infection.active_pathogens) == 0
    assert list(infection.active_pathogens.columns) == [
        "name",
        "strain",
        "resistance",
        "load",
        "host_index",
        "status",
    ]
    # init with host
    infection = Infection(host_number=1)
    assert len(infection.hosts) == 1


def test_infection_addition_and_removal() -> None:
    """Test adding and removing a pathogen from the infection dataframe."""
    infection = Infection(host_number=1)
    host_index = 0
    host = infection.hosts[host_index]
    # add pathogen
    pathogen_index = infection.add_active_pathogen(
        pathogen_properties=[PathogenName.E_COLI, 0, {}],
        load=100,
        host_index=host_index,
    )
    assert len(infection.active_pathogens) == 1
    assert len(host.pathogens) == 1
    # remove pathogen
    infection.remove_active_pathogen(pathogen_index)
    assert len(infection.active_pathogens) == 0
    assert len(host.pathogens) == 0
