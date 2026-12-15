"""Module defining infection, pathogen, drug, and host properties and functions."""

import pandas as pd

from amr_hub_abm.agent.enums import InfectionStatus
from amr_hub_abm.infection.enums import PathogenName

# dummy variables
INFECTIOUS_THRESHOLD = 100
RECOVERED_THRESHOLD = 50


class Pathogen:
    """Representation of a pathogen in the AMR Hub ABM simulation."""

    def __init__(self, name: PathogenName, strain: int, resistance: dict) -> None:
        """Initialise Pathogen instance."""
        self.name = name
        self.strain = strain
        self.resistance = resistance


class Infection:
    """Representation of all infections in the AMR Hub ABM simulation."""

    def __init__(self, host_number: int = 0) -> None:
        """
        Initialise Infection class.

        host_number: Number of hosts for possible infections in the simulation.
        """
        # available hosts in simulation
        self.hosts: list[Host] = (
            [Host() for _ in range(host_number)] if host_number else []
        )
        # active pathogens in simulation
        self.active_pathogens: pd.DataFrame = pd.DataFrame(
            columns=["name", "strain", "resistance", "load", "host_index", "status"]
        )

    def add_active_pathogen(
        self,
        pathogen_properties: list,
        load: float,
        host_index: int,
        status: InfectionStatus = InfectionStatus.EXPOSED,
    ) -> int:
        """
        Add new row to end of active_pathogens containing pathogen information.

        The pathogen_properties list is currently assumed to contain
        [name: PathogenName, strain: int, resistance: dict].

        NOTE: Revisit pathogen_properties later + add functionality for
        adding multiple rows more efficiently.

        pathogen_properties: A list containing the pathogen name,
                             strain, and drug resistance(s).
        load: Levels of pathogen presence in Host.
        host_index: Index of infected host in hosts list.
        status: Host's current infection status.
        """
        # dataframe index for active pathogen
        pathogen_index = len(self.active_pathogens)
        name, strain, resistance = pathogen_properties
        # add to dataframe
        self.active_pathogens.loc[pathogen_index] = [
            name,
            strain,
            resistance,
            load,
            host_index,
            status,
        ]
        # add index to host list of pathogens
        self.hosts[host_index].add_infection(pathogen_index)
        return pathogen_index

    def remove_active_pathogen(self, pathogen_index: int) -> None:
        """
        Remove specified row from active_pathogens dataframe.

        NOTE: Add functionality for removing multiple rows more efficiently.

        pathogen_index: Index of pathogen in active_pathogens.
        """
        # get index of affected host
        host_index = self.active_pathogens.loc[pathogen_index]["host_index"]
        # remove index from host list of pathogens
        self.hosts[host_index].remove_infection(pathogen_index)
        # remove from dataframe
        self.active_pathogens = self.active_pathogens.drop(index=pathogen_index)

    def update_infections(self) -> None:
        """
        Update active_pathogens dataframe.

        NOTE: Needs tests and a lot more development.
        """
        # change pathogen loads (grow/reduce depending on time/medication administered)
        self.active_pathogens["load"] *= 1.2  # NOTE: dummy behaviour

        # for all status == INFECTIOUS, if load < threshold change status to RECOVERED
        infectious_infections = self.active_pathogens.loc[
            self.active_pathogens["status"] == InfectionStatus.INFECTIOUS
        ]
        below_recovered_threshold = self.active_pathogens.loc[
            self.active_pathogens["load"] < RECOVERED_THRESHOLD
        ]
        newly_recovered = infectious_infections & below_recovered_threshold
        if newly_recovered:
            self.active_pathogens.loc[newly_recovered, "status"] = (
                InfectionStatus.RECOVERED
            )

        # for all status == EXPOSED, if load > threshold change status to INFECTIOUS
        exposed_infections = self.active_pathogens.loc[
            self.active_pathogens["status"] == InfectionStatus.EXPOSED
        ]
        above_infectious_threshold = self.active_pathogens.loc[
            self.active_pathogens["load"] > INFECTIOUS_THRESHOLD
        ]
        newly_infectious = exposed_infections & above_infectious_threshold
        if newly_infectious:
            self.active_pathogens.loc[newly_infectious, "status"] = (
                InfectionStatus.INFECTIOUS
            )


class Host:
    """Representation of a host for infection in the AMR Hub ABM simulation."""

    def __init__(self) -> None:
        """Initialise Host instance."""
        # list of dataframe indices from active_pathogens to find
        # all pathogens host is currently infected with
        self.pathogens: list[int] = []
        # list of pathogens/strains host is resistant to
        self.resistance: list = []

    def add_infection(self, pathogen_index: int) -> None:
        """
        Add active infection to host's list of pathogens.

        pathogen_index: Index of pathogen in active_pathogens
                        (from Infection class).
        """
        self.pathogens.append(pathogen_index)

    def remove_infection(self, pathogen_index: int) -> None:
        """
        Remove infection from host's list of pathogens.

        pathogen_index: Index of pathogen in active_pathogens
                        (from Infection class).
        """
        self.pathogens.remove(pathogen_index)
