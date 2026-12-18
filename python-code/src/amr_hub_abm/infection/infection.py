"""Module defining infection, pathogen, drug, and host properties and functions."""

import pandas as pd

from amr_hub_abm.agent.enums import InfectionStatus
from amr_hub_abm.infection.enums import PathogenName

# dummy variables
INFECTIOUS_THRESHOLD = 100
RECOVERED_THRESHOLD = 50


class PathogenStrain:
    """Representation of pathogen strain information in the AMR Hub ABM simulation."""

    def __init__(
        self,
        strain_id: int,
        resistance: dict,
        infectiousness_multiplier: float = 1,
        virulence_multiplier: float = 1,
    ) -> None:
        """Initialise PathogenStrain instance."""
        # some strains have names, but it's not necessary to include them here
        self.strain_id = strain_id
        self.resistance = resistance
        # multiplier for pathogen likelihood to infect a host
        self.infectiousness_multiplier = infectiousness_multiplier
        # multiplier for pathogen disease progression/severity
        self.virulence_multiplier = virulence_multiplier


class Pathogen:
    """Representation of a pathogen in the AMR Hub ABM simulation."""

    def __init__(self, name: PathogenName, strain: PathogenStrain) -> None:
        """Initialise Pathogen instance."""
        self.name = name
        self.strain = strain


class Infection:
    """Representation of all infections in the AMR Hub ABM simulation."""

    def __init__(self, host_number: int = 0) -> None:
        """
        Initialise Infection class.

        Parameters
        ----------
        host_number : int
            Number of hosts for possible infections in the simulation.

        """
        # available hosts in simulation
        self.hosts: list[Host] = (
            [Host() for _ in range(host_number)] if host_number else []
        )
        # active infections in simulation
        self.active_infections: pd.DataFrame = pd.DataFrame(
            columns=["pathogen", "host_index", "load", "status"]
        )
        # inactive infections that have run their course in the simulation
        # (accounts for both recovery and 'near misses')
        self.archived_infections: pd.DataFrame = pd.DataFrame(
            columns=["pathogen", "host_index", "load", "status"]
        )

    def add_active_infection(
        self,
        pathogen: Pathogen,
        host_index: int,
        load: float,
        status: InfectionStatus = InfectionStatus.EXPOSED,
    ) -> int:
        """
        Add a new row to the end of the active_infections dataframe.

        Each row represents an instance of an active infection in the simulation.

        Parameters
        ----------
        pathogen : Pathogen
            The pathogen infecting the host.
        host_index : int
            Index of the infected host in `self.hosts`.
        load : float
            Level of pathogen presence in the host.
        status : InfectionStatus
            Host's current infection status.

        Returns
        -------
        int
            The DataFrame index assigned to the new infection row.

        Notes
        -----
        Adding multiple rows in a single call TBA.

        """
        # dataframe index for active pathogen
        infection_index = len(self.active_infections)
        # add to dataframe
        self.active_infections.loc[infection_index] = [
            pathogen,
            host_index,
            load,
            status,
        ]
        # add index to host list of pathogens
        self.hosts[host_index].add_infection(infection_index)
        return infection_index

    def remove_active_infection(
        self, infection_index: int, *, archive: bool = True
    ) -> None:
        """
        Remove the specified row from the active_infections dataframe.

        If archive is true, add the removed infection row to archived_infections.

        Parameters
        ----------
        infection_index : int
            Index of the infection row in active_infections.
        archive: bool
            Flag for storing the removed infection in archived_infections.

        Notes
        -----
        Removing multiple rows in a single call TBA.

        """
        # get index of affected host
        host_index = self.active_infections.loc[infection_index]["host_index"]
        # remove index from host list of pathogens
        self.hosts[host_index].remove_infection(infection_index)
        # store record of infection in archive dataframe
        if archive:
            # add to archive
            self.archived_infections.loc[len(self.archived_infections)] = (
                self.active_infections.loc[infection_index]
            )
        # remove from active dataframe
        self.active_infections = self.active_infections.drop(index=infection_index)

    def update_infections(self) -> None:
        """
        Update the active_infections dataframe for one simulation step.

        Transitions infection status based on load thresholds.

        Notes
        -----
        Mostly dummy behaviour; pending further updates.

        """
        # change pathogen loads (grow/reduce depending on time/medication administered)
        self.active_infections["load"] *= 1.2  # NOTE: dummy behaviour

        # for all status == INFECTIOUS, if load < threshold change status to RECOVERED
        infectious_mask = self.active_infections["status"] == InfectionStatus.INFECTIOUS
        below_recovered_threshold_mask = (
            self.active_infections["load"] < RECOVERED_THRESHOLD
        )
        newly_recovered_mask = infectious_mask & below_recovered_threshold_mask
        if newly_recovered_mask.any():
            self.active_infections.loc[newly_recovered_mask, "status"] = (
                InfectionStatus.RECOVERED
            )

        # for all status == EXPOSED, if load > threshold change status to INFECTIOUS
        exposed_mask = self.active_infections["status"] == InfectionStatus.EXPOSED
        above_infectious_threshold_mask = (
            self.active_infections["load"] > INFECTIOUS_THRESHOLD
        )
        newly_infectious_mask = exposed_mask & above_infectious_threshold_mask
        if newly_infectious_mask.any():
            self.active_infections.loc[newly_infectious_mask, "status"] = (
                InfectionStatus.INFECTIOUS
            )


class Host:
    """Representation of a host for infection in the AMR Hub ABM simulation."""

    def __init__(self) -> None:
        """Initialise Host instance."""
        # list of dataframe indices from active_infections to find
        # all current infections
        self.infections: list[int] = []
        # list of pathogens/strains host is resistant to
        self.resistance: list = []

    def add_infection(self, infection_index: int) -> None:
        """
        Add an active infection to the host.

        Parameters
        ----------
        infection_index : int
            Index of the infection row in `Infection.active_infections`.

        """
        self.infections.append(infection_index)

    def remove_infection(self, infection_index: int) -> None:
        """
        Remove an infection from the host.

        Parameters
        ----------
        infection_index : int
            Index of the infection row in `Infection.active_infections`.

        """
        self.infections.remove(infection_index)
