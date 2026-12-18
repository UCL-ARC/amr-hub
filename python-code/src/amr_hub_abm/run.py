"""Module to run the AMR Hub ABM simulation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from matplotlib import pyplot as plt

from amr_hub_abm.agent.agent import InfectionStatus
from amr_hub_abm.config import sim_config
from amr_hub_abm.simulation_factory import create_simulation

if TYPE_CHECKING:
    from amr_hub_abm.contact_analysis import ContactEpisode, ContactObservation
    from amr_hub_abm.simulation import Simulation

logger = logging.getLogger(__name__)


# =============================================================================
# Main Entry point
# =============================================================================
def simulate(  # noqa: PLR0913
    *,
    plot: bool = False,
    record: bool = False,
    live: bool = False,
    plot_trajectory: bool = False,
    use_gpu: bool = False,
    seed_infections: bool = False,
) -> None:
    """
    Simulate the AMR Hub ABM based on a configuration file.

    Parameters
    ----------
    plot : bool, optional
        Whether to save plots of the simulation at regular intervals, by default False
    record : bool, optional
        Whether to record agent states to a CSV file, by default False
    live : bool, optional
        Whether to display a live plot of the simulation, by default False
    plot_trajectory : bool, optional
        Whether to plot agent trajectories at the end of simulation, by default False
    seed_infections : bool, optional
        Whether to seed initial infections for demonstration purposes, by default False

    """
    config = sim_config
    simulation = create_simulation(config, use_gpu=use_gpu)

    if use_gpu:
        logger.info("GPU Acceleration Enabled: Routing physics to NVIDIA Warp")
        # Note: Plotting is now fully supported in GPU mode via unified spatial_engine
    else:
        logger.info("CPU Mode Enabled: Using legacy Python movement logic")

    # Manual setting infections should be replaced @yidilozdemir@arindamsaha1507
    if seed_infections:
        simulation.agents[0].infection_status = InfectionStatus.INFECTIOUS
        simulation.agents[1].infection_status = InfectionStatus.EXPOSED

    if plot:
        output_dir = Path("../simulation_outputs")
        output_dir.mkdir(parents=True, exist_ok=True)

    # Debug info Loop over each agent
    for agent in simulation.agents:
        msg = f"Agent {agent.agent_type, agent.idx} task list"
        logger.info(msg)
        msg = f"{[task.task_type.value for task in agent.tasks]}"
        logger.info(msg)

    logger.info("Simulation starting...")
    plot_path = Path("../simulation_outputs") if plot else None

    # --------------------------------------------------------------------------
    # This is the core sim where agent activity is simulated between recorded events
    run_steps(simulation, plot_path, record=record)
    # --------------------------------------------------------------------------

    if plot_trajectory:
        record = True
        plot_path = Path("../simulation_outputs")

    if record:
        logger.info("Recording agent states to CSV...")
        record_path = Path("simulation_outputs/agent_states.csv")

        # NG Fix Force the operating system to create the folder
        record_path.parent.mkdir(parents=True, exist_ok=True)
        simulation.record_agent_states(record_path)

        if plot_trajectory:
            logger.info("Plotting agent trajectories...")
            if plot_path is None:
                msg = "Plot path must be provided to plot agent trajectories."
                raise ValueError(msg)
            simulation.plot_agent_trajectories(record_path)

    # Writes Results to Disk (Updated to use unified spatial_engine)
    if getattr(simulation, "use_gpu", False) and hasattr(
        simulation.spatial_engine, "export_data"
    ):
        logger.info("Exporting GPU Telemetry to disk")
        simulation.spatial_engine.export_data(output_dir="simulation_outputs")

    logger.info("Simulation completed successfully...")

    if live:
        plt.ioff()  # turn interactive mode off
        plt.show()  # final blocking show so window stays up after sim ends


# =============================================================================


# =============================================================================
def run_steps(
    simulation: Simulation,
    plot_path: Path | None,
    *,
    record: bool,
    figures: list | None = None,
    trajectory: bool = False,  # NEW
) -> None:
    """
    Run the simulation loop until completion, optionally plotting live.

    Parameters
    ----------
    simulation : Simulation
        The simulation instance to run.
    plot_path : Path | None
        Directory to save plots if plotting is enabled, otherwise None.
    record : bool
        Whether to record agent states to a CSV file at the end of simulation.
    figures : list | None, optional
        List of Matplotlib figure objects for live plotting, by default None
    trajectory : bool, optional
        Whether to plot agent trajectories at the end of simulation, by default False

    """
    while simulation.time < simulation.total_simulation_time:
        simulation.step(plot_path=plot_path, record=record)

        if figures is not None and simulation.time % 100 == 0:
            simulation.plot_live(figures, trajectory=trajectory)

    if record:
        simulation.record_current_state()


# =============================================================================


def run_and_analyse_contacts(
    output_dir: Path,
    *,
    distance_threshold: float = 0.1,
    bins: int = 50,
    use_gpu: bool = False,
    heatmap_format: str = "png",
) -> tuple[list[ContactObservation], list[ContactEpisode]]:
    """
    Run one complete simulation without plotting and analyse agent contacts.

    Trajectories and contact analysis outputs are written to ``output_dir``.

    Parameters
    ----------
    output_dir : Path
        Directory for trajectory CSVs and the ``contact_analysis`` outputs.
    distance_threshold : float, optional
        Maximum distance for two agents to be in contact, by default 0.1
    bins : int, optional
        Number of spatial bins per axis in the heatmaps, by default 50
    use_gpu : bool, optional
        Whether to use GPU acceleration, by default False
    heatmap_format : str, optional
        Image format of the heatmaps, by default ``"png"``; the dashboard uses
        ``"svg"``.

    Returns
    -------
    tuple[list[ContactObservation], list[ContactEpisode]]
        The detected contact observations and the grouped contact episodes.

    """
    # Imported lazily because contact_analysis forces the non-interactive Agg
    # matplotlib backend, which would break live plotting elsewhere in this module.
    from amr_hub_abm.contact_analysis import analyze_contacts  # noqa: PLC0415

    simulation = create_simulation(sim_config, use_gpu=use_gpu)
    run_steps(simulation, None, record=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    simulation.record_agent_states(output_dir / "agent_states.csv")
    return analyze_contacts(
        output_dir,
        output_dir / "contact_analysis",
        distance_threshold=distance_threshold,
        bins=bins,
        buildings=simulation.space,
        heatmap_format=heatmap_format,
    )


# =============================================================================
# Make True for GPU
if __name__ == "__main__":
    simulate(use_gpu=False, record=True)
# =============================================================================
