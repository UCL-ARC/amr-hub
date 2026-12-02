"""Run a simulation against a prepared location database without recording."""

import argparse
from pathlib import Path

from amr_hub_abm.config import SimulationConfig
from amr_hub_abm.run import run_steps
from amr_hub_abm.simulation_factory import create_simulation


def main() -> None:
    """Read the simulation config and run all configured ticks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = SimulationConfig.from_file(parser.parse_args().config)
    sim = create_simulation(config)
    print(f"Loaded {len(sim.agents)} agents; running {sim.total_simulation_time} ticks")
    run_steps(sim, None, record=False)
    print(f"Completed {sim.time}/{sim.total_simulation_time} ticks")


if __name__ == "__main__":
    main()
