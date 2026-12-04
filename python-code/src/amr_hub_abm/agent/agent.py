"""
Module to represent an agent in the AMR Hub ABM simulation.

This module defines the `Agent` class, which represents an individual agent in the
simulation. The `Agent` class includes attributes for the agent's location, heading,
tasks, and infection status, as well as methods for moving the agent, performing
tasks, and recording the agent's state over time. The module also defines related
classes and enumerations, such as `AgentType`, `InfectionStatus`, and `Record`, to
support the functionality of the `Agent` class.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from amr_hub_abm.agent.enums import AgentType, InfectionStatus
from amr_hub_abm.agent.internal_state import InternalState
from amr_hub_abm.agent.kinematics import MovementStrategy
from amr_hub_abm.agent.output import Record, record_state
from amr_hub_abm.exceptions import NonNegativeValueError, SimulationModeError
from amr_hub_abm.spatial.furniture import ContentType
from amr_hub_abm.task.routing import perform_journey
from amr_hub_abm.task.task import (
    Task,
    TaskOccupyContent,
    TaskSource,
    TaskType,
)
from amr_hub_abm.task.task_builders import TASK_BUILDERS, build_task_context
from amr_hub_abm.task.tasklist import (
    perform_due_data_task,
    perform_in_progress_task,
    perform_moving_to_task_location,
    perform_need_task,
    perform_suspended_task,
    perform_to_be_started_task,
)

if TYPE_CHECKING:
    from numpy.random import Generator

    from amr_hub_abm.spatial.engine import SpatialQuery
    from amr_hub_abm.spatial.location import Location
    from amr_hub_abm.task.routing import Journey
    from amr_hub_abm.task.task_duration import TaskDurationConfig


TASK_TYPES = [task_type.name.lower() for task_type in TaskType]

logger = logging.getLogger(__name__)


# --8<--- [start:Agent]
@dataclass
class Agent:
    """Representation of an agent in the AMR Hub ABM simulation."""

    # ------------------------------------------------------------------------------
    idx: int
    location: Location
    heading_rad: float
    rng_generator: Generator

    interaction_radius: float = field(default=0.01)
    tasks: list[Task] = field(default_factory=list)
    journey: Journey | None = field(default=None, init=False)
    routing_buffer_steps: int = 0
    routing_door_duration: int = 1
    agent_type: AgentType = field(default=AgentType.GENERIC)
    infection_status: InfectionStatus = field(default=InfectionStatus.SUSCEPTIBLE)
    infection_details: dict = field(default_factory=dict)
    internal_state: InternalState = field(default_factory=InternalState)
    retry_data_tasks: bool = field(default=False)

    movement_speed: float = field(default=0.001)  # metres per simulation time step
    movement_strategy: MovementStrategy = field(default=MovementStrategy.FIXED)
    base_movement_speed: float = field(init=False)
    stochasticity: float = field(default=5.0)  # degrees of randomness in movement

    trajectory_length: int = field(default=0)
    trajectory: Record = field(init=False)

    stationary: bool = field(default=False, init=False)

    # NG Added for GPU compatibility placeholder
    use_gpu: bool = field(default=False)
    target_x: float = field(default=0.0)
    target_y: float = field(default=0.0)

    # --8<--- [end:Agent]
    # ------------------------------------------------------------------------------

    @property
    def heading_degrees(self) -> float:
        """
        Get the heading of the agent in degrees.

        Returns
        -------
        float
            Heading of the agent in degrees [0, 360).

        """
        return math.degrees(self.heading_rad)

    @heading_degrees.setter
    def heading_degrees(self, value: float) -> None:
        """
        Set the heading of the agent in degrees.

        Converts to radians and ensures it is between 0 and 360 degrees.

        Parameters
        ----------
        value : float
            The heading of the agent in degrees.

        """
        self.heading_rad = math.radians(value) % (2 * math.pi)

    def __post_init__(self) -> None:
        """
        Post-initialization to setup the trajectory record and validate parameters.

        Raises
        ------
        ValueError
            If the trajectory length is negative.

        """
        # Ensure heading is between 0 and 360 degrees
        self.heading_rad = self.heading_rad % (2 * math.pi)
        self.base_movement_speed = self.movement_speed

        logger.debug(
            "Created Agent id %s of type %s at location %s with heading %s",
            self.idx,
            self.agent_type,
            self.location,
            self.heading_rad,
        )

        if self.trajectory_length < 0:
            msg = "trajectory_length must be non-negative."
            raise NonNegativeValueError(msg)

        if self.trajectory_length > 0:
            self.trajectory = Record(total_time=self.trajectory_length)

    def __repr__(self) -> str:
        """
        Return a string representation of the agent.

        Returns
        -------
        str
            A string representation of the agent, including its index, location,
            heading, interaction radius, type, and infection status.

        """
        return (
            f"Agent(idx={self.idx}, {self.location}, "
            f"{math.degrees(self.heading_rad):.2f}°, "
            f"{self.interaction_radius}, {self.agent_type.value}, "
            f"{self.infection_status.value})"
        )

    def add_task(  # noqa: PLR0913
        self,
        time: int,
        time_needed: int,
        location: Location,
        event_type: str,
        additional_info: dict | None = None,
        *,
        source: TaskSource = TaskSource.OTHER,
    ) -> None:
        """
        Add a task to the agent's task list and log the addition.

        Parameters
        ----------
        time : int
            The time at which the task is added.
        location : Location
            The location associated with the task.
        event_type : str
            The type of task to add.
        additional_info : dict | None, optional
            Additional information required for certain task types.
        source : TaskSource, optional
            Origin of the task.

        Raises
        ------
        SimulationModeError
            If the event_type is invalid.

        """
        if event_type not in TASK_TYPES:
            msg = f"Invalid task type: {event_type}. Must be one of {TASK_TYPES}."
            raise SimulationModeError(msg)
        task_type = TaskType[event_type.upper()]
        if task_type == TaskType.GENERIC:
            msg = "Task type GENERIC not implemented yet."
            raise NotImplementedError(msg)

        context = build_task_context(
            time=time,
            time_needed=time_needed,
            location=location,
            additional_info=additional_info,
        )

        task = TASK_BUILDERS[task_type](context)
        task.source = source
        self.tasks.append(task)

    def perform_task(
        self, current_time: int, engine: SpatialQuery, *, record: bool = False
    ) -> None:
        """
        Perform the agent's current task if it's due.

        Parameters
        ----------
        current_time : int
            The current time step in the simulation.
        engine : SpatialQuery
            The engine instance used to resolve geometry queries and bounds.
        record : bool, optional
            Whether to record the agent's state at the current time step.

        """
        if record:
            logger.info(
                "Recording state for Agent id %s at time %s: location=%s",
                self.idx,
                current_time,
                self.location,
            )
            record_state(agent=self, current_time=current_time)

        self.movement_speed = self.base_movement_speed
        # GPU physics runs even on waiting/service ticks. Only a movement
        # handler may replace this hold-position target for the current step.
        self.target_x, self.target_y = self.location.x, self.location.y
        if not self.tasks:
            return

        task_handlers = (
            perform_journey,
            perform_in_progress_task,
            perform_moving_to_task_location,
            perform_need_task,
            perform_due_data_task,
            perform_suspended_task,
            perform_to_be_started_task,
        )

        for handler in task_handlers:
            # We now pass the engine dynamically down into the task handlers!
            if handler(self, current_time=current_time, engine=engine):
                return

    def update_movement_speed_for_task(self, task: Task, current_time: int) -> None:
        """
        Pace travel to the task's scheduled start time.

        Speed is recalculated from the remaining distance and time at every
        movement step. Once the task's start time is reached, the configured
        base speed is used.
        """
        self.movement_speed = self.base_movement_speed
        if task.fixed_speed and task.location is not None:
            # Shorten the last step to avoid oscillating across a narrow doorway.
            self.movement_speed = min(
                self.base_movement_speed, self.location.distance_to(task.location)
            )
            return
        if (
            task.fixed_speed
            or self.movement_strategy != MovementStrategy.DEADLINE_PACED
            or task.location is None
        ):
            return

        task_start_time = task.time_due - task.time_needed
        remaining_time = task_start_time - current_time
        if remaining_time > 0:
            self.movement_speed = (
                self.location.distance_to(task.location) / remaining_time
            )

    def attempt_task_insertion(
        self,
        next_task: Task,
        next_task_move_time: float,
        current_time: int,
        engine: SpatialQuery,
        task_durations: TaskDurationConfig,
    ) -> bool:
        """
        Attempt to insert a task to occupy an empty chair.

        Parameters
        ----------
        next_task : Task
            The next task for which to attempt insertion of an occupy_content task.
        next_task_move_time : float
            The time at which the next task is scheduled to move to the next stage.
        current_time : int
            The current time step in the simulation.
        engine : SpatialQuery
            The SpatialQuery instance for resolving spatial queries.

        Returns
        -------
        bool
            Whether an occupy-content task was inserted.

        """
        if isinstance(next_task, TaskOccupyContent):
            return False
        if self.stationary:
            return False

        room = engine.get_room(self)
        if room is None:
            logger.info(
                "Agent id %s is not located in any room. Cannot check for "
                "empty chairs for task %s.",
                self.idx,
                next_task.task_type.name,
            )
            return False

        empty_chairs = [
            content
            for content in room.contents
            if content.content_type == ContentType.CHAIR and content.available
        ]

        logger.info(
            "Agent id %s found %s empty chairs in room %s for task %s.",
            self.idx,
            len(empty_chairs),
            room.name,
            next_task.task_type.name,
        )

        if empty_chairs:
            chair = empty_chairs[0]
            estimated_time_to_chair = engine.estimate_time_to_reach_location(
                self, chair.location
            )
            if current_time + estimated_time_to_chair < next_task_move_time:
                self.add_task(
                    time=current_time,
                    time_needed=task_durations.time_needed_occupy_content,
                    location=chair.location,
                    event_type="occupy_content",
                    additional_info={
                        "content_type": ContentType.CHAIR,
                        "room": room,
                        "content": chair,
                    },
                )
                logger.info(
                    """
                    Current time: %s
                    Estimated time to chair: %s
                    Next task move time: %s.
                    Agent id %s inserted occupy_content task for chair at location %s
                    to be performed before next task move time %s.
                    """,
                    current_time,
                    estimated_time_to_chair,
                    next_task_move_time,
                    self.idx,
                    chair.location,
                    next_task_move_time,
                )
                logger.warning(
                    """
                    Length of task list %s at time %s.
                    """,
                    len(self.tasks),
                    current_time,
                )
                return True
        return False
