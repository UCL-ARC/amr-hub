"""
Module for AMR Hub ABM tasks.

Design notes
------------
- ``Task`` is a plain dataclass with an explicit ``location`` field. Subclasses
  exist only where there is genuine behaviour (door buffering, content lookup),
  not just to set a location.
- Subclass-specific behaviour is expressed through lifecycle hooks
  (``on_start_moving``, ``on_started``, ``on_completed``) instead of
  ``isinstance`` checks in the base class.
- ``update_progress`` is a small explicit state machine: one handler per
  ``TaskProgress`` state.
- ``create_task`` is a factory that owns per-type defaults (durations etc.),
  so ``Agent.add_task`` no longer needs a long if/elif chain.
- The spatial engine (``SpatialQuery``) is threaded through as an explicit
  ``engine`` parameter rather than being accessed via the agent. This keeps
  the task layer decoupled from the agent's attributes and allows swapping
  CPU/GPU backends transparently.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

from amr_hub_abm.agent.utils import add_agent_occupancy, remove_agent_occupancy
from amr_hub_abm.exceptions import SimulationModeError, TimeError
from amr_hub_abm.spatial.location import Location

if TYPE_CHECKING:
    from amr_hub_abm.agent.agent import Agent
    from amr_hub_abm.spatial.door import Door
    from amr_hub_abm.spatial.engine import SpatialQuery
    from amr_hub_abm.spatial.furniture import Content
    from amr_hub_abm.spatial.room import Room


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TaskProgress(IntEnum):
    """Enumeration of possible task progress states."""

    NOT_STARTED = 0
    MOVING_TO_LOCATION = 1
    SUSPENDED = 2
    IN_PROGRESS = 3
    COMPLETED = 4


class TaskType(IntEnum):
    """Enumeration of possible task types."""

    GENERIC = 0
    OFFICE_WORK = 1
    NURSE_ROUND = 2
    ATTEND_PATIENT = 3
    GOTO_LOCATION = 4
    GOTO_AGENT = 5
    ATTEND_BELL = 6
    STAY_IN_BED = 7
    STAY_IN_ROOM = 8
    INTERACT_WITH_AGENT = 9
    DOOR_ACCESS = 10
    WORKSTATION = 11
    OCCUPY_CONTENT = 12


class TaskSource(IntEnum):
    """Origin of a task."""

    OTHER = 0
    LOCATION_DATA = 1
    NEED = 2


# ---------------------------------------------------------------------------
# Base task
# ---------------------------------------------------------------------------


@dataclass
class Task:
    """
    Representation of a task assigned to an agent.

    A task is a small state machine driven by ``update_progress``. Subclasses
    customise behaviour via the lifecycle hooks ``prepare``,
    ``on_start_moving``, ``on_started`` and ``on_completed`` rather than by
    being special-cased in the base class.

    Parameters
    ----------
    time_needed : int
        The time required to complete the task.
    time_due : int
        The time by which the task should be completed.
    location : Location | None
        Where the task is performed. Simple task types (goto, workstation,
        attend patient) pass this directly; subclasses that derive their own
        location (door access, occupy content) may leave it None and set it
        in ``__post_init__`` / ``prepare``.
    progress : TaskProgress, optional
        Current progress. Defaults to NOT_STARTED.
    priority : int, optional
        Priority; higher values take precedence for equal due times. Defaults to 2.
    source : TaskSource, optional
        Origin of the task. Defaults to OTHER.

    """

    time_needed: int
    time_due: int
    location: Location | None = None

    task_type: TaskType = field(default=TaskType.GENERIC, kw_only=True)
    progress: TaskProgress = field(default=TaskProgress.NOT_STARTED, kw_only=True)
    priority: int = field(default=2, kw_only=True)
    source: TaskSource = field(default=TaskSource.OTHER, kw_only=True)

    inferred: bool = field(default=False, kw_only=True)
    fixed_speed: bool = field(default=False, kw_only=True)
    lateness_steps: int = field(default=0, init=False)

    time_started: int | None = field(init=False, default=None)
    time_completed: int | None = field(init=False, default=None)
    elapsed_before_pause: int = field(init=False, default=0)
    active_since: int | None = field(init=False, default=None)
    suspended_by_lifecycle: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        """Validate timing attributes."""
        if self.time_needed < 0:
            msg = "Time needed for a task cannot be negative."
            raise TimeError(msg)
        if self.time_due < 0:
            msg = "Time due for a task cannot be negative."
            raise TimeError(msg)

    # -- lifecycle hooks (no-ops on the base class) -------------------------

    def prepare(self, agent: Agent) -> bool:  # noqa: ARG002
        """
        Resolve any late-bound state before the task is first scheduled.

        Called while the task is NOT_STARTED (e.g. ``TaskOccupyContent``
        resolves currently available content here).

        Returns
        -------
        bool
            Whether the task is ready for scheduling.

        """
        return True

    def routing_room_id(self) -> int | None:
        """Return a required approach room, or resolve it from the location."""
        return None

    def target_reached(self, agent: Agent, engine: SpatialQuery) -> bool:
        """Check arrival using the spatial engine."""
        return self.location is not None and engine.is_target_reached(
            agent.location, self.location, agent.interaction_radius
        )

    def on_dispatch(self, agent: Agent) -> bool:  # noqa: ARG002
        """
        Claim resources immediately before the task begins moving.

        Returns
        -------
        bool
            Whether the task acquired any resources needed to start.

        """
        return True

    def on_start_moving(self, agent: Agent, engine: SpatialQuery) -> None:
        """Handle the transition to MOVING_TO_LOCATION."""

    def on_started(self, agent: Agent, current_time: int) -> None:
        """Handle the transition to IN_PROGRESS."""

    def on_resumed(self, agent: Agent, current_time: int) -> None:
        """Handle the resumption of previously started work."""

    def on_suspended(
        self, agent: Agent, current_time: int, engine: SpatialQuery
    ) -> None:
        """Release resources held by an interrupted task."""

    def on_completed(
        self, agent: Agent, current_time: int, engine: SpatialQuery
    ) -> None:
        """Handle the transition to COMPLETED."""

    # -- timing --------------------------------------------------------------

    def time_spent(self, current_time: int) -> int:
        """
        Calculate the time spent on the task so far.

        Raises
        ------
        TimeError
            If the task is COMPLETED or IN_PROGRESS but the corresponding
            timestamps are missing.

        """
        if self.progress == TaskProgress.COMPLETED:
            if self.time_started is None:
                msg = "Task marked as completed but start time is None."
                raise TimeError(msg)
            if self.time_completed is None:
                msg = "Task marked as completed but completion time is None."
                raise TimeError(msg)
            start = self.active_since
            if start is None:
                start = self.time_started
            return self.elapsed_before_pause + self.time_completed - start

        if self.progress == TaskProgress.IN_PROGRESS:
            if self.time_started is None:
                msg = "Task marked as in progress but start time is None."
                raise TimeError(msg)
            start = self.active_since
            if start is None:
                start = self.time_started
            return self.elapsed_before_pause + current_time - start

        return self.elapsed_before_pause

    def suspend(self, current_time: int, agent: Agent, engine: SpatialQuery) -> None:
        """Suspend active work or travel without losing elapsed work."""
        if self.progress not in {
            TaskProgress.IN_PROGRESS,
            TaskProgress.MOVING_TO_LOCATION,
        }:
            msg = "Only active or moving tasks can be suspended."
            raise SimulationModeError(msg)
        if self.progress == TaskProgress.IN_PROGRESS:
            self.elapsed_before_pause = self.time_spent(current_time)
            self.active_since = None
        self.on_suspended(agent, current_time, engine)
        remove_agent_occupancy(agent, current_time=current_time, engine=engine)
        self.suspended_by_lifecycle = True
        self.progress = TaskProgress.SUSPENDED

    # -- state machine ---------------------------------------------------------

    def update_progress(
        self, current_time: int, agent: Agent, engine: SpatialQuery
    ) -> None:
        """
        Advance the task state machine by one tick.

        Dispatches to a handler per ``TaskProgress`` state. Completion is
        checked first since it can occur from any active state.
        """
        if self.progress == TaskProgress.COMPLETED:
            return

        if (
            self.progress == TaskProgress.IN_PROGRESS
            and self.time_spent(current_time) >= self.time_needed
        ):
            self._complete(current_time, agent, engine)
            return

        handler = {
            TaskProgress.IN_PROGRESS: self._tick_in_progress,
            TaskProgress.MOVING_TO_LOCATION: self._tick_moving,
            TaskProgress.NOT_STARTED: self._tick_not_started,
            TaskProgress.SUSPENDED: self._tick_not_started,
        }[self.progress]
        handler(current_time, agent, engine)

    def _complete(self, current_time: int, agent: Agent, engine: SpatialQuery) -> None:
        self.progress = TaskProgress.COMPLETED
        self.time_completed = current_time
        logger.info(
            "Task %s completed for Agent %s at t=%d.",
            self.task_type.name,
            agent.idx,
            current_time,
        )
        self.on_completed(agent, current_time, engine)

    def _tick_in_progress(
        self,
        current_time: int,  # noqa: ARG002
        agent: Agent,
        engine: SpatialQuery,  # noqa: ARG002
    ) -> None:
        logger.info(
            "Agent %s performing task %s at location %s.",
            agent.idx,
            self.task_type.name,
            self.location,
        )

    def _tick_moving(
        self, current_time: int, agent: Agent, engine: SpatialQuery
    ) -> None:
        if self.location is None:
            msg = f"Task {self.task_type.name} has no location to move to."
            raise SimulationModeError(msg)

        if self.target_reached(agent, engine):
            self._start(current_time, agent)
            return

        agent.update_movement_speed_for_task(self, current_time)
        engine.head_to_point(agent, (self.location.x, self.location.y))
        engine.move_one_step(agent)

    def _tick_not_started(
        self, current_time: int, agent: Agent, engine: SpatialQuery
    ) -> None:
        if self.location is None:
            msg = f"Task {self.task_type.name} has no location set."
            raise SimulationModeError(msg)

        if self.target_reached(agent, engine):
            self._start(current_time, agent)
            return

        self.progress = TaskProgress.MOVING_TO_LOCATION
        self.on_start_moving(agent, engine)
        remove_agent_occupancy(agent, current_time=current_time, engine=engine)
        logger.info("Agent %s moving to task location %s.", agent.idx, self.location)
        agent.update_movement_speed_for_task(self, current_time)
        engine.head_to_point(agent, (self.location.x, self.location.y))
        engine.move_one_step(agent)

    def _start(self, current_time: int, agent: Agent) -> None:
        self.progress = TaskProgress.IN_PROGRESS
        self.active_since = current_time
        if self.time_started is None or not self.suspended_by_lifecycle:
            self.time_started = current_time
            self.lateness_steps = max(
                0, current_time - (self.time_due - self.time_needed)
            )
            if self.fixed_speed and not self.inferred and self.lateness_steps:
                logger.warning(
                    "Agent %s started task %s %s steps late after inferred travel.",
                    agent.idx,
                    self.task_type.name,
                    self.lateness_steps,
                )
            self.on_started(agent, current_time)
        else:
            self.on_resumed(agent, current_time)

    def __repr__(self) -> str:
        """Representation of the task."""
        return (
            f"{type(self).__name__}(type={self.task_type.name}, "
            f"priority={self.priority}, progress={self.progress.name}, "
            f"time_needed={self.time_needed}, time_due={self.time_due})"
        )


# ---------------------------------------------------------------------------
# Subclasses with real behaviour
# ---------------------------------------------------------------------------


@dataclass
class TaskAttendPatient(Task):
    """An 'attend patient' task. Carries the patient so the UI/agent can refer to it."""

    task_type: TaskType = field(default=TaskType.ATTEND_PATIENT, kw_only=True)
    patient: Agent | None = None

    def __post_init__(self) -> None:
        """Validate patient and set location."""
        super().__post_init__()
        if self.patient is None:
            msg = "TaskAttendPatient requires a patient."
            raise SimulationModeError(msg)
        self.location = self.patient.location


@dataclass
class TaskDoorAccess(Task):
    """A 'door access' task: position the agent just beyond the door midpoint."""

    task_type: TaskType = field(default=TaskType.DOOR_ACCESS, kw_only=True)
    door: Door | None = None
    building: str = ""
    floor: int = 0
    destination_room: int = -1
    buffer_distance: float = 0.05

    def __post_init__(self) -> None:
        """Validate door and compute midpoint location."""
        super().__post_init__()
        if self.door is None:
            msg = "TaskDoorAccess requires a door."
            raise SimulationModeError(msg)
        self.location = self._midpoint_location()

    def _midpoint(self) -> tuple[float, float]:
        assert self.door is not None  # noqa: S101 - validated in __post_init__
        if self.door.start is None or self.door.end is None:
            msg = "Door must have defined start and end points."
            raise SimulationModeError(msg)
        return (
            (self.door.start[0] + self.door.end[0]) / 2,
            (self.door.start[1] + self.door.end[1]) / 2,
        )

    def _midpoint_location(
        self, x_offset: float = 0.0, y_offset: float = 0.0
    ) -> Location:
        mid_x, mid_y = self._midpoint()
        return Location(
            building=self.building,
            floor=self.floor,
            x=mid_x + x_offset,
            y=mid_y + y_offset,
        )

    def routing_room_id(self) -> int | None:
        """Require approach from the recorded crossing's source room."""
        assert self.door is not None  # noqa: S101
        return next(r for r in self.door.connecting_rooms if r != self.destination_room)

    def target_reached(self, agent: Agent, engine: SpatialQuery) -> bool:
        """Require inferred crossings to arrive on the destination side."""
        if not super().target_reached(agent, engine):
            return False
        if not self.inferred:
            return True
        room = engine.get_room(agent)
        return room is not None and room.room_id == self.destination_room

    def on_start_moving(self, agent: Agent, engine: SpatialQuery) -> None:
        """Offset the target to the correct side of the door for the destination."""
        if self.inferred:
            assert self.door is not None  # noqa: S101
            assert self.door.start is not None  # noqa: S101
            assert self.door.end is not None  # noqa: S101
            dx = self.door.end[0] - self.door.start[0]
            dy = self.door.end[1] - self.door.start[1]
            length = math.hypot(dx, dy)
            offset = max(self.buffer_distance, 2 * agent.interaction_radius)
            for sign in (1, -1):
                candidate = self._midpoint_location(
                    -sign * dy / length * offset, sign * dx / length * offset
                )
                room = engine.get_room(agent, coords=(candidate.x, candidate.y))
                if room is not None and room.room_id == self.destination_room:
                    self.location = candidate
                    return
            msg = f"Cannot locate destination side of door {self.door.door_id}."
            raise SimulationModeError(msg)
        candidate = self._midpoint_location(
            x_offset=self.buffer_distance, y_offset=self.buffer_distance
        )
        candidate_room = engine.get_room(agent, coords=(candidate.x, candidate.y))
        if candidate_room is None:
            msg = "Proposed door-buffer location does not correspond to a valid room."
            raise SimulationModeError(msg)

        if candidate_room.room_id == self.destination_room:
            self.location = candidate
        else:
            self.location = self._midpoint_location(
                x_offset=-self.buffer_distance, y_offset=-self.buffer_distance
            )


@dataclass
class TaskOccupyContent(Task):
    """An 'occupy content' task: find matching content in a room and sit on it."""

    task_type: TaskType = field(default=TaskType.OCCUPY_CONTENT, kw_only=True)
    content_type: int = -1
    room: Room | None = None
    preferred_content: Content | None = None
    content: Content | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        """Validate that a room is provided."""
        super().__post_init__()
        if self.room is None:
            msg = "TaskOccupyContent requires a room."
            raise SimulationModeError(msg)

    def prepare(self, agent: Agent) -> bool:
        """Resolve an available content instance and set the task location."""
        assert self.room is not None  # noqa: S101 - validated in __post_init__
        matching_content = [
            content
            for content in self.room.contents
            if content.content_type == self.content_type
        ]
        if not matching_content:
            msg = (
                f"No content of type {self.content_type} found in {self.room.name} "
                f"for 'occupy_content' task."
            )
            raise SimulationModeError(msg)

        agent_id = (agent.idx, agent.agent_type)
        candidates = [
            content for content in matching_content if content.is_available_to(agent_id)
        ]
        if not candidates:
            self.content = None
            self.location = None
            return False

        content = self.preferred_content
        if content is None or not any(content is candidate for candidate in candidates):
            content = candidates[0]
        self.content = content
        self.location = content.location
        return True

    def routing_room_id(self) -> int | None:
        """Return a required approach room, or resolve it from the location."""
        return None

    def target_reached(self, agent: Agent, engine: SpatialQuery) -> bool:
        """Check arrival using the spatial engine."""
        return self.location is not None and engine.is_target_reached(
            agent.location, self.location, agent.interaction_radius
        )

    def on_dispatch(self, agent: Agent) -> bool:
        """Reserve the selected content before starting travel."""
        if self.content is None:
            return False
        if self.content.try_reserve((agent.idx, agent.agent_type)):
            return True
        self.content = None
        self.location = None
        return False

    def on_suspended(
        self,
        agent: Agent,
        current_time: int,  # noqa: ARG002
        engine: SpatialQuery,  # noqa: ARG002
    ) -> None:
        """Release a content reservation while the task is suspended."""
        if self.content is not None:
            self.content.release_reservation((agent.idx, agent.agent_type))

    def on_completed(
        self, agent: Agent, current_time: int, engine: SpatialQuery
    ) -> None:
        """Occupy the content once the task finishes."""
        agent_id = (agent.idx, agent.agent_type)
        if (
            self.content is None
            or self.content.reserver_id != agent_id
            or not add_agent_occupancy(
                agent, self.content, current_time=current_time, engine=engine
            )
        ):
            msg = f"Agent {agent.idx} could not occupy its reserved content."
            raise SimulationModeError(msg)


@dataclass
class TaskWorkstation(Task):
    """A 'workstation' task: occupy a workstation in a room."""

    task_type: TaskType = field(default=TaskType.WORKSTATION, kw_only=True)
    workstation_location: Location | None = None

    def __post_init__(self) -> None:
        """Validate that a room is provided."""
        super().__post_init__()

    def prepare(self, agent: Agent) -> bool:  # noqa: ARG002
        """Set the task location to the workstation location."""
        self.location = self.workstation_location
        return True
