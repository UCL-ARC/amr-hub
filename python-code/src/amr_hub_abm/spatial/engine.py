"""
CPU spatial queries and movement for agents against the building hierarchy.

This module isolates the spatial lookup and movement logic.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import shapely
from shapely.geometry import LineString, Point

from amr_hub_abm.exceptions import SimulationModeError
from amr_hub_abm.spatial.navigation import NavigationMesh, segment_is_clear

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.random import Generator

    from amr_hub_abm.agent.agent import Agent
    from amr_hub_abm.spatial.building import Building
    from amr_hub_abm.spatial.door import Door
    from amr_hub_abm.spatial.location import Location
    from amr_hub_abm.spatial.room import Room

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DoorCrossingPlan:
    """Source and destination points for one selected door crossing."""

    approach: tuple[float, float]
    exit: tuple[float, float]


class SpatialQuery:
    """CPU-based spatial resolver and movement engine."""

    __slots__ = (
        "_floor_geometry",
        "_navigation_meshes",
        "_room_wall_indexes",
        "max_movement_attempts",
        "space",
    )

    def __init__(
        self,
        space: list[Building],
        max_movement_attempts: int = 5,
        *,
        navigation_radii: Iterable[float] = (),
    ) -> None:
        """Initialize the engine and prepare meshes for the supplied radii."""
        self.space = space
        self.max_movement_attempts = max_movement_attempts
        self._navigation_meshes: dict[tuple[int, float], NavigationMesh] = {}
        self._room_wall_indexes: dict[int, shapely.STRtree] = {}
        self._floor_geometry: dict[
            tuple[str, int], tuple[shapely.Geometry, shapely.STRtree]
        ] = {}
        radii = set(navigation_radii)
        if any(not math.isfinite(radius) or radius < 0 for radius in radii):
            msg = "Navigation radii must be finite and non-negative."
            raise SimulationModeError(msg)
        for building in space:
            for floor in building.floors:
                for room in floor.rooms:
                    if room.walls:
                        for radius in radii:
                            self._navigation_meshes[id(room), radius] = (
                                NavigationMesh.from_room(
                                    room, radius, wall_index=self._room_walls(room)
                                )
                            )

    def _room_walls(self, room: Room) -> shapely.STRtree:
        if not room.walls:
            msg = f"Room {room.name} has no walls defined."
            raise SimulationModeError(msg)
        key = id(room)
        if key not in self._room_wall_indexes:
            self._room_wall_indexes[key] = shapely.STRtree(
                [wall.polygon for wall in room.walls]
            )
        return self._room_wall_indexes[key]

    def _room_segment_is_clear(
        self,
        room: Room,
        start: tuple[float, float],
        end: tuple[float, float],
        clearance: float,
    ) -> bool:
        return segment_is_clear(
            room, start, end, clearance, wall_index=self._room_walls(room)
        )

    # ------------------------------------------------------------------------------
    def get_room(
        self,
        agent: Agent,
        coords: tuple[float, float] | None = None,
    ) -> Room | None:
        """Find the room containing the agent or specific coords."""
        if agent.location.building is None or agent.location.floor is None:
            return None

        # Determine coordinates to check
        check_coords = (
            coords if coords is not None else (agent.location.x, agent.location.y)
        )

        for building in self.space:
            if building.name != agent.location.building:
                continue
            for floor in building.floors:
                if floor.floor_number != agent.location.floor:
                    continue
                room = floor.find_room_by_location(check_coords)
                if room:
                    return room
                point = Point(check_coords)
                for candidate in floor.rooms:
                    if (
                        candidate.walls
                        and candidate.region.covers(point)
                        and any(door.line.covers(point) for door in candidate.doors)
                    ):
                        return candidate

        return None

    def validate_initial_position(self, agent: Agent) -> None:
        """Reject an initial position that cannot satisfy CPU movement checks."""
        position = (agent.location.x, agent.location.y)
        agent_label = f"{agent.agent_type.name} agent {agent.idx}"
        if self.get_room(agent) is None:
            msg = (
                f"{agent_label} initial position {position} is not in a room "
                f"on floor {agent.location.floor} in building "
                f"{agent.location.building}."
            )
            raise SimulationModeError(msg)
        regions, walls = self._movement_geometry(agent)
        if not self._floor_segment_is_clear(
            Point(position), regions, walls, agent.interaction_radius
        ):
            msg = (
                f"{agent_label} initial position {position} on floor "
                f"{agent.location.floor} in building {agent.location.building} "
                f"does not meet wall clearance {agent.interaction_radius}."
            )
            raise SimulationModeError(msg)

    def _movement_geometry(
        self, agent: Agent
    ) -> tuple[shapely.Geometry, shapely.STRtree]:
        building_name, floor_number = agent.location.building, agent.location.floor
        if building_name is None or floor_number is None:
            msg = f"Agent {agent.idx} has no spatial building or floor."
            raise SimulationModeError(msg)
        key = (building_name, floor_number)
        if key not in self._floor_geometry:
            floor = next(
                (
                    floor
                    for building in self.space
                    if building.name == building_name
                    for floor in building.floors
                    if floor.floor_number == floor_number
                ),
                None,
            )
            if floor is None:
                msg = f"Cannot find floor {floor_number} in building {building_name}."
                raise SimulationModeError(msg)
            rooms = [room for room in floor.rooms if room.walls]
            if not rooms:
                msg = f"Floor {floor_number} in building {building_name} has no walls."
                raise SimulationModeError(msg)
            regions = shapely.union_all([room.region for room in rooms])
            walls = shapely.STRtree(
                [wall.polygon for room in rooms for wall in room.walls or []]
            )
            self._floor_geometry[key] = (regions, walls)
        return self._floor_geometry[key]

    @staticmethod
    def _floor_segment_is_clear(
        segment: shapely.Geometry,
        regions: shapely.Geometry,
        walls: shapely.STRtree,
        clearance: float,
    ) -> bool:
        if not regions.covers(segment):
            return False
        nearby = walls.query(segment, predicate="dwithin", distance=max(0, clearance))
        return all(
            not segment.intersects(walls.geometries[index])
            and segment.distance(walls.geometries[index]) >= clearance - 1e-9
            for index in nearby
        )

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    def is_target_reached(
        self,
        location: Location,
        target: Location,
        radius: float,
    ) -> bool:
        """Check whether *location* is within *radius* of *target*."""
        if location.building != target.building:
            return False
        if location.floor != target.floor:
            return False
        return location.distance_to(target) <= radius

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    def estimate_time_to_reach_location(
        self, agent: Agent, target_location: Location
    ) -> float:
        """Estimate the time required to reach a target location."""
        return agent.location.distance_to(target_location) / agent.movement_speed

    def move_to_location(self, agent: Agent, new_location: Location) -> None:
        """Move the agent to a new location."""
        agent.location = new_location

    def head_to_point(self, agent: Agent, point: tuple[float, float]) -> None:
        """Head directly to a clear target, or via a safe intra-room waypoint."""
        agent.navigation_waypoint = None
        agent.navigation_allow_room_crossing = False
        self._head_to_point(
            agent, point, self.get_room(agent), self.get_room(agent, coords=point)
        )

    def _head_to_point(
        self,
        agent: Agent,
        point: tuple[float, float],
        room: Room | None,
        target_room: Room | None,
    ) -> None:
        agent.navigation_waypoint = None
        agent.navigation_allow_room_crossing = False
        start = (agent.location.x, agent.location.y)
        if room is not None and target_room is not None and room is target_room:
            if not self._room_segment_is_clear(
                room, start, point, agent.interaction_radius
            ):
                distance = math.dist(start, point)
                if 0 < agent.interaction_radius < distance and not (
                    self._room_segment_is_clear(
                        room, point, point, agent.interaction_radius
                    )
                ):
                    fraction = agent.interaction_radius * (1 - 1e-9) / distance
                    approach = (
                        point[0] + (start[0] - point[0]) * fraction,
                        point[1] + (start[1] - point[1]) * fraction,
                    )
                    if self._room_segment_is_clear(
                        room, start, approach, agent.interaction_radius
                    ):
                        point = approach
                if not self._room_segment_is_clear(
                    room, start, point, agent.interaction_radius
                ):
                    key = (id(room), agent.interaction_radius)
                    if key not in self._navigation_meshes:
                        msg = (
                            f"No navigation mesh prepared for room {room.name} at "
                            f"clearance {agent.interaction_radius}. Supply the agent's "
                            "radius when constructing SpatialQuery."
                        )
                        raise SimulationModeError(msg)
                    mesh = self._navigation_meshes[key]
                    if self._room_segment_is_clear(
                        room, point, point, agent.interaction_radius
                    ):
                        point = mesh.next_waypoint(
                            room, start, point, agent.interaction_radius
                        )
                    else:
                        point = mesh.next_approach_waypoint(
                            room, start, point, agent.interaction_radius
                        )
                agent.navigation_waypoint = point
            elif room.triangles or math.dist(start, point) <= agent.movement_speed:
                agent.navigation_waypoint = point
        delta_x = point[0] - start[0]
        delta_y = point[1] - start[1]
        agent.heading_rad = math.atan2(delta_y, delta_x) % (2 * math.pi)

    def _room_route_exists(
        self,
        room: Room,
        start: tuple[float, float],
        target: tuple[float, float],
        clearance: float,
        geometry: tuple[shapely.Geometry, shapely.STRtree],
    ) -> bool | None:
        regions, walls = geometry
        if self._room_segment_is_clear(room, start, target, clearance):
            segment = Point(start) if start == target else LineString([start, target])
            return self._floor_segment_is_clear(segment, regions, walls, clearance)
        key = (id(room), clearance)
        if key not in self._navigation_meshes:
            return None
        path = self._navigation_meshes[key].find_route(room, start, target, clearance)
        return path is not None and all(
            self._floor_segment_is_clear(
                LineString([before, after]), regions, walls, clearance
            )
            for before, after in pairwise(path)
        )

    def _find_door_crossing(
        self,
        agent: Agent,
        door: Door,
        room: Room,
        destination: Room,
        target: tuple[float, float],
    ) -> DoorCrossingPlan:
        if door.start is None or door.end is None:
            msg = f"Door {door.door_id} has no spatial endpoints."
            raise SimulationModeError(msg)
        start = (agent.location.x, agent.location.y)
        clearance = agent.interaction_radius
        regions, walls = self._movement_geometry(agent)
        dx = door.end[0] - door.start[0]
        dy = door.end[1] - door.start[1]
        missing_mesh = False
        for fraction in (0.5, 0.375, 0.625, 0.25, 0.75, 0.125, 0.875):
            shift_x, shift_y = (fraction - 0.5) * dx, (fraction - 0.5) * dy
            approach = (
                door.start[0] + door.end[0] - target[0] + shift_x,
                door.start[1] + door.end[1] - target[1] + shift_y,
            )
            exit_point = (target[0] + shift_x, target[1] + shift_y)
            if (
                self.get_room(agent, coords=approach) is not room
                or self.get_room(agent, coords=exit_point) is not destination
                or not self._floor_segment_is_clear(
                    LineString([approach, exit_point]), regions, walls, clearance
                )
                or not self._room_segment_is_clear(room, approach, approach, clearance)
                or not self._room_segment_is_clear(
                    destination, exit_point, target, clearance
                )
                or not self._floor_segment_is_clear(
                    LineString([exit_point, target]), regions, walls, clearance
                )
            ):
                continue
            reachable = self._room_route_exists(
                room, start, approach, clearance, (regions, walls)
            )
            if reachable:
                return DoorCrossingPlan(approach, exit_point)
            if reachable is None:
                missing_mesh = True
        if missing_mesh:
            msg = (
                f"No navigation mesh prepared for room {room.name} at clearance "
                f"{clearance}. Supply the agent's radius when constructing "
                "SpatialQuery."
            )
            raise SimulationModeError(msg)
        msg = f"No clearance-safe approach to door {door.door_id}."
        raise SimulationModeError(msg)

    def head_to_door(
        self,
        agent: Agent,
        door: Door,
        target: tuple[float, float],
        plan: DoorCrossingPlan | None = None,
    ) -> DoorCrossingPlan | None:
        """Steer towards a door, retaining a selected alternative crossing."""
        room = self.get_room(agent)
        destination = self.get_room(agent, coords=target)
        if plan is not None and room is destination and destination is not None:
            start = (agent.location.x, agent.location.y)
            segment = Point(start) if start == target else LineString([start, target])
            regions, walls = self._movement_geometry(agent)
            if not self._floor_segment_is_clear(
                segment, regions, walls, agent.interaction_radius
            ):
                self._head_to_point(
                    agent, plan.exit, room, self.get_room(agent, coords=plan.exit)
                )
                return plan
        if (
            room is not None
            and destination is not None
            and room is not destination
            and room.room_id in door.connecting_rooms
            and destination.room_id in door.connecting_rooms
        ):
            start = (agent.location.x, agent.location.y)
            segment = Point(start) if start == target else LineString([start, target])
            regions, walls = self._movement_geometry(agent)
            if plan is None and self._floor_segment_is_clear(
                segment, regions, walls, agent.interaction_radius
            ):
                self._head_to_point(agent, target, room, destination)
                agent.navigation_waypoint = target
                agent.navigation_allow_room_crossing = True
                return None
            if plan is None:
                plan = self._find_door_crossing(agent, door, room, destination, target)
            crossing = LineString([start, plan.exit])
            if door.line.intersects(crossing) and self._floor_segment_is_clear(
                crossing, regions, walls, agent.interaction_radius
            ):
                self._head_to_point(
                    agent, plan.exit, room, self.get_room(agent, coords=plan.exit)
                )
                agent.navigation_waypoint = plan.exit
                agent.navigation_allow_room_crossing = True
            else:
                if math.dist(start, plan.approach) <= 1e-8:
                    msg = f"No clearance-safe crossing through door {door.door_id}."
                    raise SimulationModeError(msg)
                self._head_to_point(
                    agent,
                    plan.approach,
                    room,
                    self.get_room(agent, coords=plan.approach),
                )
            return plan
        self._head_to_point(agent, target, room, destination)
        return None

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    @staticmethod
    def propose_new_coordinates(
        coordinates: tuple[float, float],
        heading_rad: float,
        movement_speed: float,
        stochasticity: float,
        rng_generator: Generator,
    ) -> tuple[float, float]:
        """Propose a new location for agent movement."""
        stochastic_heading_rad = heading_rad + rng_generator.normal(
            0, math.radians(stochasticity)
        )
        delta_x = movement_speed * math.cos(stochastic_heading_rad)
        delta_y = movement_speed * math.sin(stochastic_heading_rad)

        delta_x = (1 + rng_generator.normal(0, stochasticity)) * delta_x
        delta_y = (1 + rng_generator.normal(0, stochasticity)) * delta_y

        return coordinates[0] + delta_x, coordinates[1] + delta_y

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    def try_move_one_step(
        self,
        agent: Agent,
        max_attempts: int | None = None,
    ) -> tuple[float, float]:
        """Return valid coordinates for a single movement step."""
        attempts = (
            max_attempts if max_attempts is not None else self.max_movement_attempts
        )
        start = (agent.location.x, agent.location.y)
        waypoint = agent.navigation_waypoint
        speed = agent.movement_speed
        waypoint_distance = None
        if waypoint is not None:
            waypoint_distance = math.dist(start, waypoint)
            speed = min(speed, waypoint_distance)
        needs_room_check = (
            waypoint is not None and not agent.navigation_allow_room_crossing
        )
        current_room = self.get_room(agent) if needs_room_check else None
        if needs_room_check and current_room is None:
            msg = f"Agent {agent.idx} is outside its navigation room."
            raise SimulationModeError(msg)
        regions, walls = self._movement_geometry(agent)
        for _attempt in range(1, attempts + 1):
            new_x, new_y = self.propose_new_coordinates(
                start,
                agent.heading_rad,
                speed,
                agent.stochasticity,
                agent.rng_generator,
            )
            if (
                waypoint is not None
                and agent.stochasticity == 0
                and speed == waypoint_distance
            ):
                new_x, new_y = waypoint
            elif waypoint_distance is not None:
                delta_x = new_x - start[0]
                delta_y = new_y - start[1]
                proposed_distance = math.hypot(delta_x, delta_y)
                if proposed_distance > waypoint_distance:
                    scale = waypoint_distance / proposed_distance
                    new_x = start[0] + delta_x * scale
                    new_y = start[1] + delta_y * scale
            if current_room is not None and not self._room_segment_is_clear(
                current_room, start, (new_x, new_y), agent.interaction_radius
            ):
                continue
            end = (new_x, new_y)
            segment = Point(start) if start == end else LineString([start, end])
            if self.get_room(agent, coords=end) is None:
                continue
            if not self._floor_segment_is_clear(
                segment, regions, walls, agent.interaction_radius
            ):
                continue
            return new_x, new_y

        logger.warning(
            "Agent %s could not find a safe step after %s attempts.",
            agent.idx,
            attempts,
        )
        return start

    # ------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------
    def move_one_step(self, agent: Agent) -> None:
        """Move the agent one step in the direction of its heading."""
        new_x, new_y = self.try_move_one_step(agent)
        agent.navigation_waypoint = None
        agent.navigation_allow_room_crossing = False
        self.move_to_location(agent, replace(agent.location, x=new_x, y=new_y))

    def step_physics(self, agents: list[Any]) -> None:
        """Advance all agents by one step using the CPU engine."""
        for agent in agents:
            # Replicate the kinematic movement step
            self.move_one_step(agent)

    # ------------------------------------------------------------------------------
