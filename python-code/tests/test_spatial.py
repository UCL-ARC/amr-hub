"""Test suite for space functions."""

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point

from amr_hub_abm.agent.agent import Agent
from amr_hub_abm.spatial.building import Building
from amr_hub_abm.spatial.engine import SpatialQuery
from amr_hub_abm.spatial.floor import Floor
from amr_hub_abm.spatial.location import Location
from amr_hub_abm.spatial.room import Room
from amr_hub_abm.spatial.wall import Wall
from amr_hub_abm.task.task import Task, TaskProgress, TaskType


@pytest.fixture
def rng_generator() -> np.random.Generator:
    """Fixture providing a random number generator."""
    return np.random.default_rng(seed=42)


def test_get_room(rng_generator: np.random.Generator) -> None:
    """Test identifying the room containing a given location via the engine."""
    # Room 1: x from 0 to 10
    walls1 = [
        Wall((0, 0), (10, 0)),
        Wall((10, 0), (10, 10)),
        Wall((10, 10), (0, 10)),
        Wall((0, 10), (0, 0)),
    ]
    room1 = Room(
        room_id=1,
        name="Room A",
        building="A",
        floor=1,
        walls=walls1,
        contents=[],
        doors=[],
        rng_generator=rng_generator,
    )

    # Room 2: x from 10 to 20
    walls2 = [
        Wall((10, 0), (20, 0)),
        Wall((20, 0), (20, 10)),
        Wall((20, 10), (10, 10)),
        Wall((10, 10), (10, 0)),
    ]
    room2 = Room(
        room_id=2,
        name="Room B",
        building="A",
        floor=1,
        walls=walls2,
        contents=[],
        doors=[],
        rng_generator=rng_generator,
    )

    # Build the strict, type-safe hierarchy
    floor1 = Floor(floor_number=1, rooms=[room1, room2])
    building1 = Building(name="A", floors=[floor1])

    # Initialize the engine with the strict hierarchy
    engine = SpatialQuery(space=[building1])

    # Test Agent 1 inside Room 1
    loc_in_room1 = Location(x=5.0, y=5.0, floor=1, building="A")
    agent1 = Agent(
        idx=1, location=loc_in_room1, heading_rad=0.0, rng_generator=rng_generator
    )

    assert engine.get_room(agent1) == room1

    # Test Agent 2 inside Room 2
    loc_in_room2 = Location(x=15.0, y=5.0, floor=1, building="A")
    agent2 = Agent(
        idx=2, location=loc_in_room2, heading_rad=0.0, rng_generator=rng_generator
    )

    assert engine.get_room(agent2) == room2


def test_check_if_location_reached() -> None:
    """Test checking if an agent has reached a target location."""
    loc1 = Location(x=0.0, y=0.0, floor=1, building="A")
    loc2 = Location(x=3.0, y=4.0, floor=1, building="A")
    loc3 = Location(x=0.0, y=0.0, floor=2, building="A")

    engine = SpatialQuery(space=[])

    assert engine.is_target_reached(loc1, loc2, radius=6.0) is True
    assert engine.is_target_reached(loc1, loc2, radius=4.0) is False
    assert engine.is_target_reached(loc1, loc3, radius=10.0) is False


def test_propose_new_coordinates(rng_generator: np.random.Generator) -> None:
    """Test proposing new coordinates based on heading and speed."""
    coords = (0.0, 0.0)
    heading_rad = 0.0
    movement_speed = 1.0
    stochasticity = 0.0

    engine = SpatialQuery(space=[])

    new_coords = engine.propose_new_coordinates(
        coords, heading_rad, movement_speed, stochasticity, rng_generator
    )
    assert np.isclose(new_coords[0], 1.0)
    assert np.isclose(new_coords[1], 0.0)


def test_estimate_time_to_reach_location(rng_generator: np.random.Generator) -> None:
    """Test estimating the time required to reach a target location."""
    current_loc = Location(x=0.0, y=0.0, floor=0, building="A")
    target_loc = Location(x=3.0, y=4.0, floor=0, building="A")

    # Create an agent to hold the speed and current location
    agent = Agent(
        idx=1,
        location=current_loc,
        heading_rad=0.0,
        rng_generator=rng_generator,
        movement_speed=2.0,
    )

    engine = SpatialQuery(space=[])

    assert engine.estimate_time_to_reach_location(agent, target_loc) == 2.5


@pytest.fixture
def l_shaped_room(rng_generator: np.random.Generator) -> Room:
    """Create an L-shaped room with 0.2 m thick walls and no doors."""
    vertices = [
        (0.0, 0.0),
        (4.0, 0.0),
        (4.0, 1.5),
        (1.5, 1.5),
        (1.5, 4.0),
        (0.0, 4.0),
    ]
    walls = [
        Wall(start, end)
        for start, end in zip(vertices, [*vertices[1:], vertices[0]], strict=True)
    ]
    return Room(
        room_id=1,
        name="L-shaped room",
        building="A",
        floor=1,
        contents=[],
        doors=[],
        walls=walls,
        rng_generator=rng_generator,
    )


def test_l_shaped_room_has_a_safe_route_around_the_corner(l_shaped_room: Room) -> None:
    """The direct path is blocked, but a clearance-safe route exists."""
    start = (0.75, 3.25)
    target = (3.25, 0.75)
    direct_path = LineString([start, target])
    example_route = LineString([start, (0.75, 0.75), target])
    assert l_shaped_room.walls is not None

    assert l_shaped_room.contains_point(start)
    assert l_shaped_room.contains_point(target)
    assert not l_shaped_room.region.covers(direct_path)
    assert any(direct_path.intersects(wall.polygon) for wall in l_shaped_room.walls)
    assert l_shaped_room.region.covers(example_route)
    assert all(
        example_route.distance(wall.polygon) >= 0.11 for wall in l_shaped_room.walls
    )


def test_l_shaped_room_triangulation_covers_only_the_room(l_shaped_room: Room) -> None:
    """Constrained triangles cover the concave polygon without filling its notch."""
    triangles = l_shaped_room.triangles

    assert len(triangles) > 1
    assert all(
        len(triangle.exterior.coords) == 4 and l_shaped_room.region.covers(triangle)
        for triangle in triangles
    )
    assert shapely.union_all(triangles).equals(l_shaped_room.region)
    assert sum(triangle.area for triangle in triangles) == pytest.approx(
        l_shaped_room.region.area
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="CPU movement does not yet navigate safely around a concave room (#271)",
)
def test_agent_navigates_l_shaped_room_without_crossing_walls(
    l_shaped_room: Room, rng_generator: np.random.Generator
) -> None:
    """Reach a task around a corner while every movement segment remains safe."""
    target = Location(x=3.25, y=0.75, floor=1, building="A")
    task = Task(
        time_needed=1, time_due=1, location=target, task_type=TaskType.GOTO_LOCATION
    )
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=3.25, floor=1, building="A"),
        heading_rad=0.0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
        movement_speed=0.1,
        stochasticity=0.0,
        tasks=[task],
    )
    floor = Floor(floor_number=1, rooms=[l_shaped_room])
    engine = SpatialQuery(space=[Building(name="A", floors=[floor])])
    assert l_shaped_room.walls is not None

    for current_time in range(200):
        before = (agent.location.x, agent.location.y)
        agent.perform_task(current_time=current_time, engine=engine)
        after = (agent.location.x, agent.location.y)
        segment = LineString([before, after]) if before != after else Point(before)

        assert l_shaped_room.region.covers(segment), (
            f"Movement at step {current_time} left the room: {before} -> {after}"
        )
        assert all(
            segment.distance(wall.polygon) >= agent.interaction_radius - 1e-9
            for wall in l_shaped_room.walls
        ), (
            f"Movement at step {current_time} violated wall clearance: "
            f"{before} -> {after}"
        )

        if task.progress == TaskProgress.COMPLETED:
            break

    assert task.progress == TaskProgress.COMPLETED
    assert engine.is_target_reached(agent.location, target, agent.interaction_radius)
