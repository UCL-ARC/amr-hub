"""Test suite for space functions."""

import math
from itertools import combinations, pairwise

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point

from amr_hub_abm.agent.agent import Agent
from amr_hub_abm.exceptions import SimulationModeError
from amr_hub_abm.spatial.building import Building
from amr_hub_abm.spatial.door import Door
from amr_hub_abm.spatial.engine import DoorCrossingPlan, SpatialQuery
from amr_hub_abm.spatial.floor import Floor
from amr_hub_abm.spatial.location import Location
from amr_hub_abm.spatial.navigation import NavigationMesh, segment_is_clear
from amr_hub_abm.spatial.room import Room
from amr_hub_abm.spatial.wall import Wall
from amr_hub_abm.task.task import Task, TaskDoorAccess, TaskProgress, TaskType


@pytest.fixture
def rng_generator() -> np.random.Generator:
    """Fixture providing a random number generator."""
    return np.random.default_rng(seed=42)


def two_room_engine(
    rng_generator: np.random.Generator, *, doorway: bool, destination_right: float = 4.0
) -> SpatialQuery:
    """Construct two adjacent synthetic rooms with a wall or a doorway."""
    door = Door(
        door_id=1,
        connecting_rooms=(1, 2),
        start=(2.0, 0.5),
        end=(2.0, 1.5),
        is_open=True,
        access_control=(True, True),
    )
    rooms = []
    for room_id, left, right in ((1, 0.0, 2.0), (2, 2.0, destination_right)):
        walls = [
            Wall((left, 0), (right, 0)),
            Wall((left, 2), (right, 2)),
            Wall(
                (left if room_id == 1 else right, 0),
                (left if room_id == 1 else right, 2),
            ),
        ]
        if doorway:
            walls.extend([Wall((2, 0), (2, 0.5)), Wall((2, 1.5), (2, 2))])
        else:
            walls.append(Wall((2, 0), (2, 2)))
        rooms.append(
            Room(
                room_id=room_id,
                name=f"Room {room_id}",
                building="A",
                floor=1,
                contents=[],
                doors=[door] if doorway else [],
                walls=walls,
                rng_generator=rng_generator,
            )
        )
    return SpatialQuery(
        [Building(name="A", floors=[Floor(floor_number=1, rooms=rooms)])]
    )


@pytest.mark.parametrize(
    ("start_x", "speed", "radius"),
    [(1.5, 1.0, 0.01), (1.5, 1.0, 0.0), (1.85, 0.2, 0.01), (1.7, 0.1, 0.15)],
)
def test_solid_wall_crossing_is_rejected(
    rng_generator: np.random.Generator,
    caplog: pytest.LogCaptureFixture,
    start_x: float,
    speed: float,
    radius: float,
) -> None:
    """Reject crossings, wall intersections, and clearance violations."""
    engine = two_room_engine(rng_generator, doorway=False)
    start = Location(x=start_x, y=1.0, floor=1, building="A")
    agent = Agent(
        idx=1,
        location=start,
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=speed,
        interaction_radius=radius,
        stochasticity=0,
    )

    engine.move_one_step(agent)
    assert agent.location == start
    assert "could not find a safe step after 5 attempts" in caplog.text


def test_retry_accepts_safe_step_after_wall_crossing(
    rng_generator: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected proposal does not prevent a subsequent safe step."""
    engine = two_room_engine(rng_generator, doorway=False)
    agent = Agent(
        idx=1,
        location=Location(x=1.5, y=1.0, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.01,
    )
    proposals = iter([(2.5, 1.0), (1.6, 1.0)])
    monkeypatch.setattr(
        SpatialQuery, "propose_new_coordinates", lambda *_args: next(proposals)
    )
    engine.move_one_step(agent)
    assert agent.location.x == pytest.approx(1.6)


def test_step_outside_floor_is_rejected(
    rng_generator: np.random.Generator, caplog: pytest.LogCaptureFixture
) -> None:
    """A proposal ending outside all rooms cannot move the agent off the floor."""
    engine = two_room_engine(rng_generator, doorway=False)
    start = Location(x=1.5, y=1, floor=1, building="A")
    agent = Agent(
        idx=1,
        location=start,
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=4,
        stochasticity=0,
    )
    engine.move_one_step(agent)
    assert agent.location == start
    assert "could not find a safe step" in caplog.text


@pytest.mark.parametrize(
    ("building", "floor", "error"),
    [
        (None, 1, "no spatial building or floor"),
        ("A", 2, "Cannot find floor 2"),
        ("B", 1, "has no walls"),
    ],
)
def test_movement_reports_missing_spatial_geometry(
    rng_generator: np.random.Generator,
    building: str | None,
    floor: int,
    error: str,
) -> None:
    """Movement fails explicitly if the agent has no usable floor geometry."""
    space = two_room_engine(rng_generator, doorway=False).space
    space.append(Building(name="B", floors=[Floor(floor_number=1, rooms=[])]))
    engine = SpatialQuery(space)
    agent = Agent(
        idx=1,
        location=Location(x=1, y=1, floor=floor, building=building),
        heading_rad=0,
        rng_generator=rng_generator,
    )

    with pytest.raises(SimulationModeError, match=error):
        engine.move_one_step(agent)


@pytest.mark.parametrize(
    ("start", "end", "clearance"),
    [
        ((0.2, 0.9), (0.2, 1.1), 0.1),
        ((0.2, 0.9), (0.2, 1.1), 0.100000002),
        ((0.1, 0.9), (0.1, 1.1), 0.0),
        ((0.5, 1.0), (0.5, 1.0), 0.0),
        ((1.5, 1.0), (2.5, 1.0), 0.01),
        ((0.5, 1.0), (1.5, 1.0), 0.01),
    ],
)
def test_indexed_room_clearance_matches_uncached_checks(
    rng_generator: np.random.Generator,
    start: tuple[float, float],
    end: tuple[float, float],
    clearance: float,
) -> None:
    """Indexed checks preserve wall contact, clearance, and room boundaries."""
    room = two_room_engine(rng_generator, doorway=False).space[0].floors[0].rooms[0]
    assert room.walls is not None
    index = shapely.STRtree([wall.polygon for wall in room.walls])
    assert segment_is_clear(
        room, start, end, clearance, wall_index=index
    ) == segment_is_clear(room, start, end, clearance)


def test_target_near_wall_can_be_reached_within_interaction_radius(
    rng_generator: np.random.Generator,
) -> None:
    """A safe approach need not reach a target inside wall clearance."""
    engine = two_room_engine(rng_generator, doorway=False)
    target = Location(x=0.15, y=1, floor=1, building="A")
    task = Task(time_needed=1, time_due=1, location=target)
    agent = Agent(
        idx=1,
        location=Location(x=0.5, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.05,
        interaction_radius=0.11,
        stochasticity=0,
        tasks=[task],
    )
    for current_time in range(20):
        agent.perform_task(current_time, engine)
        if task.progress == TaskProgress.COMPLETED:
            break
    assert task.progress == TaskProgress.COMPLETED
    assert engine.is_target_reached(agent.location, target, agent.interaction_radius)


def test_door_steering_reuses_room_lookups(
    rng_generator: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse door steering lookups without retaining them across movement."""
    engine = two_room_engine(rng_generator, doorway=True)
    agent = Agent(
        idx=1,
        location=Location(x=1.8, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.3,
        stochasticity=0,
        interaction_radius=0.01,
    )
    door = engine.space[0].floors[0].rooms[0].doors[0]
    get_room = SpatialQuery.get_room
    calls = 0

    def count_lookups(
        spatial: SpatialQuery, agent: Agent, coords: tuple[float, float] | None = None
    ) -> Room | None:
        nonlocal calls
        calls += 1
        return get_room(spatial, agent, coords)

    monkeypatch.setattr(SpatialQuery, "get_room", count_lookups)
    engine.head_to_door(agent, door, (2.05, 1))
    assert calls == 2
    engine.move_one_step(agent)
    assert agent.location.x == pytest.approx(2.05)
    calls = 0
    engine.head_to_door(agent, door, (2.5, 1))
    assert calls == 2
    assert agent.heading_rad == pytest.approx(0)


@pytest.mark.parametrize("speed", [0.5, 1.0])
def test_open_door_remains_traversable(
    rng_generator: np.random.Generator, speed: float
) -> None:
    """Allow a safe doorway crossing, including a step ending on the boundary."""
    engine = two_room_engine(rng_generator, doorway=True)
    agent = Agent(
        idx=1,
        location=Location(x=1.5, y=1.0, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=speed,
        interaction_radius=0.01,
        stochasticity=0,
    )

    for _ in range(round(1 / speed)):
        engine.move_one_step(agent)
        assert engine.get_room(agent) is not None
    assert agent.location.x == pytest.approx(2.5)


def test_door_task_crosses_into_narrow_destination(
    rng_generator: np.random.Generator,
) -> None:
    """A long step must not overshoot a clear crossing into a narrow room."""
    engine = two_room_engine(rng_generator, doorway=True, destination_right=2.3)
    door = engine.space[0].floors[0].rooms[0].doors[0]
    task = TaskDoorAccess(
        time_needed=2,
        time_due=1,
        door=door,
        building="A",
        floor=1,
        destination_room=2,
        inferred=True,
    )
    agent = Agent(
        idx=1,
        location=Location(x=1.8, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.6,
        stochasticity=0,
        interaction_radius=0.01,
    )
    for current_time in range(10):
        before = (agent.location.x, agent.location.y)
        task.update_progress(current_time, agent, engine)
        after = (agent.location.x, agent.location.y)
        segment = Point(before) if before == after else LineString([before, after])
        assert all(
            not segment.intersects(wall.polygon)
            and segment.distance(wall.polygon) >= agent.interaction_radius - 1e-9
            for room in engine.space[0].floors[0].rooms
            for wall in room.walls or []
        )
        if task.progress == TaskProgress.COMPLETED:
            break
    assert task.progress == TaskProgress.COMPLETED
    assert agent.location.x == pytest.approx(2.05)
    destination = engine.get_room(agent)
    assert destination is not None
    assert destination.room_id == 2
    assert task.time_started is not None
    assert task.time_completed is not None
    assert task.time_completed - task.time_started == task.time_needed


@pytest.mark.parametrize(
    ("proposal", "expected"),
    [
        ((1.15, 1.3), (0.95, 1.15)),
        ((0.85, 1.05), (0.85, 1.05)),
    ],
)
def test_stochastic_step_is_bounded_by_waypoint(
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
    proposal: tuple[float, float],
    expected: tuple[float, float],
) -> None:
    """Bound oversized proposals while preserving direction and shorter steps."""
    engine = two_room_engine(rng_generator, doorway=False)
    start = (0.75, 1.0)
    target = (1.0, 1.0)
    agent = Agent(
        idx=1,
        location=Location(x=start[0], y=start[1], floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.5,
        stochasticity=0.5,
        interaction_radius=0.01,
    )
    engine.head_to_point(agent, target)
    monkeypatch.setattr(
        SpatialQuery, "propose_new_coordinates", lambda *_args: proposal
    )
    engine.move_one_step(agent)
    actual = (agent.location.x, agent.location.y)
    assert actual == pytest.approx(expected)
    assert math.dist(start, actual) <= math.dist(start, target) + 1e-9


def test_stochastic_door_crossing_is_bounded_by_target(
    rng_generator: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A random doorway step is bounded without confining it to the source room."""
    engine = two_room_engine(rng_generator, doorway=True)
    start = (1.8, 1.0)
    target = (2.05, 1.0)
    agent = Agent(
        idx=1,
        location=Location(x=start[0], y=start[1], floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.6,
        stochasticity=0.5,
        interaction_radius=0.01,
    )
    door = engine.space[0].floors[0].rooms[0].doors[0]
    engine.head_to_door(agent, door, target)
    monkeypatch.setattr(
        SpatialQuery, "propose_new_coordinates", lambda *_args: (2.6, 1.3)
    )
    engine.move_one_step(agent)
    actual = (agent.location.x, agent.location.y)
    assert math.dist(start, actual) == pytest.approx(math.dist(start, target))
    assert (actual[1] - start[1]) / (actual[0] - start[0]) == pytest.approx(0.3 / 0.8)
    destination = engine.get_room(agent)
    assert destination is not None
    assert destination.room_id == 2


def test_stochastic_door_crossing_still_rejects_wall_collision(
    rng_generator: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bounded crossing proposal must still clear floor-wide walls."""
    engine = two_room_engine(rng_generator, doorway=True)
    start = Location(x=1.8, y=0.65, floor=1, building="A")
    agent = Agent(
        idx=1,
        location=start,
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.6,
        stochasticity=0.5,
        interaction_radius=0.01,
    )
    door = engine.space[0].floors[0].rooms[0].doors[0]
    engine.head_to_door(agent, door, (2.05, 1.0))
    monkeypatch.setattr(
        SpatialQuery, "propose_new_coordinates", lambda *_args: (2.4, 0.4)
    )
    engine.move_one_step(agent)
    assert agent.location == start


def test_door_crossing_permission_does_not_leak_to_next_waypoint(
    rng_generator: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ordinary waypoint after crossing remains confined to its room."""
    engine = two_room_engine(rng_generator, doorway=True)
    agent = Agent(
        idx=1,
        location=Location(x=1.8, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.6,
        stochasticity=0,
        interaction_radius=0.01,
    )
    door = engine.space[0].floors[0].rooms[0].doors[0]
    engine.head_to_door(agent, door, (2.05, 1))
    engine.move_one_step(agent)
    assert agent.location.x == pytest.approx(2.05)

    start = agent.location
    agent.stochasticity = 0.5
    engine.head_to_point(agent, (2.5, 1))
    monkeypatch.setattr(
        SpatialQuery, "propose_new_coordinates", lambda *_args: (1.6, 1)
    )
    engine.move_one_step(agent)
    assert agent.location == start


def test_bounded_stochastic_step_still_rejects_wall_crossing(
    rng_generator: np.random.Generator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Limiting a proposal does not bypass complete-segment wall checks."""
    engine = two_room_engine(rng_generator, doorway=False)
    start = Location(x=1.5, y=1, floor=1, building="A")
    agent = Agent(
        idx=1,
        location=start,
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=1,
        stochasticity=0.5,
        interaction_radius=0.01,
    )
    agent.navigation_waypoint = (0.7, 1)
    monkeypatch.setattr(
        SpatialQuery, "propose_new_coordinates", lambda *_args: (3.0, 1.0)
    )
    engine.move_one_step(agent)
    assert agent.location == start


def test_door_too_narrow_for_clearance_reports_error(
    rng_generator: np.random.Generator,
) -> None:
    """An impassable opening must not cause an endless approach loop."""
    engine = two_room_engine(rng_generator, doorway=True)
    agent = Agent(
        idx=1,
        location=Location(x=1.5, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.41,
    )
    door = engine.space[0].floors[0].rooms[0].doors[0]
    with pytest.raises(SimulationModeError, match="No clearance-safe approach"):
        engine.head_to_door(agent, door, (2.05, 1))


@pytest.mark.parametrize("stochasticity", [0.0, 0.05])
@pytest.mark.parametrize("enclosed_midpoint", [False, True])
def test_door_crossing_uses_alternative_when_midpoint_is_obstructed(
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
    stochasticity: float,
    *,
    enclosed_midpoint: bool,
) -> None:
    """Reach the original door target using a safe off-centre crossing."""
    initial_engine = two_room_engine(rng_generator, doorway=True)
    space = initial_engine.space
    source, destination = space[0].floors[0].rooms
    assert source.walls is not None
    if enclosed_midpoint:
        source.walls.extend(
            [
                Wall((1.5, 0.9), (1.5, 1.1), thickness=0.04),
                Wall((1.5, 0.9), (2.0, 0.9), thickness=0.04),
                Wall((1.5, 1.1), (2.0, 1.1), thickness=0.04),
            ]
        )
    else:
        source.walls.append(Wall((1.9, 0.92), (1.9, 1.08), thickness=0.04))
    engine = SpatialQuery(space, navigation_radii=[0.05])
    door = source.doors[0]
    agent = Agent(
        idx=1,
        location=Location(x=1.0, y=1.0, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.05,
        stochasticity=stochasticity,
        interaction_radius=0.05,
    )
    task = TaskDoorAccess(
        time_needed=2,
        time_due=100,
        door=door,
        building="A",
        floor=1,
        destination_room=destination.room_id,
        inferred=True,
        fixed_speed=True,
    )

    def fail_if_triangulated(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Door navigation must use the precomputed meshes.")

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", fail_if_triangulated)
    find_crossing = SpatialQuery._find_door_crossing  # noqa: SLF001
    searches = 0

    def count_searches(  # noqa: PLR0913
        engine: SpatialQuery,
        agent: Agent,
        door: Door,
        source: Room,
        destination: Room,
        target: tuple[float, float],
    ) -> DoorCrossingPlan:
        nonlocal searches
        searches += 1
        return find_crossing(engine, agent, door, source, destination, target)

    monkeypatch.setattr(SpatialQuery, "_find_door_crossing", count_searches)
    walls = [
        wall.polygon for room in (source, destination) for wall in room.walls or []
    ]
    regions = shapely.union_all([source.region, destination.region])
    crossed = False
    for current_time in range(250):
        before = (agent.location.x, agent.location.y)
        before_room = engine.get_room(agent)
        task.update_progress(current_time, agent, engine)
        after = (agent.location.x, agent.location.y)
        segment = Point(before) if before == after else LineString([before, after])
        assert regions.covers(segment)
        assert all(
            not segment.intersects(wall) and segment.distance(wall) >= 0.05 - 1e-9
            for wall in walls
        )
        if before_room is source and engine.get_room(agent) is destination:
            crossing = segment.intersection(door.line)
            assert not crossing.is_empty
            assert crossing.distance(Point(2.0, 1.0)) > 0.1
            crossed = True
        if task.progress == TaskProgress.COMPLETED:
            break

    assert task.progress == TaskProgress.COMPLETED
    assert task.time_started is not None
    assert task.time_completed is not None
    assert task.time_completed - task.time_started == 2
    assert searches == 1
    assert crossed
    assert engine.get_room(agent) is destination
    assert task.location is not None
    assert engine.is_target_reached(agent.location, task.location, 0.05)


def test_door_alternative_direct_route_does_not_require_mesh(
    rng_generator: np.random.Generator,
) -> None:
    """Keep trying candidates when an earlier approach needs an unprepared mesh."""
    initial_engine = two_room_engine(rng_generator, doorway=True)
    space = initial_engine.space
    source = space[0].floors[0].rooms[0]
    assert source.walls is not None
    source.walls.extend(
        [
            Wall((1.5, 0.9), (1.5, 1.1), thickness=0.04),
            Wall((1.5, 0.9), (2.0, 0.9), thickness=0.04),
            Wall((1.5, 1.1), (2.0, 1.1), thickness=0.04),
        ]
    )
    engine = SpatialQuery(space)
    agent = Agent(
        idx=1,
        location=Location(x=1.0, y=0.6, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.05,
    )
    plan = engine.head_to_door(agent, source.doors[0], (2.1, 1.0))
    assert plan is not None
    assert plan.approach[1] == pytest.approx(0.75)


@pytest.mark.parametrize("prepare_mesh", [False, True])
def test_door_approach_reports_missing_or_disconnected_mesh(
    rng_generator: np.random.Generator, *, prepare_mesh: bool
) -> None:
    """Distinguish unprepared routing from a genuinely unreachable door."""
    space = two_room_engine(rng_generator, doorway=True).space
    source = space[0].floors[0].rooms[0]
    assert source.walls is not None
    source.walls.append(Wall((1.5, 0), (1.5, 2), thickness=0.04))
    engine = SpatialQuery(space, navigation_radii=[0.05] if prepare_mesh else [])
    agent = Agent(
        idx=1,
        location=Location(x=1, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.05,
    )
    error = "No clearance-safe approach" if prepare_mesh else "No navigation mesh"
    with pytest.raises(SimulationModeError, match=error):
        engine.head_to_door(agent, source.doors[0], (2.1, 1))


def test_blocked_door_without_endpoints_reports_error(
    rng_generator: np.random.Generator,
) -> None:
    """A named-only door cannot be used to calculate a blocked crossing."""
    engine = two_room_engine(rng_generator, doorway=False)
    agent = Agent(
        idx=1,
        location=Location(x=1, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.05,
    )
    door = Door(
        door_id=3,
        name="non-spatial",
        connecting_rooms=(1, 2),
        is_open=True,
        access_control=(True, True),
    )
    with pytest.raises(SimulationModeError, match="has no spatial endpoints"):
        engine.head_to_door(agent, door, (2.1, 1))


def test_blocked_retained_door_crossing_fails_at_approach(
    rng_generator: np.random.Generator,
) -> None:
    """Do not repeatedly steer to an approach whose crossing is unsafe."""
    engine = two_room_engine(rng_generator, doorway=False)
    agent = Agent(
        idx=1,
        location=Location(x=1.8, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.01,
    )
    door = Door(
        door_id=3,
        connecting_rooms=(1, 2),
        start=(2, 0.5),
        end=(2, 1.5),
        is_open=True,
        access_control=(True, True),
    )
    plan = DoorCrossingPlan(approach=(1.8, 1), exit=(2.2, 1))
    with pytest.raises(SimulationModeError, match="No clearance-safe crossing"):
        engine.head_to_door(agent, door, (2.2, 1), plan)


def test_door_approach_checks_walls_from_other_rooms(
    rng_generator: np.random.Generator,
) -> None:
    """Reject an approach blocked by a floor wall outside the source wall list."""
    initial_engine = two_room_engine(rng_generator, doorway=True)
    space = initial_engine.space
    source, destination = space[0].floors[0].rooms
    assert destination.walls is not None
    other_wall = Wall((1.45, 0.98), (1.45, 1.02), thickness=0.04)
    destination.walls.append(other_wall)
    engine = SpatialQuery(space)
    start = (1.0, 1.0)
    agent = Agent(
        idx=1,
        location=Location(x=start[0], y=start[1], floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.05,
    )
    plan = engine.head_to_door(agent, source.doors[0], (2.1, 1.0))
    assert plan is not None
    approach = LineString([start, plan.approach])
    assert approach.distance(other_wall.polygon) >= 0.05 - 1e-9
    assert plan.approach[1] != pytest.approx(1.0)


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


@pytest.mark.parametrize("movement_speed", [0.1, 1.0])
@pytest.mark.parametrize("stochasticity", [0.0, 0.05])
def test_agent_navigates_l_shaped_room_without_crossing_walls(
    l_shaped_room: Room,
    rng_generator: np.random.Generator,
    stochasticity: float,
    movement_speed: float,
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
        movement_speed=movement_speed,
        stochasticity=stochasticity,
        tasks=[task],
    )
    floor = Floor(floor_number=1, rooms=[l_shaped_room])
    engine = SpatialQuery(
        space=[Building(name="A", floors=[floor])],
        navigation_radii=[agent.interaction_radius],
    )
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


@pytest.mark.parametrize("point", [(0.75, 3.25), (1.32, 1.32)])
def test_navigation_mesh_identical_safe_endpoints(
    l_shaped_room: Room, point: tuple[float, float]
) -> None:
    """A safe point is its own waypoint, whether inside or outside the mesh."""
    clearance = 0.11
    mesh = NavigationMesh.from_room(l_shaped_room, clearance)
    assert segment_is_clear(l_shaped_room, point, point, clearance)
    assert mesh.next_waypoint(l_shaped_room, point, point, clearance) == point


def test_cpu_navigation_reuses_prepared_wall_polygons(
    l_shaped_room: Room,
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Routing and movement use prepared room and floor wall geometry."""
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=3.25, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
        movement_speed=0.05,
        stochasticity=0,
    )
    engine = SpatialQuery(
        [Building(name="A", floors=[Floor(floor_number=1, rooms=[l_shaped_room])])],
        navigation_radii=[agent.interaction_radius],
    )
    engine.validate_initial_position(agent)

    def fail_if_rebuilt(_wall: Wall) -> None:
        pytest.fail("Movement must reuse prepared wall polygons.")

    monkeypatch.setattr(Wall, "polygon", property(fail_if_rebuilt))
    engine.head_to_point(agent, (3.25, 0.75))
    engine.move_one_step(agent)
    assert (agent.location.x, agent.location.y) != (0.75, 3.25)


def test_navigation_mesh_identical_unsafe_endpoints_raise(l_shaped_room: Room) -> None:
    """Identical endpoints do not bypass clearance validation."""
    clearance = 0.11
    mesh = NavigationMesh.from_room(l_shaped_room, clearance)
    point = (0.01, 2.0)
    with pytest.raises(SimulationModeError, match="outside the walkable area"):
        mesh.next_waypoint(l_shaped_room, point, point, clearance)


def partitioned_room(
    rng_generator: np.random.Generator, upper_start: tuple[float, float]
) -> Room:
    """Create a room with offset wall ends forming a narrow passage."""
    room = Room(
        room_id=1,
        name="Offset partitions",
        building="A",
        floor=1,
        contents=[],
        doors=[],
        walls=[
            Wall((0, 0), (4, 0)),
            Wall((4, 0), (4, 4)),
            Wall((4, 4), (0, 4)),
            Wall((0, 4), (0, 0)),
        ],
        rng_generator=rng_generator,
    )
    assert room.walls is not None
    room.walls.extend(
        [Wall((0, 1.8), (2, 1.8)), Wall(upper_start, (4, upper_start[1]))]
    )
    return room


@pytest.mark.parametrize("stochasticity", [0.0, 0.05])
def test_agent_navigates_clear_narrow_passage(
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
    stochasticity: float,
) -> None:
    """Pass between offset partition corners without violating clearance."""
    room = partitioned_room(rng_generator, (2.4, 2.2))
    start = (1.0, 1.0)
    target = (3.0, 3.0)
    clearance = 0.11
    proof = (start, (2.3, 1.6), (2.2, 2.0), (2.1, 2.4), target)
    assert all(
        segment_is_clear(room, before, after, clearance)
        for before, after in pairwise(proof)
    )
    assert not segment_is_clear(room, start, target, clearance)
    agent = Agent(
        idx=1,
        location=Location(x=start[0], y=start[1], floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=clearance,
        movement_speed=0.05,
        stochasticity=stochasticity,
    )
    task = Task(
        time_needed=1,
        time_due=100,
        location=Location(x=target[0], y=target[1], floor=1, building="A"),
        fixed_speed=True,
    )
    engine = SpatialQuery(
        [Building(name="A", floors=[Floor(floor_number=1, rooms=[room])])],
        navigation_radii=[clearance],
    )

    def fail_if_triangulated(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Narrow-passage navigation must use the precomputed mesh.")

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", fail_if_triangulated)
    for current_time in range(300):
        before = (agent.location.x, agent.location.y)
        task.update_progress(current_time, agent, engine)
        after = (agent.location.x, agent.location.y)
        assert segment_is_clear(room, before, after, clearance)
        if task.progress == TaskProgress.COMPLETED:
            break
    assert task.progress == TaskProgress.COMPLETED
    assert task.location is not None
    assert engine.is_target_reached(agent.location, task.location, clearance)


def test_narrow_passage_below_clearance_is_rejected(
    rng_generator: np.random.Generator,
) -> None:
    """A closed clearance gap must not become a route."""
    room = partitioned_room(rng_generator, (2.32, 2.12))
    mesh = NavigationMesh.from_room(room, 0.11)
    with pytest.raises(SimulationModeError, match="No clearance-safe route"):
        mesh.next_waypoint(room, (1.0, 1.0), (3.0, 3.0), 0.11)


@pytest.mark.parametrize("clearance", [0.0, 0.11, 0.3])
def test_navigation_mesh_triangles_respect_wall_clearance(
    rng_generator: np.random.Generator, clearance: float
) -> None:
    """Rounded polygonal buffers must not admit points too close to walls."""
    room = partitioned_room(rng_generator, (2.4, 2.2))
    assert room.walls is not None
    room.walls.append(Wall((0.8, 2.7), (1.7, 3.4), thickness=0.15))
    mesh = NavigationMesh.from_room(room, clearance)
    assert mesh.triangles
    for triangle in mesh.triangles:
        for wall in room.walls:
            assert not triangle.intersects(wall.polygon)
            assert triangle.distance(wall.polygon) >= clearance - 1e-9


def test_navigation_mesh_retains_all_shared_edge_portals(
    rng_generator: np.random.Generator,
) -> None:
    """Spatial indexing must not miss shared edges in the rounded mesh."""
    room = partitioned_room(rng_generator, (2.4, 2.2))
    mesh = NavigationMesh.from_room(room, 0.11)
    expected: list[set[tuple[float, float]]] = [set() for _ in mesh.triangles]
    for i, j in combinations(range(len(mesh.triangles)), 2):
        edge = mesh.triangles[i].boundary.intersection(mesh.triangles[j].boundary)
        if edge.geom_type == "LineString" and edge.length:
            midpoint = edge.interpolate(0.5, normalized=True)
            portal = (midpoint.x, midpoint.y)
            expected[i].add(portal)
            expected[j].add(portal)
    assert [set(portals) for portals in mesh.portals] == expected


@pytest.mark.parametrize("outside_start", [True, False])
@pytest.mark.parametrize("stochasticity", [0.0, 0.05])
def test_safe_position_outside_mesh_can_navigate(
    l_shaped_room: Room,
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
    stochasticity: float,
    *,
    outside_start: bool,
) -> None:
    """Connect safe endpoints outside the conservative mesh without rebuilding it."""
    clearance = 0.11
    outside = (1.32215, 1.32215)
    inside = (0.75, 3.25)
    mesh = NavigationMesh.from_room(l_shaped_room, clearance)
    assert segment_is_clear(l_shaped_room, outside, outside, clearance)
    assert not any(triangle.covers(Point(outside)) for triangle in mesh.triangles)
    assert not segment_is_clear(l_shaped_room, outside, inside, clearance)

    start, destination = ((1.25, 1.25), inside) if outside_start else (inside, outside)
    target = Location(x=destination[0], y=destination[1], floor=1, building="A")
    task = Task(time_needed=1, time_due=1, location=target)
    agent = Agent(
        idx=1,
        location=Location(x=start[0], y=start[1], floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.05,
        stochasticity=stochasticity,
        interaction_radius=clearance,
        tasks=[task],
    )
    engine = SpatialQuery(
        [Building(name="A", floors=[Floor(floor_number=1, rooms=[l_shaped_room])])],
        navigation_radii=[clearance],
    )

    def fail_if_triangulated(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Routing must use the precomputed navigation mesh.")

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", fail_if_triangulated)
    if outside_start:
        assert any(triangle.covers(Point(start)) for triangle in mesh.triangles)
        assert segment_is_clear(l_shaped_room, start, outside, clearance)
        with monkeypatch.context() as movement:
            movement.setattr(
                SpatialQuery, "propose_new_coordinates", lambda *_args: outside
            )
            engine.move_one_step(agent)
        assert (agent.location.x, agent.location.y) == outside
    for current_time in range(300):
        before = (agent.location.x, agent.location.y)
        agent.perform_task(current_time, engine)
        after = (agent.location.x, agent.location.y)
        assert segment_is_clear(l_shaped_room, before, after, clearance)
        if task.progress == TaskProgress.COMPLETED:
            break
    assert task.progress == TaskProgress.COMPLETED
    assert engine.is_target_reached(agent.location, target, clearance)


@pytest.mark.parametrize("target_xy", [(0.13, 2.0), (3.25, 0.13)])
@pytest.mark.parametrize("stochasticity", [0.0, 0.05])
def test_task_with_unsafe_target_uses_reachable_safe_approach(
    l_shaped_room: Room,
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
    target_xy: tuple[float, float],
    stochasticity: float,
) -> None:
    """Reach a task whose safe interaction area is not on the direct line."""
    clearance = 0.11
    target = Location(x=target_xy[0], y=target_xy[1], floor=1, building="A")
    task = Task(time_needed=1, time_due=1, location=target)
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=3.25, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.05,
        stochasticity=stochasticity,
        interaction_radius=clearance,
        tasks=[task],
    )
    engine = SpatialQuery(
        [Building(name="A", floors=[Floor(floor_number=1, rooms=[l_shaped_room])])],
        navigation_radii=[clearance],
    )
    assert not segment_is_clear(l_shaped_room, target_xy, target_xy, clearance)

    def fail_if_triangulated(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Task approach must use the precomputed navigation mesh.")

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", fail_if_triangulated)
    for current_time in range(300):
        before = (agent.location.x, agent.location.y)
        agent.perform_task(current_time, engine)
        after = (agent.location.x, agent.location.y)
        assert segment_is_clear(l_shaped_room, before, after, clearance)
        if task.progress == TaskProgress.COMPLETED:
            break
    assert task.progress == TaskProgress.COMPLETED
    assert engine.is_target_reached(agent.location, target, clearance)


def test_zero_clearance_still_rejects_physical_wall(l_shaped_room: Room) -> None:
    """Zero extra clearance does not make the wall polygon traversable."""
    assert not segment_is_clear(l_shaped_room, (0.75, 3.25), (1.45, 3.25), 0.0)


def test_agent_navigates_around_room_hole(rng_generator: np.random.Generator) -> None:
    """A closed interior wall is avoided rather than crossed."""
    walls = [
        Wall((0, 0), (5, 0)),
        Wall((5, 0), (5, 5)),
        Wall((5, 5), (0, 5)),
        Wall((0, 5), (0, 0)),
        Wall((1.5, 1.5), (3.5, 1.5)),
        Wall((3.5, 1.5), (3.5, 3.5)),
        Wall((3.5, 3.5), (1.5, 3.5)),
        Wall((1.5, 3.5), (1.5, 1.5)),
    ]
    room = Room(
        room_id=1,
        name="Room with hole",
        building="A",
        floor=1,
        walls=walls,
        contents=[],
        doors=[],
        rng_generator=rng_generator,
    )
    target = Location(x=4.5, y=2.5, floor=1, building="A")
    task = Task(
        time_needed=1, time_due=1, location=target, task_type=TaskType.GOTO_LOCATION
    )
    agent = Agent(
        idx=1,
        location=Location(x=0.5, y=2.5, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.05,
        movement_speed=0.2,
        stochasticity=0,
        tasks=[task],
    )
    floor = Floor(floor_number=1, rooms=[room])
    engine = SpatialQuery(
        [Building(name="A", floors=[floor])],
        navigation_radii=[agent.interaction_radius],
    )

    for current_time in range(150):
        before = (agent.location.x, agent.location.y)
        agent.perform_task(current_time=current_time, engine=engine)
        after = (agent.location.x, agent.location.y)
        assert segment_is_clear(room, before, after, agent.interaction_radius)
        if task.progress == TaskProgress.COMPLETED:
            break

    assert task.progress == TaskProgress.COMPLETED
    assert engine.is_target_reached(agent.location, target, agent.interaction_radius)


def test_agent_navigates_around_partition_in_convex_room(
    rng_generator: np.random.Generator,
) -> None:
    """A convex room can still have a wall obstructing its direct path."""
    room = Room(
        room_id=1,
        name="Partitioned room",
        building="A",
        floor=1,
        walls=[
            Wall((0, 0), (5, 0)),
            Wall((5, 0), (5, 5)),
            Wall((5, 5), (0, 5)),
            Wall((0, 5), (0, 0)),
            Wall((2.5, 1.5), (2.5, 3.5)),
        ],
        doors=[],
        contents=[],
        rng_generator=rng_generator,
    )
    target = Location(x=4, y=2.5, floor=1, building="A")
    task = Task(time_needed=1, time_due=1, location=target)
    agent = Agent(
        idx=1,
        location=Location(x=1, y=2.5, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        movement_speed=0.2,
        stochasticity=0,
        interaction_radius=0.05,
        tasks=[task],
    )
    engine = SpatialQuery(
        [Building(name="A", floors=[Floor(floor_number=1, rooms=[room])])],
        navigation_radii=[agent.interaction_radius],
    )

    for current_time in range(150):
        before = (agent.location.x, agent.location.y)
        agent.perform_task(current_time, engine)
        after = (agent.location.x, agent.location.y)
        assert segment_is_clear(room, before, after, agent.interaction_radius)
        if task.progress == TaskProgress.COMPLETED:
            break
    assert task.progress == TaskProgress.COMPLETED
    assert engine.is_target_reached(agent.location, target, agent.interaction_radius)


def test_clear_path_in_concave_room_does_not_build_navigation_mesh(
    l_shaped_room: Room,
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct movement avoids mesh construction when the whole path is safe."""
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=3.25, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
        movement_speed=0.1,
        stochasticity=0,
    )
    floor = Floor(floor_number=1, rooms=[l_shaped_room])
    engine = SpatialQuery(
        [Building(name="A", floors=[floor])],
        navigation_radii=[agent.interaction_radius],
    )

    def fail_if_triangulated(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A clear path must not construct a navigation mesh.")

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", fail_if_triangulated)
    engine.head_to_point(agent, (0.75, 2.0))
    engine.move_one_step(agent)
    assert agent.location.x == pytest.approx(0.75)
    assert agent.location.y == pytest.approx(3.15)


def test_blocked_path_uses_precomputed_navigation_mesh(
    l_shaped_room: Room,
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build the mesh at engine initialization, not while routing."""
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=3.25, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
    )
    floor = Floor(floor_number=1, rooms=[l_shaped_room])
    triangulate = shapely.constrained_delaunay_triangles
    calls = 0

    def count_triangulation(geometry: object) -> object:
        nonlocal calls
        calls += 1
        return triangulate(geometry)

    monkeypatch.setattr(shapely, "constrained_delaunay_triangles", count_triangulation)
    engine = SpatialQuery(
        [Building(name="A", floors=[floor])],
        navigation_radii=[agent.interaction_radius],
    )
    assert calls == 1
    calls_after_init = calls
    engine.head_to_point(agent, (3.25, 0.75))
    engine.head_to_point(agent, (3.25, 0.75))
    assert calls == calls_after_init


def test_missing_precomputed_radius_is_reported(
    l_shaped_room: Room, rng_generator: np.random.Generator
) -> None:
    """A new radius is not triangulated during movement."""
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=3.25, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
    )
    floor = Floor(floor_number=1, rooms=[l_shaped_room])
    engine = SpatialQuery([Building(name="A", floors=[floor])], navigation_radii=[0.05])

    with pytest.raises(SimulationModeError, match="No navigation mesh prepared"):
        engine.head_to_point(agent, (3.25, 0.75))


@pytest.mark.parametrize("radius", [-0.1, float("nan"), float("inf")])
def test_invalid_precomputed_radius_is_reported(radius: float) -> None:
    """Reject radii that cannot describe safe wall clearance."""
    with pytest.raises(SimulationModeError, match="finite and non-negative"):
        SpatialQuery([], navigation_radii=[radius])


def test_room_without_walkable_area_is_reported_when_needed(
    rng_generator: np.random.Generator,
) -> None:
    """An unusable room does not prevent preparation for other rooms."""
    room = Room(
        room_id=1,
        name="Narrow room",
        building="A",
        floor=1,
        walls=[
            Wall((0, 0), (0.2, 0)),
            Wall((0.2, 0), (0.2, 1)),
            Wall((0.2, 1), (0, 1)),
            Wall((0, 1), (0, 0)),
        ],
        doors=[],
        contents=[],
        rng_generator=rng_generator,
    )
    agent = Agent(
        idx=1,
        location=Location(x=0.1, y=0.3, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.1,
    )
    engine = SpatialQuery(
        [Building(name="A", floors=[Floor(floor_number=1, rooms=[room])])],
        navigation_radii=[agent.interaction_radius],
    )
    with pytest.raises(SimulationModeError, match="no walkable area"):
        engine.head_to_point(agent, (0.1, 0.7))


def test_empty_navigation_mesh_reports_unavailable_routes(l_shaped_room: Room) -> None:
    """An empty walkable region cannot provide a route or a waypoint."""
    mesh = NavigationMesh.from_room(l_shaped_room, 10.0)
    start, target = (0.75, 3.25), (3.25, 0.75)
    assert mesh.find_route(l_shaped_room, start, target, 10.0) is None
    with pytest.raises(SimulationModeError, match="no walkable area"):
        mesh.next_waypoint(l_shaped_room, start, target, 10.0)


def test_waypoint_movement_rejects_agent_outside_room(
    rng_generator: np.random.Generator,
) -> None:
    """A stale waypoint cannot move an agent that is outside its room."""
    engine = two_room_engine(rng_generator, doorway=False)
    agent = Agent(
        idx=1,
        location=Location(x=-1, y=1, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
    )
    agent.navigation_waypoint = (1, 1)

    with pytest.raises(SimulationModeError, match="outside its navigation room"):
        engine.move_one_step(agent)


def test_rejected_nonconvex_room_steps_leave_agent_in_place(
    l_shaped_room: Room,
    rng_generator: np.random.Generator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsafe proposals are never applied after all attempts are exhausted."""
    start = Location(x=0.75, y=3.25, floor=1, building="A")
    agent = Agent(
        idx=1,
        location=start,
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
        movement_speed=0.1,
        stochasticity=0.5,
    )
    floor = Floor(floor_number=1, rooms=[l_shaped_room])
    engine = SpatialQuery(
        [Building(name="A", floors=[floor])],
        navigation_radii=[agent.interaction_radius],
    )
    engine.head_to_point(agent, (0.75, 2.0))
    monkeypatch.setattr(
        SpatialQuery, "propose_new_coordinates", lambda *_args: (1.5, 3.0)
    )
    engine.move_one_step(agent)
    assert agent.location == start


def test_unreachable_target_reports_navigation_error(
    l_shaped_room: Room, rng_generator: np.random.Generator
) -> None:
    """A target inside wall clearance cannot produce a safe room route."""
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=3.25, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
    )
    floor = Floor(floor_number=1, rooms=[l_shaped_room])
    engine = SpatialQuery(
        [Building(name="A", floors=[floor])],
        navigation_radii=[agent.interaction_radius],
    )

    with pytest.raises(SimulationModeError, match="No clearance-safe approach"):
        engine.head_to_point(agent, (0.05, 2.0))


@pytest.mark.parametrize(
    ("target", "error"),
    [
        ((4.25, 1.0), "No clearance-safe route"),
        ((4.25, 0.13), "No clearance-safe approach"),
    ],
)
def test_disconnected_walkable_areas_report_no_route(
    rng_generator: np.random.Generator,
    target: tuple[float, float],
    error: str,
) -> None:
    """A passage narrower than the clearance does not connect the two sides."""
    vertices = [
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 0.9),
        (3.0, 0.9),
        (3.0, 0.0),
        (5.0, 0.0),
        (5.0, 2.0),
        (3.0, 2.0),
        (3.0, 1.1),
        (2.0, 1.1),
        (2.0, 2.0),
        (0.0, 2.0),
    ]
    walls = [
        Wall(start, end)
        for start, end in zip(vertices, [*vertices[1:], vertices[0]], strict=True)
    ]
    room = Room(
        room_id=1,
        name="Narrow passage",
        building="A",
        floor=1,
        walls=walls,
        contents=[],
        doors=[],
        rng_generator=rng_generator,
    )
    agent = Agent(
        idx=1,
        location=Location(x=0.75, y=1.0, floor=1, building="A"),
        heading_rad=0,
        rng_generator=rng_generator,
        interaction_radius=0.11,
    )
    floor = Floor(floor_number=1, rooms=[room])
    engine = SpatialQuery(
        [Building(name="A", floors=[floor])],
        navigation_radii=[agent.interaction_radius],
    )

    with pytest.raises(SimulationModeError, match=error):
        engine.head_to_point(agent, target)
