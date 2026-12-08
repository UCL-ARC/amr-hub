"""Clearance-aware intra-room routes through a constrained triangle mesh."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import networkx as nx
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

from amr_hub_abm.exceptions import SimulationModeError

if TYPE_CHECKING:
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry

    from amr_hub_abm.spatial.room import Room

type Coordinates = tuple[float, float]

_BUFFER_QUADRANT_SEGMENTS = 8


def triangulate_region(region: BaseGeometry) -> tuple[Polygon, ...]:
    """Triangulate a polygonal region with a supported GEOS version."""
    if shapely.geos_version < (3, 10, 0):
        version = ".".join(map(str, shapely.geos_version))
        msg = (
            f"Room triangulation requires GEOS 3.10 or newer; found {version}. "
            "Install a Shapely wheel or rebuild Shapely against a newer GEOS"
        )
        raise SimulationModeError(msg)
    return tuple(shapely.constrained_delaunay_triangles(region).geoms)


def segment_is_clear(
    room: Room,
    start: Coordinates,
    end: Coordinates,
    clearance: float,
    *,
    wall_index: shapely.STRtree | None = None,
) -> bool:
    """Check a segment against the room and walls, optionally using cached walls."""
    if not room.walls:
        msg = f"Room {room.name} has no walls defined."
        raise SimulationModeError(msg)
    segment = Point(start) if start == end else LineString([start, end])
    if wall_index is not None:
        if not room.region.covers(segment):
            return False
        nearby = wall_index.query(
            segment, predicate="dwithin", distance=max(0, clearance)
        )
        return all(
            not segment.intersects(wall_index.geometries[index])
            and segment.distance(wall_index.geometries[index]) >= clearance - 1e-9
            for index in nearby
        )
    return room.region.covers(segment) and all(
        not segment.intersects(wall.polygon)
        and segment.distance(wall.polygon) >= clearance - 1e-9
        for wall in room.walls
    )


@dataclass
class NavigationMesh:
    """A graph of shared triangle-edge midpoints inside a walkable region."""

    triangles: tuple[Polygon, ...]
    portals: tuple[tuple[Coordinates, ...], ...]
    graph: nx.Graph
    wall_index: shapely.STRtree | None = None

    @classmethod
    def from_room(
        cls,
        room: Room,
        clearance: float,
        *,
        wall_index: shapely.STRtree | None = None,
    ) -> NavigationMesh:
        """Triangulate the walkable area, which may be empty for this clearance."""
        if not room.walls:
            msg = f"Room {room.name} has no walls defined."
            raise SimulationModeError(msg)
        if wall_index is None:
            wall_index = shapely.STRtree([wall.polygon for wall in room.walls])

        # Inflate the polygonal approximation so its chords stay outside clearance.
        buffer_radius = (clearance + 1e-8) / math.cos(
            math.pi / (4 * _BUFFER_QUADRANT_SEGMENTS)
        )
        obstacles = shapely.union_all(
            [
                polygon.buffer(buffer_radius, quad_segs=_BUFFER_QUADRANT_SEGMENTS)
                for polygon in wall_index.geometries
            ]
        )
        walkable = room.region.difference(obstacles)
        if walkable.is_empty:
            return cls((), (), nx.Graph(), wall_index)
        triangles = triangulate_region(walkable)
        portals: list[list[Coordinates]] = [[] for _ in triangles]
        tree = shapely.STRtree(triangles)
        for i, triangle in enumerate(triangles):
            for j in tree.query(triangle, predicate="intersects"):
                if j <= i:
                    continue
                edge = triangle.boundary.intersection(triangles[j].boundary)
                if edge.geom_type != "LineString" or edge.length == 0:
                    continue
                midpoint = edge.interpolate(0.5, normalized=True)
                portal = (midpoint.x, midpoint.y)
                portals[i].append(portal)
                portals[j].append(portal)

        graph = nx.Graph()
        for triangle_portals in portals:
            graph.add_nodes_from(triangle_portals)
            for start, end in itertools.combinations(triangle_portals, 2):
                graph.add_edge(start, end, weight=math.dist(start, end))
        return cls(triangles, tuple(tuple(p) for p in portals), graph, wall_index)

    def _connect_point(
        self,
        graph: nx.Graph,
        room: Room,
        point: Coordinates,
        clearance: float,
    ) -> None:
        graph.add_node(point)
        containing = [
            i
            for i, triangle in enumerate(self.triangles)
            if triangle.covers(Point(point))
        ]
        if not containing:
            if not segment_is_clear(
                room, point, point, clearance, wall_index=self.wall_index
            ):
                msg = (
                    f"Point {point} is outside the walkable area of room "
                    f"{room.name} at clearance {clearance}."
                )
                raise SimulationModeError(msg)
            portals = self.graph.nodes
        else:
            portals = {portal for i in containing for portal in self.portals[i]}
        for portal in portals:
            if segment_is_clear(
                room, point, portal, clearance, wall_index=self.wall_index
            ):
                graph.add_edge(point, portal, weight=math.dist(point, portal))

    def next_waypoint(
        self, room: Room, start: Coordinates, target: Coordinates, clearance: float
    ) -> Coordinates:
        """Find the next portal, or return the target if already there."""
        if not self.triangles:
            msg = f"Room {room.name} has no walkable area at clearance {clearance}."
            raise SimulationModeError(msg)
        path = self.find_route(room, start, target, clearance)
        if path is None:
            msg = (
                f"No clearance-safe route in room {room.name} from {start} to {target}."
            )
            raise SimulationModeError(msg)
        return path[1] if len(path) > 1 else path[0]

    def find_route(
        self, room: Room, start: Coordinates, target: Coordinates, clearance: float
    ) -> list[Coordinates] | None:
        """Find a route through the prepared mesh, if one exists."""
        if not self.triangles:
            return None
        graph = self.graph.copy()
        for point in (start, target):
            self._connect_point(graph, room, point, clearance)
        try:
            return nx.shortest_path(graph, start, target, weight="weight")
        except nx.NetworkXNoPath:
            return None

    def next_approach_waypoint(
        self, room: Room, start: Coordinates, target: Coordinates, clearance: float
    ) -> Coordinates:
        """Find a route to a safe point within the target's interaction radius."""
        if not self.triangles:
            msg = f"Room {room.name} has no walkable area at clearance {clearance}."
            raise SimulationModeError(msg)
        graph = self.graph.copy()
        self._connect_point(graph, room, start, clearance)
        paths = nx.single_source_dijkstra_path(graph, start, weight="weight")
        target_point = Point(target)
        for i, triangle in enumerate(self.triangles):
            nearest, _ = nearest_points(triangle, target_point)
            approach = (nearest.x, nearest.y)
            if math.dist(approach, target) > clearance or not segment_is_clear(
                room, approach, approach, clearance, wall_index=self.wall_index
            ):
                continue
            if segment_is_clear(
                room, start, approach, clearance, wall_index=self.wall_index
            ):
                return approach
            for portal in self.portals[i]:
                if portal in paths and segment_is_clear(
                    room, portal, approach, clearance, wall_index=self.wall_index
                ):
                    path = paths[portal]
                    return path[1] if len(path) > 1 else approach
        msg = (
            f"No clearance-safe approach in room {room.name} from {start} "
            f"within {clearance} of {target}."
        )
        raise SimulationModeError(msg)
