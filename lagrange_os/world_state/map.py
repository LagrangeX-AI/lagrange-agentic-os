"""Immutable, provider-neutral static maps with validated spatial topology.

Coordinates use one explicit local Cartesian frame. Navigation constraints are
static design facts; they grant neither device permission nor current safe passage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, radians, sin
from typing import Literal, Mapping, TypeVar

from lagrange_os.common.hashing import stable_json_hash
from lagrange_os.common.serialization import from_json_dict, to_json_dict
from lagrange_os.world_state._map_validation import (
    check_mapping_fields,
    require_finite,
    require_text,
    string_tuple,
    validate_polygon,
)

MapElementType = Literal["pathNode", "zone", "station", "obstacle"]
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class MapPoint:
    """Finite planar coordinates in the containing map's length unit."""

    x: float
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", require_finite(self.x, "MapPoint.x"))
        object.__setattr__(self, "y", require_finite(self.y, "MapPoint.y"))


@dataclass(frozen=True, slots=True)
class MapPose:
    """A map-frame position and yaw, measured from +x in the declared convention."""

    position: MapPoint
    yaw: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.position, MapPoint):
            raise TypeError("MapPose.position must be a MapPoint.")
        object.__setattr__(self, "yaw", require_finite(self.yaw, "MapPose.yaw"))


@dataclass(frozen=True, slots=True)
class MapCoordinates:
    """Local Cartesian convention; origin locates (0, 0) in the named frame.

    +x points right; +y and positive yaw direction are explicit. Origin uses
    length_unit, and speed limits use that same unit per second. No conversion
    or device-coordinate transform is performed by these values.
    """

    frame_id: str
    length_unit: Literal["m", "cm", "mm"] = "m"
    angle_unit: Literal["rad", "deg"] = "rad"
    origin: MapPoint = field(default_factory=lambda: MapPoint(0, 0))
    x_axis: Literal["right"] = "right"
    y_axis: Literal["up", "down"] = "up"
    angle_direction: Literal["clockwise", "counterclockwise"] = "counterclockwise"
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        require_text(self.frame_id, "MapCoordinates.frame_id")
        if self.length_unit not in ("m", "cm", "mm") or self.angle_unit not in ("rad", "deg"):
            raise ValueError("MapCoordinates has unsupported units.")
        if self.x_axis != "right" or self.y_axis not in ("up", "down"):
            raise ValueError("MapCoordinates has unsupported axis conventions.")
        if self.angle_direction not in ("clockwise", "counterclockwise"):
            raise ValueError("MapCoordinates has unsupported angle direction.")
        if not isinstance(self.origin, MapPoint):
            raise TypeError("MapCoordinates.origin must be a MapPoint.")
        tolerance = require_finite(self.tolerance, "MapCoordinates.tolerance")
        if tolerance < 0:
            raise ValueError("MapCoordinates.tolerance must be nonnegative.")
        object.__setattr__(self, "tolerance", tolerance)


@dataclass(frozen=True, slots=True)
class MapBounds:
    """Inclusive rectangular extent in map coordinates, with positive width/height."""

    minimum: MapPoint
    maximum: MapPoint

    def __post_init__(self) -> None:
        if not isinstance(self.minimum, MapPoint) or not isinstance(self.maximum, MapPoint):
            raise TypeError("MapBounds corners must be MapPoint values.")
        if self.minimum.x >= self.maximum.x or self.minimum.y >= self.maximum.y:
            raise ValueError("Map bounds must have positive width and height.")

    def contains(self, point: MapPoint, *, tolerance: float = 0.0) -> bool:
        """Return whether a point lies within the inclusive map extent."""
        return (
            self.minimum.x - tolerance <= point.x <= self.maximum.x + tolerance
            and self.minimum.y - tolerance <= point.y <= self.maximum.y + tolerance
        )


@dataclass(frozen=True, slots=True)
class MapPolygon:
    """Simple nonzero-area polygon in map coordinates, without a repeated closing point."""

    vertices: tuple[MapPoint, ...]

    def __post_init__(self) -> None:
        vertices = _typed_tuple(self.vertices, MapPoint, "MapPolygon.vertices")
        validate_polygon(tuple((point.x, point.y) for point in vertices))
        object.__setattr__(self, "vertices", vertices)


@dataclass(frozen=True, slots=True)
class MapCircle:
    """Exact circular footprint in absolute map coordinates, without approximation."""

    center: MapPoint
    radius: float

    def __post_init__(self) -> None:
        if not isinstance(self.center, MapPoint):
            raise TypeError("MapCircle.center must be a MapPoint.")
        radius = require_finite(self.radius, "MapCircle.radius")
        if radius <= 0:
            raise ValueError("MapCircle.radius must be positive.")
        object.__setattr__(self, "radius", radius)


@dataclass(frozen=True, slots=True)
class MapRectangle:
    """Exact centered rectangular footprint; pose uses the containing map's units."""

    pose: MapPose
    width: float
    height: float

    def __post_init__(self) -> None:
        if not isinstance(self.pose, MapPose):
            raise TypeError("MapRectangle.pose must be a MapPose.")
        for name in ("width", "height"):
            value = require_finite(getattr(self, name), f"MapRectangle.{name}")
            if value <= 0:
                raise ValueError(f"MapRectangle.{name} must be positive.")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class MapElement:
    """Named static feature; purpose is explicit and never inferred from its name.

    pathNode/station have a navigation pose. zone/obstacle require an area footprint;
    optional station footprints and all geometry use absolute map coordinates.
    """

    element_id: str
    element_type: MapElementType
    name: str
    purpose: str | None = None
    pose: MapPose | None = None
    geometry: MapPolygon | MapCircle | MapRectangle | None = None
    operation_mode: str | None = None

    def __post_init__(self) -> None:
        require_text(self.element_id, "MapElement.element_id")
        require_text(self.name, "MapElement.name")
        if self.purpose is not None:
            require_text(self.purpose, "MapElement.purpose")
        if self.element_type not in ("pathNode", "zone", "station", "obstacle"):
            raise ValueError("MapElement.element_type is unsupported.")
        if self.operation_mode is not None:
            require_text(self.operation_mode, "MapElement.operation_mode")
            if self.element_type != "station":
                raise ValueError("Only station elements have operation_mode.")
        if self.pose is not None and not isinstance(self.pose, MapPose):
            raise TypeError("MapElement.pose must be a MapPose.")
        if isinstance(self.geometry, Mapping):
            candidates = (MapPolygon, MapCircle, MapRectangle)
            matching = [
                kind for kind in candidates if set(self.geometry) == set(kind.__dataclass_fields__)
            ]
            if len(matching) != 1:
                raise ValueError("MapElement.geometry must identify one complete shape.")
            object.__setattr__(self, "geometry", from_json_dict(self.geometry, matching[0]))
        if self.geometry is not None and not isinstance(
            self.geometry, (MapPolygon, MapCircle, MapRectangle)
        ):
            raise TypeError("MapElement.geometry requires a supported exact footprint.")
        if self.element_type in ("pathNode", "station") and self.pose is None:
            raise ValueError("Navigable MapElement requires a pose.")
        if self.element_type in ("zone", "obstacle") and self.geometry is None:
            raise ValueError("Area MapElement requires geometry.")


@dataclass(frozen=True, slots=True)
class MapEdge:
    """Directed static passage between two navigable elements in the same map.

    forward permits source to target; bidirectional also permits the reverse.
    capacity is a positive design capacity, speed_limit uses map units/second.
    Device types are alternatives, required capabilities must all be supported.
    """

    edge_id: str
    source_id: str
    target_id: str
    direction: Literal["forward", "bidirectional"] = "forward"
    capacity: int = 1
    speed_limit: float | None = None
    device_types: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for value in (self.edge_id, self.source_id, self.target_id):
            require_text(value, "MapEdge identity")
        if self.source_id == self.target_id:
            raise ValueError("MapEdge requires two distinct endpoints.")
        if self.direction not in ("forward", "bidirectional"):
            raise ValueError("MapEdge.direction is unsupported.")
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("MapEdge.capacity must be a positive integer.")
        if self.speed_limit is not None:
            speed = require_finite(self.speed_limit, "MapEdge.speed_limit")
            if speed <= 0:
                raise ValueError("MapEdge.speed_limit must be positive.")
            object.__setattr__(self, "speed_limit", speed)
        object.__setattr__(
            self, "device_types", string_tuple(self.device_types, "MapEdge.device_types")
        )
        object.__setattr__(
            self,
            "required_capabilities",
            string_tuple(self.required_capabilities, "MapEdge.required_capabilities"),
        )


@dataclass(frozen=True, slots=True)
class Route:
    """Named ordered edge traversal with static activation and device constraints.

    Direction is defined by each referenced edge. An inactive route retains its
    topology and constraints; activation never asserts current navigability.
    """

    route_id: str
    name: str
    edge_ids: tuple[str, ...]
    active: bool = True
    device_types: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_text(self.route_id, "Route.route_id")
        require_text(self.name, "Route.name")
        if type(self.active) is not bool:
            raise TypeError("Route.active must be a boolean.")
        if not isinstance(self.edge_ids, (tuple, list)) or (self.active and not self.edge_ids):
            raise ValueError("Active Route.edge_ids must be a non-empty ordered sequence.")
        for edge_id in self.edge_ids:
            require_text(edge_id, "Route.edge_ids")
        object.__setattr__(self, "edge_ids", tuple(self.edge_ids))
        object.__setattr__(
            self, "device_types", string_tuple(self.device_types, "Route.device_types")
        )
        object.__setattr__(
            self,
            "required_capabilities",
            string_tuple(self.required_capabilities, "Route.required_capabilities"),
        )


@dataclass(frozen=True, slots=True)
class MapInputRef:
    """Provenance of the fixed input, independent of Scene identity and OS digest.

    source_digest is the source's opaque digest, not verified against converted
    OS content; conversion_version identifies the adapter mapping used.
    """

    fixed_input_ref: str
    source_schema_version: str
    source_version: str | None
    source_digest: str
    conversion_version: str

    def __post_init__(self) -> None:
        for name in (
            "fixed_input_ref",
            "source_schema_version",
            "source_digest",
            "conversion_version",
        ):
            require_text(getattr(self, name), f"MapInputRef.{name}")
        if self.source_version is not None:
            require_text(self.source_version, "MapInputRef.source_version")


@dataclass(frozen=True, slots=True)
class WorldMap:
    """Validated static map and source provenance, frozen for a Runtime epoch.

    All collections are copied into immutable tuples. Empty maps are allowed
    only as explicitly supplied values; this class performs no fallback. The
    SHA256 content_digest covers the exact ordered OS content and schema, not
    its source reference. Preparing/fixing the map belongs to Runtime.
    """

    coordinates: MapCoordinates
    bounds: MapBounds
    input_ref: MapInputRef
    elements: tuple[MapElement, ...] = ()
    edges: tuple[MapEdge, ...] = ()
    routes: tuple[Route, ...] = ()
    schema_version: Literal["1"] = "1"
    content_digest: str = field(init=False, default="")

    def __post_init__(self) -> None:
        if self.schema_version != "1":
            raise ValueError("WorldMap.schema_version is unsupported.")
        for value, expected in (
            (self.coordinates, MapCoordinates),
            (self.bounds, MapBounds),
            (self.input_ref, MapInputRef),
        ):
            if not isinstance(value, expected):
                raise TypeError(f"WorldMap requires {expected.__name__}.")
        object.__setattr__(self, "elements", _typed_tuple(self.elements, MapElement, "elements"))
        object.__setattr__(self, "edges", _typed_tuple(self.edges, MapEdge, "edges"))
        object.__setattr__(self, "routes", _typed_tuple(self.routes, Route, "routes"))
        self._validate_topology()
        content = self.to_mapping()
        del content["input_ref"], content["content_digest"]
        object.__setattr__(self, "content_digest", stable_json_hash(content))

    def element(self, element_id: str) -> MapElement:
        """Return a static element by its stable identity; raise KeyError if absent."""
        for element in self.elements:
            if element.element_id == element_id:
                return element
        raise KeyError(element_id)

    def to_mapping(self) -> dict[str, object]:
        """Return detached complete OS content and provenance for actual-input storage."""
        return to_json_dict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> WorldMap:
        """Read the closed OS schema, rejecting unknown fields or a mismatched digest.

        This does not parse external/provider formats. Missing digest is computed;
        invalid types/topology raise TypeError/ValueError, never an empty map.
        """
        check_mapping_fields(value, cls)
        world_map = from_json_dict(value, cls)
        if "content_digest" in value and value["content_digest"] != world_map.content_digest:
            raise ValueError("WorldMap content_digest does not match its actual content.")
        return world_map

    def _validate_topology(self) -> None:
        _unique_ids(tuple(item.element_id for item in self.elements), "elements")
        _unique_ids(tuple(item.edge_id for item in self.edges), "edges")
        _unique_ids(tuple(item.route_id for item in self.routes), "routes")
        navigable = {
            item.element_id
            for item in self.elements
            if item.element_type in ("pathNode", "station")
        }
        for element in self.elements:
            points = _geometry_extrema(element.geometry, self.coordinates)
            if element.pose is not None:
                points = (*points, element.pose.position)
            if not all(
                self.bounds.contains(point, tolerance=self.coordinates.tolerance)
                for point in points
            ):
                raise ValueError(f"MapElement {element.element_id!r} lies outside map bounds.")
        edges = {edge.edge_id: edge for edge in self.edges}
        for edge in self.edges:
            if edge.source_id not in navigable or edge.target_id not in navigable:
                raise ValueError(f"MapEdge {edge.edge_id!r} endpoint is absent or not navigable.")
        for route in self.routes:
            _validate_route(route, edges)


def _geometry_extrema(
    geometry: MapPolygon | MapCircle | MapRectangle | None, coordinates: MapCoordinates
) -> tuple[MapPoint, ...]:
    """Use exact shape extents for bounds checks; do not replace source geometry."""
    if geometry is None:
        return ()
    if isinstance(geometry, MapPolygon):
        return geometry.vertices
    if isinstance(geometry, MapCircle):
        center, dx, dy = geometry.center, geometry.radius, geometry.radius
    else:
        center = geometry.pose.position
        yaw = radians(geometry.pose.yaw) if coordinates.angle_unit == "deg" else geometry.pose.yaw
        c, s = abs(cos(yaw)), abs(sin(yaw))
        dx = (geometry.width * c + geometry.height * s) / 2
        dy = (geometry.width * s + geometry.height * c) / 2
    return (MapPoint(center.x - dx, center.y - dy), MapPoint(center.x + dx, center.y + dy))


def _typed_tuple(values: tuple[T, ...], expected: type[T], name: str) -> tuple[T, ...]:
    if not isinstance(values, (tuple, list)) or not all(
        isinstance(item, expected) for item in values
    ):
        raise TypeError(f"{name} must contain {expected.__name__} values.")
    return tuple(values)


def _unique_ids(values: tuple[str, ...], name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"WorldMap.{name} contains duplicate identities.")


def _validate_route(route: Route, edges: Mapping[str, MapEdge]) -> None:
    ends: set[str] | None = None
    for edge_id in route.edge_ids:
        if edge_id not in edges:
            raise ValueError(f"Route {route.route_id!r} references an absent edge.")
        edge = edges[edge_id]
        directions = [(edge.source_id, edge.target_id)]
        if edge.direction == "bidirectional":
            directions.append((edge.target_id, edge.source_id))
        ends = {target for source, target in directions if ends is None or source in ends}
        if not ends:
            raise ValueError(f"Route {route.route_id!r} is not directionally connected.")
