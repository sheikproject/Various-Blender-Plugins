from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .wld_parser import Model, WldError, primitive_triangles


@dataclass(slots=True)
class _TransferFace:
    positions: tuple[Vector, Vector, Vector]
    corner_weights: tuple[dict[int, float], dict[int, float], dict[int, float]]


@dataclass(slots=True)
class _TransferGroup:
    source_group_index: int
    faces: list[_TransferFace]
    bvh: BVHTree


def _global_vertex_weights(model: Model, group_index: int, vertex_index: int) -> dict[int, float]:
    if group_index < 0 or group_index >= len(model.groups):
        return {}
    group = model.groups[group_index]
    vertex = model.vertices[vertex_index]
    combined: dict[int, float] = defaultdict(float)
    for blend_index, blend_weight in zip(vertex.blend_indices, vertex.blend_weights):
        if blend_weight <= 0 or blend_index % 3:
            continue
        palette_slot = blend_index // 3
        if palette_slot >= len(group.bone_palette):
            continue
        bone = int(group.bone_palette[palette_slot])
        combined[bone] += float(blend_weight) / 255.0
    total = sum(combined.values())
    if total > 1.0e-12:
        return {bone: weight / total for bone, weight in combined.items()}
    return {}


def _barycentric(point: Vector, a: Vector, b: Vector, c: Vector) -> tuple[float, float, float]:
    v0 = b - a
    v1 = c - a
    v2 = point - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) <= 1.0e-20:
        distances = ((point - a).length_squared, (point - b).length_squared, (point - c).length_squared)
        closest = min(range(3), key=lambda index: distances[index])
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))[closest]
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    u = 1.0 - v - w
    # BVH returns a point on the triangle, but clamp tiny floating-point excursions.
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    w = max(0.0, min(1.0, w))
    total = u + v + w
    if total <= 1.0e-12:
        return 1.0, 0.0, 0.0
    return u / total, v / total, w / total


class WldSurfaceWeightTransfer:
    """Transfer skin weights from the original WLD surface in game coordinates.

    A separate BVH is built for each original mesh group.  This matters because
    blend indices are local to a group's 32-bone palette.  Keeping the original
    group chosen by the nearest source surface prevents a replacement mesh from
    collapsing all geometry into one palette and then tearing under animation.
    """

    def __init__(self, model: Model) -> None:
        self.model = model
        self.groups: list[_TransferGroup] = []

        for group in model.groups:
            bvh_vertices: list[Vector] = []
            polygons: list[tuple[int, int, int]] = []
            faces: list[_TransferFace] = []

            for surface_index in group.surface_indices:
                if surface_index < 0 or surface_index >= len(model.surfaces):
                    continue
                surface = model.surfaces[surface_index]
                start = int(surface.start_index)
                end = start + int(surface.index_count)
                if start < 0 or end > len(model.indices):
                    continue
                for triangle in primitive_triangles(
                    model.indices[start:end], surface.primitive_type
                ):
                    if any(index < 0 or index >= len(model.vertices) for index in triangle):
                        continue
                    positions = tuple(Vector(model.vertices[index].position) for index in triangle)
                    corner_weights = tuple(
                        _global_vertex_weights(model, group.index, index) for index in triangle
                    )
                    if not all(corner_weights):
                        continue
                    base = len(bvh_vertices)
                    bvh_vertices.extend(positions)
                    polygons.append((base, base + 1, base + 2))
                    faces.append(_TransferFace(positions, corner_weights))

            if not faces:
                continue
            bvh = BVHTree.FromPolygons(bvh_vertices, polygons, all_triangles=True)
            self.groups.append(_TransferGroup(int(group.index), faces, bvh))

        if not self.groups:
            raise WldError(f"{model.name}: the original WLD has no usable weighted source triangles")

    def nearest_group(self, point: tuple[float, float, float] | Vector) -> int:
        position = Vector(point)
        best_group = None
        best_distance = None
        for group in self.groups:
            result = group.bvh.find_nearest(position)
            if result is None or result[0] is None:
                continue
            distance = float(result[3])
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_group = group.source_group_index
        if best_group is None:
            raise WldError(f"{self.model.name}: could not find an original WLD surface for weight transfer")
        return int(best_group)

    def weights(self, group_index: int, point: tuple[float, float, float] | Vector) -> list[tuple[int, float]]:
        position = Vector(point)
        group = next((entry for entry in self.groups if entry.source_group_index == group_index), None)
        if group is None:
            raise WldError(f"{self.model.name}: original mesh group {group_index} has no transfer surface")
        result = group.bvh.find_nearest(position)
        if result is None or result[0] is None or result[2] is None:
            raise WldError(f"{self.model.name}: could not transfer weights from mesh group {group_index}")
        closest, _, face_index, _ = result
        if face_index < 0 or face_index >= len(group.faces):
            raise WldError(f"{self.model.name}: WLD weight-transfer BVH returned an invalid face")
        face = group.faces[int(face_index)]
        bary = _barycentric(Vector(closest), *face.positions)
        combined: dict[int, float] = defaultdict(float)
        for coefficient, corner in zip(bary, face.corner_weights):
            if coefficient <= 0.0:
                continue
            for bone, weight in corner.items():
                combined[int(bone)] += float(coefficient) * float(weight)
        total = sum(combined.values())
        if total <= 1.0e-12:
            raise WldError(f"{self.model.name}: original WLD surface produced no skin weights")
        return [(bone, weight / total) for bone, weight in combined.items() if weight > 0.0]
