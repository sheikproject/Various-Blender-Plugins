from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import bpy

from .wld_parser import WldError, WldFile, safe_name

TEMPLATE_PREFIX = ".AliasWLD_Template_"
TEMPLATE_HEADER = "ALIAS_WLD_TEMPLATE_WLD_ONLY_V1\n"


@dataclass(slots=True)
class StoredTemplate:
    template_id: str
    source_name: str
    data: bytes
    bone_names: list[str]
    bone_fallbacks: dict[int, int]

    def parse(self) -> WldFile:
        return parse_wld_bytes(self.data, self.source_name or "embedded.wld")


def parse_wld_bytes(data: bytes, source_name: str = "embedded.wld") -> WldFile:
    """Parse bytes through the unchanged original WldFile path constructor."""
    suffix = Path(source_name).suffix or ".wld"
    handle = tempfile.NamedTemporaryFile(prefix="alias_wld_", suffix=suffix, delete=False)
    path = Path(handle.name)
    try:
        handle.write(data)
        handle.close()
        return WldFile(path)
    finally:
        try:
            handle.close()
        except Exception:
            pass
        try:
            path.unlink()
        except OSError:
            pass


def _extra_bone_layout(wld: WldFile, count: int) -> tuple[list[str], dict[int, int]]:
    names = [f"Bone_{index:02d}" for index in range(count)]
    fallback: dict[int, int] = {}
    for group in wld.special_bone_groups:
        if group.first_bone >= count:
            continue
        lower = group.name.lower()
        if "thumb_r" in lower:
            generated = ["Thumb_R_01", "Thumb_R_02", "Thumb_R_03"]
        elif "thumb_l" in lower:
            generated = ["Thumb_L_01", "Thumb_L_02", "Thumb_L_03"]
        elif "eye" in lower and group.bone_count == 3:
            generated = ["Eye_R", "Eye_L", "Eye_Center"]
        else:
            generated = [
                f"{safe_name(group.name)}_{local + 1:02d}"
                for local in range(group.bone_count)
            ]
        for local in range(group.bone_count):
            index = group.first_bone + local
            if index >= count:
                break
            names[index] = generated[local] if local < len(generated) else f"{safe_name(group.name)}_{local + 1:02d}"
            if 0 <= group.parent_bone < count:
                fallback[index] = int(group.parent_bone)
    return names, fallback


def build_bone_table(source_wld: WldFile, rig_wld: WldFile | None = None) -> tuple[list[str], dict[int, int]]:
    count = max((model.bone_reference_count for model in source_wld.models), default=0)
    names, fallback = _extra_bone_layout(source_wld, count)

    rig_source = source_wld if source_wld.rig_profiles else rig_wld
    rig = rig_source.find_profile("AUTO") if rig_source else None
    if rig is not None:
        for index, node in enumerate(rig.nodes[:count]):
            names[index] = node.name
    return names, fallback


def resolve_rig_path(source_path: str | Path, requested: str = "") -> Path | None:
    if requested:
        candidate = Path(requested)
        if candidate.exists():
            return candidate
    source = Path(source_path)
    female = ("FemAnim.wld", "femanim.wld", "FEMANIM.WLD")
    male = ("MaleAnim.wld", "maleanim.wld", "MALEANIM.WLD")
    order = male + female if source.stem.lower().startswith("male") else female + male
    for candidate_name in order:
        candidate = source.with_name(candidate_name)
        if candidate.exists():
            return candidate
    return None


def _encode_template(template_id: str, source_name: str, data: bytes, bone_names: list[str], bone_fallbacks: dict[int, int]) -> str:
    metadata = json.dumps(
        {
            "template_id": template_id,
            "source_name": source_name,
            "bone_names": list(bone_names),
            "bone_fallbacks": {str(key): int(value) for key, value in bone_fallbacks.items()},
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )
    payload = base64.b85encode(zlib.compress(bytes(data), 9)).decode("ascii")
    return TEMPLATE_HEADER + metadata + "\n" + payload


def _decode_template_text(text) -> StoredTemplate:
    body = text.as_string()
    if not body.startswith(TEMPLATE_HEADER):
        raise WldError(f"Text datablock {text.name!r} is not a WLD-only Alias template")
    remainder = body[len(TEMPLATE_HEADER):]
    try:
        metadata_line, encoded = remainder.split("\n", 1)
        metadata = json.loads(metadata_line)
        data = zlib.decompress(base64.b85decode("".join(encoded.split()).encode("ascii")))
    except Exception as error:
        raise WldError(f"Embedded WLD template {text.name!r} is damaged") from error
    template_id = str(metadata.get("template_id") or hashlib.sha1(data).hexdigest()[:16])
    source_name = str(metadata.get("source_name") or "embedded.wld")
    bone_names = [str(value) for value in metadata.get("bone_names", [])]
    bone_fallbacks = {
        int(key): int(value)
        for key, value in dict(metadata.get("bone_fallbacks", {})).items()
    }
    return StoredTemplate(template_id, source_name, data, bone_names, bone_fallbacks)


def store_template_file(
    source_path: str | Path,
    rig_path: str | Path | None = None,
    parsed_source: WldFile | None = None,
    parsed_rig: WldFile | None = None,
) -> StoredTemplate:
    source = Path(source_path)
    data = source.read_bytes()
    parsed = parsed_source if parsed_source is not None else WldFile(source)
    if not parsed.models:
        raise WldError("The selected WLD contains no model entries")
    rig = parsed_rig if parsed_rig is not None else (WldFile(rig_path) if rig_path and Path(rig_path).exists() else None)
    bone_names, bone_fallbacks = build_bone_table(parsed, rig)
    template_id = hashlib.sha1(data).hexdigest()[:16]
    text_name = TEMPLATE_PREFIX + template_id
    text = bpy.data.texts.get(text_name)
    if text is None:
        text = bpy.data.texts.new(text_name)
    else:
        text.clear()
    text.write(_encode_template(template_id, source.name, data, bone_names, bone_fallbacks))
    text.use_fake_user = True
    return StoredTemplate(template_id, source.name, data, bone_names, bone_fallbacks)


def iter_templates() -> Iterable[StoredTemplate]:
    for text in bpy.data.texts:
        if not text.name.startswith(TEMPLATE_PREFIX):
            continue
        try:
            yield _decode_template_text(text)
        except WldError:
            continue


def _template_id(obj) -> str:
    try:
        return str(obj.get("alias_wld_template_id") or "")
    except Exception:
        return ""


def export_scope_objects(context) -> list:
    selected = [obj for obj in (getattr(context, "selected_objects", ()) or ()) if getattr(obj, "type", None) == "MESH"]
    if selected:
        return selected

    active = getattr(context, "active_object", None)
    if active is None:
        active = getattr(getattr(getattr(context, "view_layer", None), "objects", None), "active", None)
    if active is not None and getattr(active, "type", None) == "MESH":
        return [active]
    if active is not None and getattr(active, "type", None) in {"ARMATURE", "EMPTY"}:
        result = []
        stack = list(getattr(active, "children", ()))
        seen = set()
        while stack:
            obj = stack.pop()
            pointer = obj.as_pointer() if hasattr(obj, "as_pointer") else id(obj)
            if pointer in seen:
                continue
            seen.add(pointer)
            if getattr(obj, "type", None) == "MESH":
                result.append(obj)
            stack.extend(getattr(obj, "children", ()))
        if result:
            return result

    collection = getattr(context, "collection", None)
    if collection is not None and _template_id(collection):
        result = [obj for obj in collection.all_objects if getattr(obj, "type", None) == "MESH"]
        if result:
            return result
    raise WldError("Select one or more correctly named WLD model meshes before exporting")


def _model_index(obj) -> int | None:
    try:
        value = obj.get("alias_wld_model_index")
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _serialized_name(obj) -> str:
    try:
        return str(obj.get("alias_wld_serialized_name") or obj.name)
    except Exception:
        return str(getattr(obj, "name", ""))


def choose_template_for_scene(context, scope_objects=None) -> tuple[StoredTemplate, WldFile, list]:
    scope = list(scope_objects) if scope_objects is not None else export_scope_objects(context)
    scope = [obj for obj in scope if getattr(obj, "type", None) == "MESH"]
    if not scope:
        raise WldError("The export selection contains no mesh objects")

    candidates = []
    for stored in iter_templates():
        parsed = stored.parse()
        name_counts: dict[str, int] = {}
        for model in parsed.models:
            name_counts[model.name] = name_counts.get(model.name, 0) + 1
        objects = []
        score = 0
        for obj in scope:
            tagged_id = _template_id(obj)
            index = _model_index(obj)
            if tagged_id == stored.template_id and index is not None and 0 <= index < len(parsed.models):
                objects.append(obj)
                score += 2000
                continue
            try:
                source_name = str(obj.get("alias_wld_source_name") or "")
            except Exception:
                source_name = ""
            if source_name and source_name == stored.source_name and index is not None and 0 <= index < len(parsed.models):
                objects.append(obj)
                score += 1000
                continue
            serialized = _serialized_name(obj)
            if name_counts.get(serialized, 0) == 1:
                objects.append(obj)
                score += 10
        if objects:
            candidates.append((score + len(objects), stored, parsed, objects))
    if not candidates:
        raise WldError(
            "None of the selected meshes is linked to an embedded WLD template. "
            "Reimport the WLD with this add-on before exporting."
        )
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        raise WldError("More than one embedded WLD matches the selected meshes")
    _, stored, parsed, objects = candidates[0]
    return stored, parsed, objects

def tag_imported_scene(
    template: StoredTemplate,
    model_names: list[str],
    previous_object_ids: set[int],
    previous_collection_ids: set[int],
    parsed_wld: WldFile | None = None,
) -> None:
    """Tag newly imported data by physical WLD slot rather than by model name."""
    parsed = parsed_wld if parsed_wld is not None else template.parse()
    unused_by_name: dict[str, list] = {}
    for model in parsed.models:
        unused_by_name.setdefault(model.name, []).append(model)

    for collection in bpy.data.collections:
        pointer = collection.as_pointer() if hasattr(collection, "as_pointer") else id(collection)
        if pointer not in previous_collection_ids:
            collection["alias_wld_template_id"] = template.template_id
            collection["alias_wld_source_name"] = template.source_name

    for obj in bpy.data.objects:
        pointer = obj.as_pointer() if hasattr(obj, "as_pointer") else id(obj)
        if pointer in previous_object_ids:
            continue
        if getattr(obj, "type", None) == "MESH":
            model = None
            index = _model_index(obj)
            if index is not None and 0 <= index < len(parsed.models):
                model = parsed.models[index]
            if model is None:
                serialized = _serialized_name(obj)
                candidates = unused_by_name.get(serialized, [])
                if candidates:
                    model = candidates.pop(0)
            if model is not None:
                obj["alias_wld_template_id"] = template.template_id
                obj["alias_wld_source_name"] = template.source_name
                obj["alias_wld_model_index"] = int(model.index)
                obj["alias_wld_serialized_name"] = str(model.name)
                if not obj.get("alias_wld_import_object_name"):
                    obj["alias_wld_import_object_name"] = str(obj.name)
                obj["alias_wld_surface_groups_json"] = json.dumps([int(surface.mesh_group) for surface in model.surfaces])
                obj["alias_wld_surface_buckets_json"] = json.dumps([int(surface.bucket) for surface in model.surfaces])
                obj["alias_wld_surface_orders_json"] = json.dumps([int(surface.index) for surface in model.surfaces])
        elif getattr(obj, "type", None) == "ARMATURE":
            obj["alias_wld_template_id"] = template.template_id
            obj["alias_wld_source_name"] = template.source_name
            for index, name in enumerate(template.bone_names):
                bone = obj.data.bones.get(name) if getattr(obj, "data", None) is not None else None
                if bone is not None:
                    bone["alias_wld_bone_index"] = int(index)

