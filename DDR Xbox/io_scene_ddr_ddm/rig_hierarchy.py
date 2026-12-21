"""Hierarchy reconstruction helpers for DDR Ultramix and DDR Universe skeletons.

DDM skinning stores global inverse-bind matrices and shader palette slots, but
not a parent index.  The game can render with global matrices alone.  Blender,
however, needs useful parent links and sensible bone lengths for an editable
armature.  This module reconstructs a display/control hierarchy from the bone
names used throughout Ultramix 1-4, then connects any remaining custom/prop
bones spatially without changing their stored global bind transforms.
"""
from __future__ import annotations

import math
import re
from typing import Iterable, Sequence


def normalize_name(value: str) -> str:
    return "".join(ch for ch in value.casefold() if ch.isalnum())


def _side(value: str) -> str | None:
    raw = value.casefold().replace("-", "_").replace(" ", "_")
    norm = normalize_name(value)
    if "left" in norm or raw.startswith("l_") or re.search(r"(^|_)l($|_|\d)", raw):
        return "L"
    if "right" in norm or raw.startswith("r_") or re.search(r"(^|_)r($|_|\d)", raw):
        return "R"
    # UM1 suffix convention: Knee_L, Clav_L1, Wrist_R2, etc.
    if re.search(r"_l(?:\d+)?$", raw):
        return "L"
    if re.search(r"_r(?:\d+)?$", raw):
        return "R"
    if norm.endswith(("left", "leftend")):
        return "L"
    if norm.endswith(("right", "rightend")):
        return "R"
    return None


# Candidate parents are ordered.  The first existing name wins.  This covers
# every shipped humanoid naming family plus the smaller audience/prop rigs.
_PARENT_CANDIDATES: dict[str, tuple[str, ...]] = {
    # UM1 / UM2 centre chain.
    "spinelow": ("root",),
    "spine": ("spinelow", "hips", "mhip", "root"),
    "sternum": ("spine",),
    "neck1": ("neck", "sternum", "spine2", "mchest", "up"),
    "neck2": ("neck1", "neck"),
    "head": ("neck2", "neck1", "mneck2", "mneck", "neck", "audiencem"),
    "afrobone": ("head",),
    "afroend": ("afrobone",),
    "headend": ("head",),
    # UM3 centre chain.
    "mhip": ("mroot",),
    "mspine": ("mhip", "mroot"),
    "mchest": ("mspine",),
    "mneck": ("mchest",),
    "mneck2": ("mneck",),
    "mhead": ("mneck2", "mneck"),
    "mhair": ("mhead",),
    # UM4 centre chain.
    "spine1": ("spine",),
    "spine2": ("spine1",),
    "neck": ("spine2", "up", "mchest"),
    # Early alternate skeleton.
    "upp": ("ctr",),
    "up": ("upp", "ctr"),
    "hair": ("head",),
    # UM1 / UM2 left leg.
    "hipldum": ("root", "spinelow"),
    "legl": ("hipldum", "root"),
    "kneel": ("legl", "lleg", "leftupleg"),
    "anklel": ("kneel", "lknee", "leftleg"),
    "toel": ("anklel", "lankle", "leftfoot"),
    "toelendsite": ("toel",),
    # UM1 / UM2 right leg.
    "hiprdum": ("root", "spinelow"),
    "legr": ("hiprdum", "root"),
    "kneer": ("legr", "rknee", "rightupleg"),
    "ankler": ("kneer", "rankle", "rightleg"),
    "toer": ("ankler", "rankle", "rightfoot"),
    "toerendsite": ("toer",),
    # UM1 / UM2 left arm.
    "clavl1": ("sternum", "mchest", "spine2"),
    "clavl2": ("clavl1",),
    "shoulderl": ("clavl2", "clavl1"),
    "elbowl": ("shoulderl", "lshoulderhalf", "lshouldertwistlocke"),
    "wristl": ("elbowl",),
    "wristl2": ("wristl",),
    "wristlend": ("wristl2", "wristl"),
    # UM1 / UM2 right arm.
    "clavr1": ("sternum", "mchest", "spine2"),
    "clavr2": ("clavr1",),
    "shoulderr": ("clavr2", "clavr1"),
    "elbowr": ("shoulderr", "rshoulderhalf", "rshouldertwistlocke"),
    "wristr": ("elbowr",),
    "wristr2": ("wristr",),
    "wristrend": ("wristr2", "wristr"),
    # UM3 left arm.
    "lclavicle": ("mchest",),
    "lshoulder": ("lclavicle",),
    "lshouldertwistlocke": ("lshoulder",),
    "lshoulderhalf": ("lshouldertwistlocke", "lshoulder"),
    "lelbow": ("lshoulderhalf", "lshouldertwistlocke", "lshoulder"),
    "lwrist": ("lelbow",),
    # UM3 right arm.
    "rclavicle": ("mchest",),
    "rshoulder": ("rclavicle",),
    "rshouldertwistlocke": ("rshoulder",),
    "rshoulderhalf": ("rshouldertwistlocke", "rshoulder"),
    "relbow": ("rshoulderhalf", "rshouldertwistlocke", "rshoulder"),
    "rwrist": ("relbow",),
    # UM3 legs.
    "lleg": ("mhip", "mroot"),
    "lknee": ("lleg",),
    "lankle": ("lknee",),
    "ltoe": ("lankle",),
    "rleg": ("mhip", "mroot"),
    "rknee": ("rleg",),
    "rankle": ("rknee",),
    "rtoe": ("rankle",),
    # Mini character end joints.
    "joint24": ("lwrist",),
    "joint23": ("rwrist",),
    "joint21": ("ltoe",),
    "joint22": ("rtoe",),
    # UM4 left arm.
    "leftshoulder": ("spine2",),
    "leftarm": ("leftshoulder",),
    "leftarmtwistlocked": ("leftarm",),
    "leftarmhalf": ("leftarmtwistlocked", "leftarm"),
    "leftforearm": ("leftarmhalf", "leftarm", "leftarmtwistlocked"),
    "leftforearmroll": ("leftforearm",),
    "lefthand": ("leftforearmroll", "leftforearm"),
    # UM4 right arm.
    "rightshoulder": ("spine2",),
    "rightarm": ("rightshoulder",),
    "rightarmtwistlocked": ("rightarm",),
    "rightarmhalf": ("rightarmtwistlocked", "rightarm"),
    "rightforearm": ("rightarmhalf", "rightarm", "rightarmtwistlocked"),
    "rightforearmroll": ("rightforearm",),
    "righthand": ("rightforearmroll", "rightforearm"),
    # UM4 legs.
    "leftupleg": ("hips", "ctr"),
    "leftleg": ("leftupleg",),
    "leftlegroll": ("leftleg",),
    "leftfoot": ("leftlegroll", "leftleg", "leftlowleg"),
    "leftfootindex1": ("leftfoot",),
    "leftuplegtwistlocked": ("leftupleg",),
    "rightupleg": ("hips", "ctr"),
    "rightleg": ("rightupleg",),
    "rightlegroll": ("rightleg",),
    "rightfoot": ("rightlegroll", "rightleg", "rightlowleg"),
    "rightfootindex1": ("rightfoot",),
    "rightuplegtwistlocked": ("rightupleg",),
    # Early alternate arms and legs.
    "leftshltop": ("up",),
    "leftshl": ("leftshltop",),
    "leftuparm": ("leftshl",),
    "leftlowarm": ("leftuparm",),
    "leftwrist": ("leftlowarm",),
    "leftupleg": ("hips", "ctr"),
    "leftlowleg": ("leftupleg",),
    "lpantbone": ("leftlowleg", "leftfoot"),
    "rightshltop": ("up",),
    "rightshl": ("rightshltop",),
    "rightuparm": ("rightshl",),
    "rightlowarm": ("rightuparm",),
    "rightwrist": ("rightlowarm",),
    "rightuplegz": ("ctr",),
    "rightlowleg": ("rightuplegz", "rightupleg"),
    "rightfootb": ("rightlowleg",),
    # Breasts and accessories.
    "breastleft": ("sternum", "mchest", "spine2"),
    "breastleftend": ("breastleft",),
    "breastright": ("sternum", "mchest", "spine2"),
    "breastrightend": ("breastright",),
    "lbreast": ("mchest", "spine2"),
    "lbreasttip": ("lbreast",),
    "rbreast": ("mchest", "spine2"),
    "rbreasttip": ("rbreast",),
    "mtiea": ("spine2",),
    "mtietip": ("mtiea",),
    "lwinglower1a": ("spine2",),
    "lwinglower2a": ("lwinglower1a",),
    "rwinglower1a": ("spine2",),
    "rwinglower2a": ("rwinglower1a",),
    "lskirttip": ("mhip", "hips"),
    "rskirttip": ("mhip", "hips"),
    "mfrontskirttip": ("mhip", "hips"),
    "mbackskirttip": ("mhip", "hips"),
    "lskirt1a": ("hips",),
    "lskirt1c": ("lskirt1a",),
    "lskirt1tip": ("lskirt1c",),
    "lskirt3a": ("hips",),
    "lskirt3c": ("lskirt3a",),
    "lskirt3tip": ("lskirt3c",),
    "lskirt5a": ("hips",),
    "lskirt5c": ("lskirt5a",),
    "lskirt5tip": ("lskirt5c",),
    "rskirt1a": ("hips",),
    "rskirt1c": ("rskirt1a",),
    "rskirt1tip": ("rskirt1c",),
    "rskirt3a": ("hips",),
    "rskirt3c": ("rskirt3a",),
    "rskirt3tip": ("rskirt3c",),
    "rskirt5a": ("hips",),
    "rskirt5c": ("rskirt5a",),
    "rskirt5tip": ("rskirt5c",),
    # Universe centre/front/back hair chains.
    "mfronthairroot": ("head",),
    "mfronthairknota": ("mfronthairroot",),
    "mfronthairknotb": ("mfronthairknota",),
    "mfronthairtip": ("mfronthairknotb",),
    "mbackhairroot": ("head",),
    "mbackhairknota": ("mbackhairroot",),
    "mbackhairknotb": ("mbackhairknota",),
    "mbackhairtip": ("mbackhairknotb",),
    "lsidehairknota": ("lsidehairroot",),
    "lsidehairknotb": ("lsidehairknota",),
    "rsidehairknota": ("rsidehairroot",),
    "rsidehairknotb": ("rsidehairknota",),
    # Universe tie chain.
    "mtieb": ("mtiea",),
    "mtiec": ("mtieb",),
    "mtietip": ("mtiec", "mtiea"),
    "lsidehairroot": ("head", "mhead"),
    "lsidehairknot1": ("lsidehairroot",),
    "lsidehairtip": ("lsidehairknotb", "lsidehairknot1", "lsidehairroot"),
    "rsidehairroot": ("head", "mhead"),
    "rsidehairknot1": ("rsidehairroot",),
    "rsidehairtip": ("rsidehairknotb", "rsidehairknot1", "rsidehairroot"),
    # Audience rigs.
    "audiencem": ("audiencebase",),
    "audiencelshoulder1": ("audiencem",),
    "audiencelshoulder2": ("audiencem",),
    "joint3": ("audiencelshoulder1", "joint2"),
    "joint5": ("audiencelshoulder2", "joint4"),
    # Linear props.
    "beam03": ("beamroot",),
    "beam04": ("beam03",),
    "beam05": ("beam04",),
    "beam06": ("beam05",),
    "beam07": ("beam06",),
    "beam08": ("beam07",),
    "speaker2": ("speaker1",),
    "speaker3": ("speaker2",),
    "speaker4": ("speaker3",),
    "speaker5": ("speaker4",),
}

_ROOT_PRIORITY = (
    "root", "mroot", "hips", "ctr", "audiencebase", "beamroot",
    "speaker1", "joint1", "mhip", "spinelow", "upp", "up",
)

# Preferred child determines the visible tail direction for branching bones.
_CHILD_PRIORITY: dict[str, tuple[str, ...]] = {
    "root": ("spinelow", "spine", "legl", "legr"),
    "mroot": ("mhip", "mspine"),
    "hips": ("spine", "leftupleg", "rightupleg"),
    "ctr": ("upp", "up", "leftupleg", "rightuplegz"),
    "spinelow": ("spine",),
    "spine": ("sternum", "spine1", "mchest"),
    "spine1": ("spine2",),
    "spine2": ("neck",),
    "head": ("mfronthairroot", "mbackhairroot", "lsidehairroot", "rsidehairroot"),
    "leftarm": ("leftforearm", "leftarmhalf", "leftarmtwistlocked"),
    "leftforearm": ("leftforearmroll", "lefthand"),
    "leftforearmroll": ("lefthand",),
    "rightarm": ("rightforearm", "rightarmhalf", "rightarmtwistlocked"),
    "rightforearm": ("rightforearmroll", "righthand"),
    "rightforearmroll": ("righthand",),
    "leftleg": ("leftlegroll", "leftfoot"),
    "leftlegroll": ("leftfoot",),
    "rightleg": ("rightlegroll", "rightfoot"),
    "rightlegroll": ("rightfoot",),
    "sternum": ("neck1",),
    "mhip": ("mspine",),
    "mspine": ("mchest",),
    "mchest": ("mneck",),
    "mneck": ("mneck2", "mhead"),
    "mneck2": ("mhead",),
    "neck": ("neck1", "head"),
    "neck1": ("head", "neck2"),
    "neck2": ("head",),
    "up": ("neck",),
    "upp": ("up",),
}


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _find_index(index_by_name: dict[str, int], candidates: Iterable[str]) -> int | None:
    for candidate in candidates:
        result = index_by_name.get(normalize_name(candidate))
        if result is not None:
            return result
    return None


def _generic_parent_candidates(norm: str) -> tuple[str, ...]:
    candidates: list[str] = []

    # Universe fingers are five parallel A->B->C->Tip chains. A naïve spatial
    # fallback happily linked Finger1Tip to Finger2B, which made the armature
    # resemble a wicker basket. Resolve these names before generic suffix rules.
    finger = re.fullmatch(r"([lr])finger([1-5])(a|b|c|tip)", norm)
    if finger:
        side, digit, segment = finger.groups()
        prefix = f"{side}finger{digit}"
        if segment == "a":
            candidates.append("lefthand" if side == "l" else "righthand")
        elif segment == "b":
            candidates.append(prefix + "a")
        elif segment == "c":
            candidates.append(prefix + "b")
        else:
            candidates.append(prefix + "c")
        return tuple(candidates)

    for suffix in ("endsite", "end", "tip"):
        if norm.endswith(suffix) and len(norm) > len(suffix):
            candidates.append(norm[:-len(suffix)])
    match = re.fullmatch(r"(.+?)(\d+)", norm)
    if match:
        prefix, number_text = match.groups()
        number = int(number_text)
        if number > 1:
            # Keep zero padding when present, then try the plain integer form.
            candidates.append(prefix + str(number - 1).zfill(len(number_text)))
            candidates.append(prefix + str(number - 1))
    return tuple(dict.fromkeys(candidates))


def _has_cycle(parents: Sequence[int | None]) -> bool:
    for start in range(len(parents)):
        seen: set[int] = set()
        current: int | None = start
        while current is not None:
            if current in seen:
                return True
            seen.add(current)
            current = parents[current]
    return False


def infer_parent_indices(names: Sequence[str], positions: Sequence[Sequence[float]]) -> list[int | None]:
    """Return an acyclic parent index for every bone.

    Named rules reconstruct the known DDR rigs.  Any disconnected custom bones
    are attached component-by-component using a side-aware minimum-distance
    edge, producing a readable tree without altering global bind matrices.
    """
    count = len(names)
    if count != len(positions):
        raise ValueError("names and positions must have the same length")
    if not count:
        return []

    normalized = [normalize_name(name) for name in names]
    index_by_name: dict[str, int] = {}
    for index, norm in enumerate(normalized):
        index_by_name.setdefault(norm, index)

    parents: list[int | None] = [None] * count
    for child, norm in enumerate(normalized):
        candidates = _PARENT_CANDIDATES.get(norm, ()) + _generic_parent_candidates(norm)
        parent = _find_index(index_by_name, candidates)
        if parent is not None and parent != child:
            parents[child] = parent

    root = _find_index(index_by_name, _ROOT_PRIORITY)
    if root is None:
        # Central bone is the least bad root for anonymous prop rigs.
        centroid = [sum(float(p[axis]) for p in positions) / count for axis in range(3)]
        root = min(range(count), key=lambda i: _distance(positions[i], centroid))
    parents[root] = None

    # Remove any accidental cycle from an unusual duplicate naming set.
    if _has_cycle(parents):
        for child in range(count):
            visited: set[int] = set()
            current: int | None = child
            while current is not None:
                if current in visited:
                    parents[current] = None
                    break
                visited.add(current)
                current = parents[current]
        parents[root] = None

    def component_root(index: int) -> int:
        seen: set[int] = set()
        current = index
        while parents[current] is not None and current not in seen:
            seen.add(current)
            current = int(parents[current])
        return current

    # Attach disconnected components to the main tree.  This is effectively a
    # component-level Prim tree and handles custom props/joints not covered by
    # the shipped naming conventions.
    while True:
        main_nodes = {i for i in range(count) if component_root(i) == root}
        if len(main_nodes) == count:
            break
        component_roots = sorted({component_root(i) for i in range(count) if i not in main_nodes})
        best: tuple[float, int, int] | None = None
        for component in component_roots:
            comp_nodes = [i for i in range(count) if component_root(i) == component]
            comp_side = _side(names[component])
            for child_candidate in comp_nodes:
                child_side = _side(names[child_candidate]) or comp_side
                for target in main_nodes:
                    target_side = _side(names[target])
                    penalty = 0.0
                    if child_side and target_side and child_side != target_side:
                        penalty = max(1.0, _distance(positions[child_candidate], positions[target])) * 4.0
                    score = _distance(positions[child_candidate], positions[target]) + penalty
                    # Attach the component root, not an interior node, to keep
                    # its explicit internal chain intact.
                    candidate = (score, component, target)
                    if best is None or candidate < best:
                        best = candidate
        if best is None:
            break
        _, component, target = best
        if component == root:
            break
        parents[component] = target

    if _has_cycle(parents):
        raise ValueError("internal error: inferred hierarchy contains a cycle")
    return parents


def children_from_parents(parents: Sequence[int | None]) -> list[list[int]]:
    children: list[list[int]] = [[] for _ in parents]
    for child, parent in enumerate(parents):
        if parent is not None:
            children[int(parent)].append(child)
    return children


def preferred_child_index(parent_index: int, names: Sequence[str], positions: Sequence[Sequence[float]],
                          parents: Sequence[int | None]) -> int | None:
    children = children_from_parents(parents)[parent_index]
    if not children:
        return None
    norm_parent = normalize_name(names[parent_index])
    priorities = _CHILD_PRIORITY.get(norm_parent, ())
    by_norm = {normalize_name(names[index]): index for index in children}
    for candidate in priorities:
        result = by_norm.get(normalize_name(candidate))
        if result is not None:
            return result

    parent_side = _side(names[parent_index])
    def key(index: int):
        child_side = _side(names[index])
        side_penalty = 1 if parent_side and child_side and parent_side != child_side else 0
        centre_penalty = 1 if parent_side is None and child_side is not None else 0
        return (side_penalty, centre_penalty, _distance(positions[parent_index], positions[index]), index)
    return min(children, key=key)


def tail_target_index(parent_index: int, names: Sequence[str], positions: Sequence[Sequence[float]],
                      parents: Sequence[int | None], epsilon: float = 1e-7) -> int | None:
    """Return a descendant with a non-zero offset for the visible bone tail."""
    current = preferred_child_index(parent_index, names, positions, parents)
    visited = {parent_index}
    while current is not None and current not in visited:
        visited.add(current)
        if _distance(positions[parent_index], positions[current]) > epsilon:
            return current
        current = preferred_child_index(current, names, positions, parents)
    return None
