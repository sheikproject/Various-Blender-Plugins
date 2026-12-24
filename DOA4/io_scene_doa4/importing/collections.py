"""The Blender collections an imported model is sorted into."""

import os

import bpy


# ---------------------------------------------------------------------------
# Model collections
# ---------------------------------------------------------------------------

def _child_collection(parent, name):
    """Return a collection that is actually a DIRECT child of parent.

    Blender collection datablock names are global. The old helper used
    bpy.data.collections.get(name), which meant a generic collection such as
    "Other" from another imported model could be re-used and linked into this
    model. That is what caused whole models to appear duplicated/cross-linked.
    """
    for child in parent.children:
        if child.name == name:
            return child
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


def _new_or_get_collection(name, parent):
    """Get/create a root collection by name and never reuse unrelated children."""
    for child in parent.children:
        if child.name == name:
            return child
    existing = bpy.data.collections.get(name)
    # A data-block with this name may exist elsewhere. Never link that unrelated
    # collection into this model; create a fresh collection instead.
    if existing is not None:
        col = bpy.data.collections.new(name + ".001")
        parent.children.link(col)
        return col
    col = bpy.data.collections.new(name)
    parent.children.link(col)
    return col


def _cleanup_previous_import(filename, root):
    """Remove all stale objects belonging to this source TPR, even if an older
    addon version accidentally linked them into the wrong collection.

    This is deliberately global by DOA_TPR_FILE so a contaminated "Other"
    collection from an earlier import cannot keep duplicating the model.
    """
    target = os.path.normcase(os.path.abspath(filename))
    stale = []
    for ob in list(bpy.data.objects):
        src = str(ob.get("DOA_TPR_FILE", ""))
        if src and os.path.normcase(os.path.abspath(src)) == target:
            stale.append(ob)
    for ob in stale:
        bpy.data.objects.remove(ob, do_unlink=True)


def _setup_model_collections(cleanname, include_other=False):
    root_name = "DOA4_%s" % cleanname
    root = _new_or_get_collection(root_name, bpy.context.scene.collection)

    # Rebuild the model's child collection structure using ONLY direct children
    # of this root. This prevents generic global collections from cross-linking.
    groups = {
        "high": _child_collection(root, "High Poly"),
        "low": _child_collection(root, "Low Poly"),
        "shadow": _child_collection(root, "Shadow Poly"),
        "rig": _child_collection(root, "Skeleton"),
    }
    if include_other:
        groups["other"] = _child_collection(root, "Other")
    root["DOA_COLLECTION_VERSION"] = 3
    root["DOA_MODEL_NAME"] = cleanname
    root["DOA_XEX_SHADER_HINTS"] = "NORMAL,BINORMAL,SPECULAR,TextureSampler (observed in doa4.xex strings)"
    return root, groups


def _move_object_to_collection(ob, collection):
    for old in list(ob.users_collection):
        old.objects.unlink(ob)
    collection.objects.link(ob)
