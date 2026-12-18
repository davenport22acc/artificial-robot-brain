"""Export an optimized browser model from the original Blender scene.

Run Blender with --background --python mazed/brain3d/build_lite.py.
The source .blend and original GLB are left untouched.
"""

import json
import struct
from pathlib import Path

import bpy

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "robot-brain.glb"
OUTPUT = HERE / "robot-brain-lite.glb"


def nodes(path):
    with path.open("rb") as stream:
        magic, version, _, size, kind = struct.unpack("<4sIIII", stream.read(20))
        if (magic, version, kind) != (b"glTF", 2, 0x4E4F534A):
            raise ValueError(f"Unexpected GLB format in {path.name}")
        return {node["name"]: node for node in json.loads(stream.read(size))["nodes"]}


def simplify_curves(curve, stride):
    # Keep every branch and its endpoints, reducing the circular bevel and
    # interior samples along each piece of the original path.
    paths = []
    for spline in curve.splines:
        if spline.type != "POLY":
            raise ValueError("Expected the polyline geometry of build_model.py")
        points = [tuple(point.co) for point in spline.points]
        selected = points[::stride]
        if selected[-1] != points[-1]:
            selected.append(points[-1])
        paths.append((selected, spline.use_cyclic_u))
    curve.splines.clear()
    curve.bevel_resolution = 0
    for points, cyclic in paths:
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for point, position in zip(spline.points, points, strict=True):
            point.co = position
        spline.use_cyclic_u = cyclic


def export():
    original_nodes = nodes(ORIGINAL)
    bpy.ops.wm.open_mainfile(filepath=str(HERE / "robot-brain.blend"))
    bpy.ops.object.select_all(action="DESELECT")
    for name in original_nodes:
        obj = bpy.data.objects[name]
        obj.select_set(True)
        if name.startswith("cortex_"):
            bpy.context.view_layer.objects.active = obj
            modifier = obj.modifiers.new("Lightweight cortical surface", "DECIMATE")
            modifier.ratio = 0.28
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        elif name.startswith("gyri_"):
            simplify_curves(obj.data, 3)
        elif name == "dendrites" or name.endswith("_synapses"):
            simplify_curves(obj.data, 2)

    bpy.ops.export_scene.gltf(
        filepath=str(OUTPUT),
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
    )
    simplified_nodes = nodes(OUTPUT)
    if simplified_nodes.keys() != original_nodes.keys():
        raise ValueError("GLB object names changed")
    cells = {f"cell_{index:03d}" for index in range(300)}
    for name in cells:
        for key in ("translation", "scale", "rotation", "matrix"):
            if simplified_nodes[name].get(key) != original_nodes[name].get(key):
                raise ValueError(f"Cell transform changed: {name}")
    print(f"Verified all 300 neuron transforms and {len(simplified_nodes)} node names.")
    print(f"Optimized GLB: {OUTPUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    export()
