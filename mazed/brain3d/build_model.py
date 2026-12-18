"""Build the schematic robot brain in Blender from the public-trained checkpoint.

Run from the repository root with Blender --background --python this_file.py.
The positions are illustrative, while every soma has its actual circuit index.
"""

import math
import random
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RANDOM = random.Random(44)
TAU = math.tau

# The 300 cell indices are defined in brain/circuits.py.
GROUPS = (
    (0, 40, (-0.62, 0.62, -0.37), (0.50, 0.18, 0.09)),
    (40, 80, (-0.64, -0.65, 0.16), (0.95, 0.30, 0.08)),
    (80, 140, (-0.23, -0.04, 0.22), (1.0, 0.10, 0.035)),
    (140, 170, (0.48, 0.00, 0.60), (0.80, 0.57, 0.23)),
    (170, 220, (0.64, 0.67, 0.20), (0.87, 0.31, 0.17)),
    (220, 240, (0.02, 0.17, -0.49), (1.0, 0.77, 0.35)),
    (240, 260, (0.58, -0.66, 0.22), (1.0, 0.68, 0.45)),
    (260, 280, (0.59, -0.86, -0.12), (1.0, 0.37, 0.20)),
    (280, 300, (0.38, -0.45, -0.44), (0.83, 0.48, 0.30)),
)


def material(name, color, metallic=0.0, roughness=0.32, emission=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, alpha)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Emission Color"].default_value = (*color, 1)
    shader.inputs["Emission Strength"].default_value = emission
    shader.inputs["Alpha"].default_value = alpha
    mat.diffuse_color = (*color, alpha)
    return mat


def cortex_point(side, theta, phi, offset=0):
    # Wavy cortical plates in a bilateral, elongated brain silhouette.
    wave = (
        0.037 * math.sin(15 * phi + 8 * math.sin(3 * theta))
        + 0.042 * math.cos(21 * theta + 2.8 * math.sin(4 * phi))
        + 0.025 * math.sin(6 * phi - 13 * theta)
    )
    radius = 1 + wave + offset
    sx = math.sin(theta) * math.cos(phi)
    sy = math.sin(theta) * math.sin(phi)
    x = side * max(0.048, 0.69 + radius * 0.74 * sx)
    y = radius * 1.49 * sy
    z = radius * 0.99 * math.cos(theta) + 0.10 - 0.12 * sy
    return x, y, z


def shell(side, mat):
    rows, cols = 90, 144
    vertices = [
        cortex_point(side, math.pi * i / rows, TAU * j / cols)
        for i in range(rows + 1)
        for j in range(cols)
    ]
    faces = [
        (
            i * cols + j,
            i * cols + (j + 1) % cols,
            (i + 1) * cols + (j + 1) % cols,
            (i + 1) * cols + j,
        )
        for i in range(rows)
        for j in range(cols)
    ]
    if side < 0:
        faces = [f[::-1] for f in faces]
    mesh = bpy.data.meshes.new("Cortical surface")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(f"cortex_{side:+d}", mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(mat)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return obj


def paths(name, segments, thickness, mat):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = thickness
    curve.bevel_resolution = 2
    for points in segments:
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for p, xyz in zip(spline.points, points):
            p.co = (*xyz, 1)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    curve.materials.append(mat)
    return obj


def quadratic(start, end, bow, count=10):
    start, end = Vector(start), Vector(end)
    control = (start + end) / 2 + Vector(bow)
    return [
        tuple((1 - t) ** 2 * start + 2 * (1 - t) * t * control + t * t * end)
        for t in (i / (count - 1) for i in range(count))
    ]


bpy.ops.wm.read_factory_settings(use_empty=True)
cortex = material(
    "Smoky transparent cortex", (0.37, 0.064, 0.024), 0.4, 0.26, 0.0, 0.25
)
folds = material("Copper cortical folds", (0.72, 0.21, 0.075), 0.65, 0.32, 0.05)
axon = material("Excitatory axons", (0.70, 0.25, 0.07), 0.55, 0.35, 0.08)
inhibitory = material("Inhibitory axons", (0.36, 0.14, 0.07), 0.4, 0.4)
dendrite = material("Fine dendrites", (0.75, 0.39, 0.17), 0.55, 0.38)
for side in (-1, 1):
    shell(side, cortex)
    ribbons = []
    for band in range(1, 17):
        latitude = math.pi * band / 17
        ribbon = [
            cortex_point(
                side,
                latitude
                + 0.065 * math.sin(phi * 5 + band * 1.7)
                + 0.045 * math.sin(phi * 9 - band * 0.9),
                phi,
                0.008,
            )
            for phi in (TAU * i / 220 for i in range(221))
        ]
        ribbons.append(ribbon)
    paths(f"gyri_{side:+d}", ribbons, 0.014, folds)

# Create an individually addressable soma for every actual circuit cell.
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.037)
template = bpy.context.object
base_mesh = template.data
for poly in base_mesh.polygons:
    poly.use_smooth = True
positions = []
branches = []
for first, last, center, color in GROUPS:
    cell_mat = material(f"Population {first:03d}", color, 0.25, 0.27, 0.23)
    mesh = base_mesh.copy()
    mesh.materials.append(cell_mat)
    for cell in range(first, last):
        while True:
            local = Vector(
                (RANDOM.uniform(-1, 1), RANDOM.uniform(-1, 1), RANDOM.uniform(-1, 1))
            )
            if local.length <= 1:
                break
        point = Vector(center) + Vector(
            (local.x * 0.32, local.y * 0.34, local.z * 0.24)
        )
        positions.append(tuple(point))
        obj = bpy.data.objects.new(f"cell_{cell:03d}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = point
        if cell % 5 == 4:
            obj.scale = (0.75, 0.75, 0.75)
        for _ in range(2):
            tip = point + 0.09 * Vector(
                (RANDOM.uniform(-1, 1), RANDOM.uniform(-1, 1), RANDOM.uniform(-1, 1))
            )
            branches.append(quadratic(point, tip, (0.012, -0.014, 0.015), 5))
bpy.data.objects.remove(template, do_unlink=True)
paths("dendrites", branches, 0.0045, dendrite)

# Render a deterministic subset of real nonzero synapses from the checkpoint.
with np.load(ROOT / "data/emotion/brain.npz", allow_pickle=False) as checkpoint:
    weights = checkpoint["weights"]
positive, negative = [], []
for cell, point in enumerate(positions):
    candidates = np.flatnonzero(weights[cell]).tolist()
    for target in RANDOM.sample(candidates, min(2, len(candidates))):
        bow = (
            RANDOM.uniform(-0.2, 0.2),
            RANDOM.uniform(-0.2, 0.2),
            RANDOM.uniform(-0.22, 0.22),
        )
        segment = quadratic(point, positions[target], bow)
        (positive if weights[cell, target] > 0 else negative).append(segment)
paths("excitatory_synapses", positive, 0.006, axon)
paths("inhibitory_synapses", negative, 0.005, inhibitory)

# Save a usable Blender scene with studio lighting and export the geometry.
objects = list(bpy.context.scene.objects)
bpy.ops.object.select_all(action="DESELECT")
for obj in objects:
    obj.select_set(True)
bpy.ops.export_scene.gltf(
    filepath=str(OUT / "robot-brain.glb"),
    export_format="GLB",
    use_selection=True,
    export_materials="EXPORT",
)


def aim(obj, point):
    obj.rotation_euler = (
        (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


def area(name, location, energy, color, size):
    bpy.ops.object.light_add(type="AREA", location=location)
    light = bpy.context.object
    light.name = name
    light.data.energy = energy
    light.data.color = color
    light.data.shape = "DISK"
    light.data.size = size
    aim(light, (0, 0, 0))


area("Warm key", (4, -4, 5), 1100, (1.0, 0.64, 0.32), 4)
area("Ivory rim", (-3, 3, 4), 1300, (1.0, 0.91, 0.69), 3)
area("Red fill", (2, 4, -1), 650, (1.0, 0.12, 0.045), 3)
bpy.ops.object.camera_add(location=(4.5, -6.5, 3.8))
camera = bpy.context.object
aim(camera, (0, 0, 0))
camera.data.type = "ORTHO"
camera.data.ortho_scale = 4.65
scene = bpy.context.scene
scene.camera = camera
scene.render.resolution_x = 1200
scene.render.resolution_y = 900
scene.world = bpy.data.worlds.new("Oxblood studio")
scene.world.color = (0.12, 0.035, 0.015)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "robot-brain.blend"))
print(
    f"Exported {len(positions)} indexed cells, {len(positive) + len(negative)} sampled synapses"
)
