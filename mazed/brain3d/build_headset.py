"""Build an illustrative Ultracortex Mark IV-style EEG headset."""

import math
from pathlib import Path

import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)


def mat(name, color, metallic=0, roughness=0.4):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    material.diffuse_color = (*color, 1)
    return material


graphite = mat("Graphite nylon", (0.18, 0.21, 0.20), 0.13, 0.52)
silver = mat("Brushed nickel", (0.56, 0.64, 0.59), 0.7, 0.29)
contact = mat("Electrode contact", (0.79, 0.60, 0.28), 0.76, 0.25)
pcb = mat("Cyton circuit board", (0.075, 0.28, 0.18), 0.25, 0.48)
black = mat("Electronic packages", (0.036, 0.043, 0.041), 0.1, 0.5)
wire = mat("Signal leads", (0.31, 0.55, 0.44), 0.16, 0.45)


def curve(name, points, radius, material):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = radius
    data.bevel_resolution = 3
    spline = data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, co in zip(spline.points, points):
        point.co = (*co, 1)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(material)
    return obj


def box(name, co, size, material):
    bpy.ops.mesh.primitive_cube_add(size=1, location=co)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bevel = obj.modifiers.new("Rounded edges", "BEVEL")
    bevel.width = min(size) * 0.19
    bevel.segments = 3
    obj.data.materials.append(material)
    return obj


def cylinder(name, co, normal, radius, depth, material):
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=24, radius=radius, depth=depth, location=co
    )
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = Vector(normal).to_track_quat("Z", "Y").to_euler()
    obj.data.materials.append(material)
    bevel = obj.modifiers.new("Machined bevel", "BEVEL")
    bevel.width = min(radius, depth) * 0.12
    bevel.segments = 2
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def dome(x, y):
    return 0.1 + 1.18 * math.sqrt(max(0, 1 - (x / 1.12) ** 2 - (y / 1.4) ** 2))


# The open printed head cage has longitudinal and transverse ribs.
for radians in [(-0.15, 2 * math.pi + 0.15)]:
    curve(
        "Lower perimeter",
        [
            (1.10 * math.cos(t), 1.37 * math.sin(t), 0.09 + 0.10 * math.cos(t * 2))
            for t in (
                radians[0] + (radians[1] - radians[0]) * i / 100 for i in range(101)
            )
        ],
        0.073,
        graphite,
    )
for x in (-0.72, 0, 0.72):
    extent = 1.38 * math.sqrt(1 - (x / 1.12) ** 2)
    curve(
        "Longitudinal lattice",
        [
            (x, y, dome(x, y))
            for y in (-extent + 2 * extent * i / 60 for i in range(61))
        ],
        0.055,
        graphite,
    )
for y in (-0.92, -0.32, 0.36, 0.91):
    extent = 1.1 * math.sqrt(1 - (y / 1.4) ** 2)
    curve(
        "Transverse lattice",
        [
            (x, y, dome(x, y))
            for x in (-extent + 2 * extent * i / 60 for i in range(61))
        ],
        0.060,
        graphite,
    )
for side in (-1, 1):
    for y in (-0.9, -0.32, 0.36):
        values = [
            (side * (0.14 + 0.82 * t), y + 0.38 * t)
            for t in (i / 35 for i in range(36))
        ]
        curve(
            "Diagonal brace", [(x, y, dome(x, y)) for x, y in values], 0.035, graphite
        )

# Electrode holders correspond to the eight Mark IV montage positions.
sites = [
    ("Fp1", -0.46, -1.02),
    ("Fp2", 0.46, -1.02),
    ("C3", -0.72, -0.10),
    ("C4", 0.72, -0.10),
    ("P7", -0.82, 0.56),
    ("P8", 0.82, 0.56),
    ("O1", -0.46, 1.02),
    ("O2", 0.46, 1.02),
]
for i, (name, x, y) in enumerate(sites):
    point = Vector((x, y, dome(x, y)))
    normal = Vector((x * 0.8, y * 0.55, (point.z - 0.1) * 0.8)).normalized()
    cylinder(name + " holder", point, normal, 0.145, 0.12, graphite)
    cylinder(name + " contact", point + normal * 0.07, normal, 0.071, 0.13, silver)
    cylinder(name + " screw", point + normal * 0.15, normal, 0.104, 0.065, contact)
    cylinder(name + " pin", point - normal * 0.12, normal, 0.032, 0.32, contact)
    end = Vector((-0.34 + i * 0.095, 1.48, 0.26))
    via = Vector((x * 0.83, y * 0.2 + 0.7, dome(x * 0.72, y * 0.18 + 0.55) + 0.09))
    curve(
        name + " lead",
        [
            tuple(
                (1 - t) ** 2 * (point + normal * 0.18)
                + 2 * (1 - t) * t * via
                + t * t * end
            )
            for t in (j / 50 for j in range(51))
        ],
        0.011,
        wire,
    )

box("Cyton rear enclosure", (0, 1.42, 0.24), (0.96, 0.17, 0.56), graphite)
box("Cyton PCB", (0, 1.53, 0.26), (0.84, 0.035, 0.46), pcb)
box("ADS1299 package", (0, 1.558, 0.25), (0.20, 0.04, 0.19), black)
for i in range(8):
    box(
        "Channel header",
        (-0.34 + i * 0.095, 1.566, 0.46),
        (0.056, 0.059, 0.072),
        contact,
    )
for i in range(12):
    box(
        "Board component",
        (-0.31 + (i % 6) * 0.12, 1.56, 0.12 + (i // 6) * 0.06),
        (0.055, 0.025, 0.03),
        silver if i % 3 == 0 else black,
    )
for side in (-1, 1):
    curve(
        "Ear reference lead",
        [
            (side * 1.05, 0.15, 0.16),
            (side * 1.14, 0.12, -0.05),
            (side * 1.17, 0.10, -0.38),
        ],
        0.016,
        wire,
    )
    box("Ear clip", (side * 1.17, 0.10, -0.42), (0.12, 0.20, 0.27), graphite)
    box("Ear contact", (side * 1.11, 0.10, -0.42), (0.045, 0.13, 0.16), contact)

objects = list(bpy.context.scene.objects)
for obj in objects:
    obj.location.z -= 0.43
bpy.ops.object.select_all(action="SELECT")
bpy.ops.export_scene.gltf(
    filepath=str(OUT / "eeg-headset.glb"), export_format="GLB", use_selection=True
)
bpy.ops.object.select_all(action="DESELECT")
scene = bpy.context.scene
scene.world = bpy.data.worlds.new("Headset studio")
scene.world.color = (0.18, 0.20, 0.18)
for location, power in [((3, -4, 5), 1100), ((-4, 2, 4), 900)]:
    bpy.ops.object.light_add(type="AREA", location=location)
    light = bpy.context.object
    light.data.energy = power
    light.data.size = 4
    light.rotation_euler = (-light.location).to_track_quat("-Z", "Y").to_euler()
bpy.ops.object.camera_add(location=(4.5, -6.5, 3.8))
camera = bpy.context.object
camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
camera.data.type = "ORTHO"
camera.data.ortho_scale = 3.8
scene.camera = camera
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "eeg-headset.blend"))
print("Exported eight-site EEG headset")
