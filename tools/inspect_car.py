"""Studio inspection renders for a vehicle GLB (QC for model quality).

Imports one car.glb into an empty scene, adds a studio (backdrop, 3-point
lighting, world gradient), and renders the standard QC views:
front, rear, left side, front three-quarter, rear three-quarter, top.

Usage:
  blender -b -P tools/inspect_car.py -- vehicles/muscle/car.glb out_dir [view ...]
Views: front rear side threeq rear_threeq top (default: all)
Env: INSPECT_RES=1280x720  INSPECT_SAMPLES=32  INSPECT_ENGINE=EEVEE|CYCLES
"""

import bpy
import math
import os
import sys
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(args) < 2:
    print("usage: blender -b -P tools/inspect_car.py -- <car.glb> <out_dir> [views...]")
    sys.exit(1)
GLB = os.path.abspath(args[0])
OUT_DIR = os.path.abspath(args[1])
VIEWS = args[2:] or ["front", "rear", "side", "threeq", "rear_threeq", "top"]
os.makedirs(OUT_DIR, exist_ok=True)

RES = os.environ.get("INSPECT_RES", "1280x720")
RES_X, RES_Y = (int(v) for v in RES.lower().split("x"))
SAMPLES = int(os.environ.get("INSPECT_SAMPLES", "32"))
ENGINE = os.environ.get("INSPECT_ENGINE", "EEVEE").upper()

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# --------------------------------------------------------------------------- import
bpy.ops.import_scene.gltf(filepath=GLB)
meshes = [o for o in scene.objects if o.type == "MESH"]
if not meshes:
    print("ERROR: no meshes in", GLB)
    sys.exit(2)

# Bounding box of the whole car (world space).
mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
tri_count = 0
for o in meshes:
    for corner in o.bound_box:
        w = o.matrix_world @ Vector(corner)
        mins = Vector((min(mins.x, w.x), min(mins.y, w.y), min(mins.z, w.z)))
        maxs = Vector((max(maxs.x, w.x), max(maxs.y, w.y), max(maxs.z, w.z)))
    o.data.calc_loop_triangles()
    tri_count += len(o.data.loop_triangles)
center = (mins + maxs) * 0.5
size = maxs - mins
print(f"INSPECT {os.path.basename(GLB)}: {len(meshes)} meshes, {tri_count} tris, "
      f"bbox X[{mins.x:.2f},{maxs.x:.2f}] Y[{mins.y:.2f},{maxs.y:.2f}] Z[{mins.z:.2f},{maxs.z:.2f}]")

# --------------------------------------------------------------------------- studio
# Ground / backdrop.
bpy.ops.mesh.primitive_plane_add(size=120.0, location=(0.0, 0.0, mins.z - 0.001))
floor = bpy.context.active_object
floor.name = "QC_Floor"
fm = bpy.data.materials.new("QC_FloorMat")
fm.use_nodes = True
fb = next(n for n in fm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
fb.inputs["Base Color"].default_value = (0.045, 0.048, 0.055, 1.0)
fb.inputs["Roughness"].default_value = 0.42
fb.inputs["Metallic"].default_value = 0.0
floor.data.materials.append(fm)

world = bpy.data.worlds.new("QC_World")
scene.world = world
world.use_nodes = True
wn = world.node_tree
bg = next(n for n in wn.nodes if n.type == "BACKGROUND")
bg.inputs["Color"].default_value = (0.10, 0.12, 0.16, 1.0)
bg.inputs["Strength"].default_value = 0.9


def area_light(name, loc, target, size, power, color=(1.0, 1.0, 1.0)):
    bpy.ops.object.light_add(type="AREA", location=loc)
    light = bpy.context.active_object
    light.name = name
    light.data.shape = "RECTANGLE"
    light.data.size = size
    light.data.size_y = size * 0.45
    light.data.energy = power
    light.data.color = color
    d = Vector(target) - Vector(loc)
    light.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return light


c = (center.x, center.y, center.z + 0.2)
area_light("QC_Key", (5.5, -4.0, 5.0), c, 5.0, 1400.0, (1.0, 0.97, 0.93))
area_light("QC_Fill", (2.0, 5.5, 3.0), c, 6.0, 600.0, (0.86, 0.92, 1.0))
area_light("QC_Rim", (-6.0, 1.5, 3.5), c, 4.0, 1100.0, (1.0, 0.95, 0.9))
# Long overhead strip for a clean highlight along the hood/roof.
area_light("QC_Strip", (0.0, 0.0, 6.5), c, 7.0, 500.0, (1.0, 1.0, 1.0))

# Camera.
bpy.ops.object.camera_add()
cam = bpy.context.active_object
cam.name = "QC_Cam"
cam.data.lens = 52.0
scene.camera = cam

# Render settings.
if ENGINE == "CYCLES":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = True
else:
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = eng
            break
        except Exception:
            continue
    try:
        scene.eevee.taa_render_samples = SAMPLES
    except Exception:
        pass
    try:
        scene.eevee.use_raytracing = True
        scene.eevee.ray_tracing_options.resolution_scale = "1"
    except Exception:
        pass
scene.render.resolution_x = RES_X
scene.render.resolution_y = RES_Y
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.render.image_settings.file_format = "PNG"
try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass

# Standard QC views: (azimuth from +X toward +Y in degrees, elevation, distance, target offset z)
DIST = max(size.x, size.y) * 1.55 + 1.2
TARGET = Vector((center.x, center.y, center.z * 0.92 + 0.05))
VIEW_DEFS = {
    "front": (0.0, 8.0, DIST, 0.0),        # straight ahead of the nose
    "rear": (180.0, 8.0, DIST, 0.0),       # straight behind
    "side": (90.0, 6.0, DIST, 0.0),        # driver side profile (+Y left)
    "threeq": (38.0, 16.0, DIST, 0.0),     # front three-quarter
    "rear_threeq": (142.0, 18.0, DIST, 0.0),  # rear three-quarter
    "top": (60.0, 74.0, DIST * 1.15, 0.0), # elevated top view
}

for view in VIEWS:
    az, el, dist, _ = VIEW_DEFS[view]
    a, e = math.radians(az), math.radians(el)
    loc = TARGET + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * dist
    cam.location = loc
    cam.rotation_euler = (TARGET - loc).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(OUT_DIR, f"{view}.png")
    bpy.ops.render.render(write_still=True)
    print("QC_VIEW", view, scene.render.filepath)
