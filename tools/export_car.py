"""Export a Blender scene as a glTF-Binary ready for a real-time renderer.

Produces exactly five named mesh nodes:
  CHASSIS, WHEEL_FL, WHEEL_FR, WHEEL_RL, WHEEL_RR

Blender axes: +X forward, +Y left, +Z up.
glTF export_yup mapping -> +X forward, +Y up, +Z right (left = -Z).
Wheel node translations carry the axle centers straight from the Blender wheel roots.

Usage (open the .blend with Blender, pass the optional output path after `--`):
  blender -b path/to/scene.blend -P tools/export_car.py -- vehicles/zenith_r/car.glb
"""

import bpy
import os
import sys
from mathutils import Matrix

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(args[0]) if args else os.path.join(REPO, "vehicles", "zenith_r", "car.glb")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

scene = bpy.context.scene
scene.frame_set(1)

root = bpy.data.objects.get("ZENITH_R_SUPERCAR")
if root:
    root.animation_data_clear()
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.location = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)

# Flatten procedural shader links to constant Principled BSDF factors so glTF
# exports clean baseColorFactor / metallicFactor / roughnessFactor / emissiveFactor.
for mat in bpy.data.materials:
    if not mat.use_nodes:
        continue
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        continue
    if mat.name == "MAT_CarbonWeave":
        bsdf.inputs["Base Color"].default_value = (0.014, 0.016, 0.020, 1.0)
    for name in ("Base Color", "Metallic", "Roughness", "Emission Color",
                 "Emission Strength", "Normal", "Coat Weight", "Coat Roughness"):
        inp = bsdf.inputs.get(name)
        if inp and inp.is_linked:
            for link in list(inp.links):
                nt.links.remove(link)

CAR_COLLS = ("CAR_Body", "CAR_Details", "CAR_Wheels")
car_objs = []
for cname in CAR_COLLS:
    if cname in bpy.data.collections:
        car_objs.extend(o for o in bpy.data.collections[cname].objects if o.type == "MESH")

CAR_NAMES = [o.name for o in car_objs]

# Break parenting while preserving world transforms, so joining is predictable.
for o in car_objs:
    mw = o.matrix_world.copy()
    o.parent = None
    o.matrix_world = mw
bpy.context.view_layer.update()


def ensure_uv(obj):
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")


def bake_world(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def join_objects(objs, name):
    objs = [o for o in objs if o.name in bpy.data.objects and o.type == "MESH"]
    assert objs, f"no meshes to join for {name}"
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    out.name = name
    out.data.name = name + "_Mesh"
    bake_world(out)
    ensure_uv(out)
    return out


# Map wheel parts to corners; brake calipers stay attached to the chassis.
CORNERS = {
    "WHEEL_FL": "WHEEL_Front_L",
    "WHEEL_FR": "WHEEL_Front_R",
    "WHEEL_RL": "WHEEL_Rear_L",
    "WHEEL_RR": "WHEEL_Rear_R",
}

wheel_names = set()
wheel_results = {}
for out_name, prefix in CORNERS.items():
    root_empty = bpy.data.objects.get(prefix + "_ROOT")
    assert root_empty is not None, f"missing {prefix}_ROOT"
    anchor = root_empty.matrix_world.translation.copy()
    part_names = {n for n in CAR_NAMES
                  if n.startswith(prefix + "_") and "Caliper" not in n}
    parts = [bpy.data.objects[n] for n in sorted(part_names) if bpy.data.objects.get(n)]
    joined = join_objects(parts, out_name)
    # Move vertices into axle-centered local space; object location = axle center.
    joined.data.transform(Matrix.Translation(-anchor))
    joined.location = anchor
    joined.rotation_euler = (0.0, 0.0, 0.0)
    joined.scale = (1.0, 1.0, 1.0)
    wheel_names.update(part_names)
    wheel_results[out_name] = (anchor, joined)
    bpy.context.view_layer.update()

chassis_parts = [bpy.data.objects[n] for n in CAR_NAMES
                 if n not in wheel_names and bpy.data.objects.get(n)]
chassis = join_objects(chassis_parts, "CHASSIS")
chassis.location = (0.0, 0.0, 0.0)
chassis.rotation_euler = (0.0, 0.0, 0.0)
chassis.scale = (1.0, 1.0, 1.0)
bpy.context.view_layer.update()

# Remove everything not part of the five export objects.
keep = {chassis} | {o for _, o in wheel_results.values()}
for o in list(bpy.data.objects):
    if o not in keep:
        bpy.data.objects.remove(o, do_unlink=True)

# Report exact export geometry.
for name, obj in [("CHASSIS", chassis)] + [(k, v[1]) for k, v in wheel_results.items()]:
    ys = [v.co.y for v in obj.data.vertices]
    print("EXPORT_NODE", name,
          "loc", tuple(round(x, 4) for x in obj.location),
          "verts", len(obj.data.vertices),
          "polys", len(obj.data.polygons),
          "local_y", (round(min(ys), 4), round(max(ys), 4)),
          "mats", len(obj.data.materials))

bpy.ops.object.select_all(action="DESELECT")
for o in keep:
    o.select_set(True)
bpy.context.view_layer.objects.active = chassis

bpy.ops.export_scene.gltf(
    filepath=OUT,
    export_format="GLB",
    export_yup=True,
    export_apply=False,
    export_materials="EXPORT",
    export_normals=True,
    export_texcoords=True,
    export_cameras=False,
    export_lights=False,
    export_extras=True,
    use_selection=True,
)
print("EXPORT_DONE", OUT, os.path.getsize(OUT), "bytes")
