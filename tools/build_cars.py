"""Procedural Blender -> glTF-Binary car factory for racing_engine.

Builds stylized PBR cars using the exact 5-node layout expected by src/asset.rs:
  CHASSIS, WHEEL_FL, WHEEL_FR, WHEEL_RL, WHEEL_RR
Wheel node translations are axle centers in glTF Y-up space (+X forward, +Y up,
+Z right), and wheel meshes are centered on the axle with min_y = -radius.

Blender axes: +X forward, +Y left, +Z up; export_yup=True maps to glTF Y-up.

Usage:
  blender -b -P tools/build_cars.py -- muscle [output.glb]
  blender -b -P tools/build_cars.py -- all
"""

import bpy
import bmesh
import math
import os
import sys
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
PI = math.pi


# --------------------------------------------------------------------------- primitives
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, color, metallic=0.0, roughness=0.5, emission=None, emission_strength=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return m


def _finish(obj, mat, bevel=0.0, smooth_angle=35.0):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    if bevel > 0.0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
        mod.limit_method = "ANGLE"
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    if smooth_angle is not None:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_angle))
    return obj


def box(name, size, loc, mat, bevel=0.015, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return _finish(o, mat, bevel)


def cyl(name, radius, depth, loc, mat, axis="Z", verts=32, bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    o = bpy.context.active_object
    o.name = name
    if axis == "Y":
        o.rotation_euler = (PI / 2, 0.0, 0.0)
    elif axis == "X":
        o.rotation_euler = (0.0, PI / 2, 0.0)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finish(o, mat, bevel)


def loft(name, sections, mat, smooth_angle=38.0):
    """Loft a closed body shell from cross-sections: [(x, [(y, z), ...]), ...]."""
    n = len(sections[0][1])
    mesh = bpy.data.meshes.new(name + "_Mesh")
    verts = []
    for x, ring in sections:
        assert len(ring) == n
        for y, z in ring:
            verts.append((x, y, z))
    faces = []
    for s in range(len(sections) - 1):
        a, b = s * n, (s + 1) * n
        for j in range(n):
            k = (j + 1) % n
            faces.append((a + j, a + k, b + k, b + j))
    faces.append(tuple(reversed(range(n))))
    faces.append(tuple(range((len(sections) - 1) * n, len(sections) * n)))
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return _finish(obj, mat, bevel=0.0, smooth_angle=smooth_angle)


def ring(half_w, z_bot, z_top, shoulder=0.82, taper=0.0):
    """8-point symmetric cross-section in (y, z), CCW viewed from +X."""
    w = half_w - taper
    wt = half_w * shoulder - taper
    return [
        (0.0, z_bot),
        (w * 0.88, z_bot),
        (w, z_bot + (z_top - z_bot) * 0.28),
        (wt, z_top),
        (-wt, z_top),
        (-w, z_bot + (z_top - z_bot) * 0.28),
        (-w * 0.88, z_bot),
    ]


def cut_wheel_arches(body, anchors, clearance=0.055):
    """Boolean out cylindrical wheel wells along the axle (Y) direction."""
    seen = set()
    for (x, _y, z), r in anchors:
        key = (round(x, 3), round(r, 3))
        if key in seen:
            continue
        seen.add(key)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r + clearance, depth=2.8,
                                            location=(x, 0.0, z), rotation=(PI / 2, 0.0, 0.0))
        cutter = bpy.context.active_object
        cutter.name = "ArchCutter"
        bpy.context.view_layer.objects.active = body
        mod = body.modifiers.new("WheelArch", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cutter, do_unlink=True)
    return body


def arch_lip(name, anchor, radius, side_y, mat):
    """Thin arch trim around a wheel opening."""
    bpy.ops.mesh.primitive_torus_add(major_segments=28, minor_segments=8,
                                     major_radius=radius + 0.07, minor_radius=0.028,
                                     location=(anchor[0], side_y, anchor[2]),
                                     rotation=(PI / 2, 0.0, 0.0))
    o = bpy.context.active_object
    o.name = name
    return _finish(o, mat, bevel=0.0, smooth_angle=45.0)


def make_wheel(prefix, anchor, radius, width, mats, spokes=5, style="mag"):
    """Return wheel parts centered on the axle (local origin), axis along Blender Y."""
    parts = []
    tire, rim, disc, caliper, accent = mats
    parts.append(cyl(prefix + "_Tire", radius, width, (0, 0, 0), tire, axis="Y", verts=40, bevel=0.035))
    # Recessed barrel + bright outer lip so spokes remain visible.
    parts.append(cyl(prefix + "_Barrel", radius * 0.65, width * 0.72, (0, 0, 0), tire, axis="Y", verts=32))
    for face in (-1.0, 1.0):
        bpy.ops.mesh.primitive_torus_add(major_segments=28, minor_segments=8,
                                         major_radius=radius * 0.64, minor_radius=0.022,
                                         location=(0.0, face * width * 0.44, 0.0),
                                         rotation=(PI / 2, 0.0, 0.0))
        lip = bpy.context.active_object
        lip.name = f"{prefix}_Lip_{face}"
        parts.append(_finish(lip, rim, bevel=0.0, smooth_angle=45.0))
    parts.append(cyl(prefix + "_Hub", radius * 0.15, width * 1.04, (0, 0, 0), accent, axis="Y", verts=20))
    # Spokes on both faces in the XZ plane, rotated around the axle (Y).
    for face in (-1.0, 1.0):
        for s in range(spokes):
            ang = 2.0 * PI * s / spokes
            r_mid = radius * 0.36
            sx = math.cos(ang) * r_mid
            sz = math.sin(ang) * r_mid
            spoke_w = radius * (0.13 if style == "mag" else 0.08)
            parts.append(
                box(
                    f"{prefix}_Spoke{face}_{s}",
                    (radius * 0.50, width * 0.10, spoke_w),
                    (sx, face * width * 0.45, sz),
                    rim,
                    bevel=0.005,
                    rot=(0.0, -ang, 0.0),
                )
            )
    # Brake rotor and caliper offset slightly inboard toward the car center.
    side = 1.0 if anchor[1] > 0 else -1.0
    parts.append(cyl(prefix + "_Disc", radius * 0.56, 0.022, (0, -side * width * 0.18, 0), disc, axis="Y", verts=28))
    parts.append(
        box(prefix + "_Caliper", (0.09, 0.07, 0.16),
            (radius * 0.40, -side * width * 0.20, radius * 0.12), caliper, bevel=0.008)
    )
    return parts


# --------------------------------------------------------------------------- export
def join_objects(objs, name):
    objs = [o for o in objs if o and o.name in bpy.data.objects and o.type == "MESH"]
    assert objs, f"no meshes to join for {name}"
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    out.name = name
    out.data.name = name + "_Mesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if not out.data.uv_layers:
        out.data.uv_layers.new(name="UVMap")
    return out


def export_car(name, chassis_parts, wheel_specs, out_path):
    """wheel_specs: {node_name: (anchor_blender, parts)}"""
    chassis = join_objects(chassis_parts, "CHASSIS")
    keep = {chassis}
    for wname, (anchor, parts) in wheel_specs.items():
        wobj = join_objects(parts, wname)
        wobj.location = anchor
        keep.add(wobj)
    bpy.context.view_layer.update()

    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in keep:
        o.select_set(True)
    bpy.context.view_layer.objects.active = chassis

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_materials="EXPORT",
        export_normals=True,
        export_texcoords=True,
        export_cameras=False,
        export_lights=False,
        use_selection=True,
    )
    for node in [chassis] + [w[1] for w in []]:
        pass
    print("EXPORT", name, out_path, os.path.getsize(out_path), "bytes")
    print("  CHASSIS verts", len(chassis.data.vertices), "mats", len(chassis.data.materials))
    for wname, (anchor, _) in wheel_specs.items():
        obj = bpy.data.objects[wname]
        ys = [v.co.z for v in obj.data.vertices]
        print(" ", wname, "anchor", tuple(round(c, 3) for c in anchor),
              "radius", round(-min(ys), 3), "verts", len(obj.data.vertices))


def preview(car_name, out_png):
    """Render a 3/4 preview of the assembled car with EEVEE (best effort)."""
    bpy.ops.object.camera_add(location=(6.2, -5.6, 3.0))
    cam = bpy.context.active_object
    direction = Vector((0.0, 0.0, 0.60)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    bpy.ops.object.light_add(type="SUN", location=(4.0, -3.0, 8.0))
    sun = bpy.context.active_object
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(35), math.radians(20), math.radians(25))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 500
    scene.render.resolution_percentage = 100
    scene.render.filepath = out_png
    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.04, 0.06, 0.10, 1.0)
    bpy.ops.render.render(write_still=True)
    print("PREVIEW", out_png)


# --------------------------------------------------------------------------- muscle car
def build_muscle():
    """1970s American muscle coupe: long hood, boxy flared quarters, ducktail."""
    reset_scene()
    paint = material("MAT_MusclePaint", (0.52, 0.045, 0.035), metallic=0.55, roughness=0.22)
    stripe = material("MAT_MuscleStripe", (0.02, 0.022, 0.026), metallic=0.15, roughness=0.35)
    carbon = material("MAT_MuscleMatte", (0.025, 0.027, 0.032), metallic=0.10, roughness=0.62)
    chrome = material("MAT_MuscleChrome", (0.80, 0.83, 0.88), metallic=0.95, roughness=0.14)
    glass = material("MAT_MuscleGlass", (0.025, 0.045, 0.065), metallic=0.20, roughness=0.08)
    head = material("MAT_MuscleHeadlight", (0.95, 0.94, 0.85), metallic=0.0, roughness=0.15,
                    emission=(0.85, 0.88, 0.78), emission_strength=1.4)
    tail = material("MAT_MuscleTailRed", (0.75, 0.02, 0.02), metallic=0.0, roughness=0.20,
                    emission=(1.0, 0.04, 0.02), emission_strength=1.6)
    amber = material("MAT_MuscleAmber", (0.90, 0.35, 0.02), metallic=0.0, roughness=0.25,
                     emission=(0.9, 0.32, 0.02), emission_strength=0.6)
    tire = material("MAT_MuscleTire", (0.022, 0.023, 0.026), metallic=0.0, roughness=0.86)
    rim = material("MAT_MuscleRim", (0.68, 0.70, 0.74), metallic=0.92, roughness=0.22)
    disc = material("MAT_MuscleDisc", (0.32, 0.33, 0.35), metallic=0.85, roughness=0.38)
    caliper = material("MAT_MuscleCaliper", (0.70, 0.05, 0.04), metallic=0.35, roughness=0.35)

    front_x, rear_x = 1.42, -1.43
    half_track = 0.86
    r_front, r_rear = 0.36, 0.38
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    chassis = []
    # Main body shell: long flat hood, muscular haunches, short rear deck.
    chassis.append(loft("M_Body", [
        (2.48, ring(0.88, 0.30, 0.74, shoulder=0.88)),
        (2.30, ring(0.97, 0.24, 0.86, shoulder=0.90)),
        (1.45, ring(1.02, 0.24, 0.96, shoulder=0.90)),
        (0.75, ring(1.00, 0.24, 1.00, shoulder=0.88)),
        (-0.20, ring(0.98, 0.24, 1.04, shoulder=0.88)),
        (-1.05, ring(1.05, 0.24, 1.06, shoulder=0.90)),
        (-1.65, ring(1.06, 0.24, 1.04, shoulder=0.90)),
        (-2.35, ring(0.96, 0.30, 0.92, shoulder=0.88)),
        (-2.48, ring(0.90, 0.36, 0.86, shoulder=0.86)),
    ], paint))
    # Cabin / greenhouse: fastback-ish roof with a steep rear window.
    chassis.append(loft("M_Cabin", [
        (0.72, [(0, 0.96), (0.78, 0.96), (0.74, 1.08), (-0.74, 1.08), (-0.78, 0.96)]),
        (0.10, [(0, 1.00), (0.76, 1.00), (0.66, 1.42), (-0.66, 1.42), (-0.76, 1.00)]),
        (-0.75, [(0, 1.02), (0.76, 1.02), (0.64, 1.42), (-0.64, 1.42), (-0.76, 1.02)]),
        (-1.35, [(0, 1.04), (0.78, 1.04), (0.66, 1.34), (-0.66, 1.34), (-0.78, 1.04)]),
        (-1.60, [(0, 1.04), (0.76, 1.04), (0.62, 1.08), (-0.62, 1.08), (-0.76, 1.04)]),
    ], glass))
    # Roof panel over the glass.
    chassis.append(box("M_Roof", (1.50, 1.28, 0.05), (-0.32, 0.0, 1.40), paint, bevel=0.02))
    # Twin hood scoops and a raised cowl.
    for sy in (-0.34, 0.34):
        chassis.append(box(f"M_Scoop_{sy}", (0.68, 0.34, 0.11), (1.42, sy, 1.00), paint, bevel=0.02))
        chassis.append(box(f"M_ScoopInlet_{sy}", (0.06, 0.26, 0.07), (1.77, sy, 1.00), carbon, bevel=0.005))
    # Dual racing stripes along the centerline.
    for sy in (-0.13, 0.13):
        chassis.append(box(f"M_Stripe_{sy}", (3.60, 0.16, 0.012), (0.35, sy, 1.045), stripe, bevel=0.0))
    # Front splitter / grille / round headlights.
    chassis.append(box("M_FrontSplitter", (0.24, 1.94, 0.07), (2.46, 0.0, 0.28), carbon, bevel=0.01))
    chassis.append(box("M_Grille", (0.08, 1.10, 0.30), (2.47, 0.0, 0.55), carbon, bevel=0.015))
    chassis.append(box("M_GrilleBar", (0.04, 1.04, 0.03), (2.51, 0.0, 0.55), chrome, bevel=0.005))
    for sy in (-0.78, 0.78):
        chassis.append(cyl(f"M_Headlight_{sy}", 0.125, 0.07, (2.41, sy, 0.67), head, axis="X", verts=24, bevel=0.01))
        chassis.append(cyl(f"M_HeadBezel_{sy}", 0.14, 0.035, (2.39, sy, 0.67), chrome, axis="X", verts=24))
        chassis.append(box(f"M_TurnSignal_{sy}", (0.06, 0.22, 0.07), (2.45, sy * 0.82, 0.42), amber, bevel=0.01))
    # Rear ducktail spoiler + tail light panel + dual exhausts.
    chassis.append(box("M_Ducktail", (0.34, 1.86, 0.09), (-2.36, 0.0, 1.02), paint, bevel=0.02,
                       rot=(0.0, math.radians(-8), 0.0)))
    chassis.append(box("M_TailPanel", (0.08, 1.76, 0.24), (-2.47, 0.0, 0.68), carbon, bevel=0.01))
    for sy in (-0.62, 0.62):
        chassis.append(box(f"M_TailLight_{sy}", (0.05, 0.42, 0.13), (-2.51, sy, 0.70), tail, bevel=0.01))
    chassis.append(box("M_RearBumper", (0.18, 1.96, 0.10), (-2.48, 0.0, 0.36), chrome, bevel=0.02))
    for sy in (-0.42, 0.42):
        chassis.append(cyl(f"M_Exhaust_{sy}", 0.07, 0.18, (-2.52, sy, 0.30), chrome, axis="X", verts=20))
    # Side mirrors and rocker panels.
    for sy in (-1.0, 1.0):
        chassis.append(box(f"M_Rocker_{sy}", (2.30, 0.12, 0.10), (0.0, sy, 0.25), carbon, bevel=0.01))
        chassis.append(box(f"M_Mirror_{sy}", (0.16, 0.20, 0.10), (0.56, sy * 1.06, 1.12), paint, bevel=0.02))
    # Cut real wheel wells and add subtle arch trim.
    cut_wheel_arches(chassis[0], [(anchor, r_front if "F" in name else r_rear)
                                  for name, anchor in anchors.items()])
    for name, anchor in anchors.items():
        r = r_front if "F" in name else r_rear
        chassis.append(arch_lip(f"M_Arch_{name}", anchor, r, 0.995 if anchor[1] > 0 else -0.995, paint))

    wheel_specs = {}
    for wname, anchor in anchors.items():
        r = r_front if "F" in wname else r_rear
        w = 0.29 if "F" in wname else 0.34
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, w,
                                                 (tire, rim, disc, caliper, chrome), spokes=5, style="mag"))
    return "muscle", chassis, wheel_specs


# --------------------------------------------------------------------------- sport sedan
def build_sedan():
    """4-door JDM sport sedan: upright greenhouse, carbon hood, subtle lip wing."""
    reset_scene()
    paint = material("MAT_SedanPaint", (0.52, 0.62, 0.76), metallic=0.68, roughness=0.22)
    carbon = material("MAT_SedanCarbon", (0.030, 0.033, 0.038), metallic=0.25, roughness=0.42)
    trim = material("MAT_SedanTrim", (0.07, 0.075, 0.085), metallic=0.55, roughness=0.35)
    glass = material("MAT_SedanGlass", (0.025, 0.045, 0.065), metallic=0.20, roughness=0.08)
    head = material("MAT_SedanHeadlight", (0.92, 0.95, 1.0), metallic=0.0, roughness=0.12,
                    emission=(0.85, 0.92, 1.0), emission_strength=1.4)
    tail = material("MAT_SedanTailRed", (0.72, 0.02, 0.03), metallic=0.0, roughness=0.20,
                    emission=(1.0, 0.04, 0.03), emission_strength=1.4)
    tire = material("MAT_SedanTire", (0.022, 0.023, 0.026), metallic=0.0, roughness=0.86)
    rim = material("MAT_SedanRim", (0.72, 0.60, 0.32), metallic=0.90, roughness=0.24)
    disc = material("MAT_SedanDisc", (0.32, 0.33, 0.35), metallic=0.85, roughness=0.38)
    caliper = material("MAT_SedanCaliper", (0.08, 0.30, 0.75), metallic=0.35, roughness=0.35)

    front_x, rear_x = 1.36, -1.39
    half_track = 0.83
    r = 0.34
    anchors = {
        "WHEEL_FL": (front_x, half_track, r),
        "WHEEL_FR": (front_x, -half_track, r),
        "WHEEL_RL": (rear_x, half_track, r),
        "WHEEL_RR": (rear_x, -half_track, r),
    }
    chassis = []
    # Main three-box body with a crisp shoulder line.
    chassis.append(loft("S_Body", [
        (2.34, ring(0.86, 0.24, 0.76, shoulder=0.90)),
        (2.18, ring(0.94, 0.22, 0.84, shoulder=0.92)),
        (1.30, ring(0.96, 0.22, 0.90, shoulder=0.92)),
        (0.60, ring(0.95, 0.22, 0.92, shoulder=0.92)),
        (-0.60, ring(0.95, 0.22, 0.94, shoulder=0.92)),
        (-1.35, ring(0.96, 0.22, 0.94, shoulder=0.92)),
        (-2.15, ring(0.92, 0.24, 0.88, shoulder=0.90)),
        (-2.34, ring(0.86, 0.28, 0.82, shoulder=0.88)),
    ], paint))
    # Upright 4-door greenhouse with B-pillar.
    chassis.append(loft("S_Cabin", [
        (0.84, [(0, 0.90), (0.80, 0.90), (0.76, 1.02), (-0.76, 1.02), (-0.80, 0.90)]),
        (0.58, [(0, 0.92), (0.78, 0.92), (0.70, 1.42), (-0.70, 1.42), (-0.78, 0.92)]),
        (-0.72, [(0, 0.94), (0.78, 0.94), (0.70, 1.42), (-0.70, 1.42), (-0.78, 0.94)]),
        (-1.28, [(0, 0.94), (0.78, 0.94), (0.66, 1.22), (-0.66, 1.22), (-0.78, 0.94)]),
        (-1.48, [(0, 0.92), (0.78, 0.92), (0.74, 0.98), (-0.74, 0.98), (-0.78, 0.92)]),
    ], glass))
    chassis.append(box("S_Roof", (1.42, 1.40, 0.05), (-0.08, 0.0, 1.42), paint, bevel=0.02))
    for sy in (-0.75, 0.75):
        chassis.append(box(f"S_BPillar_{sy}", (0.10, 0.06, 0.50), (-0.10, sy, 1.18), trim, bevel=0.01))
        chassis.append(box(f"S_Mirror_{sy}", (0.14, 0.18, 0.09), (0.62, sy * 1.10, 1.08), paint, bevel=0.02))
        chassis.append(box(f"S_Rocker_{sy}", (2.20, 0.10, 0.10), (0.0, sy * 1.05, 0.24), trim, bevel=0.01))
        # Door handles
        for dx in (0.35, -0.62):
            chassis.append(box(f"S_Handle_{sy}_{dx}", (0.16, 0.03, 0.04), (dx, sy * 1.02, 0.87), trim, bevel=0.005))
    # Carbon hood with central vent.
    chassis.append(box("S_Hood", (1.22, 1.42, 0.025), (1.55, 0.0, 0.92), carbon, bevel=0.01))
    chassis.append(box("S_HoodVent", (0.36, 0.52, 0.03), (1.48, 0.0, 0.945), trim, bevel=0.005))
    # Front bumper, splitter, headlights.
    chassis.append(box("S_Splitter", (0.22, 1.88, 0.06), (2.34, 0.0, 0.22), carbon, bevel=0.01))
    chassis.append(box("S_Grille", (0.07, 1.06, 0.24), (2.33, 0.0, 0.52), trim, bevel=0.01))
    for sy in (-0.72, 0.72):
        chassis.append(box(f"S_Headlight_{sy}", (0.07, 0.38, 0.14), (2.32, sy, 0.70), head, bevel=0.015))
    # Rear lip wing, tail lights, twin exhausts.
    chassis.append(box("S_Wing", (0.24, 1.78, 0.05), (-2.26, 0.0, 1.02), carbon, bevel=0.01,
                       rot=(0.0, math.radians(-6), 0.0)))
    chassis.append(box("S_TailPanel", (0.06, 1.74, 0.20), (-2.34, 0.0, 0.68), trim, bevel=0.01))
    for sy in (-0.62, 0.62):
        chassis.append(box(f"S_TailLight_{sy}", (0.05, 0.42, 0.12), (-2.37, sy, 0.70), tail, bevel=0.01))
    for sy in (-0.48, 0.48):
        chassis.append(cyl(f"S_Exhaust_{sy}", 0.055, 0.14, (-2.37, sy, 0.28), trim, axis="X", verts=18))

    cut_wheel_arches(chassis[0], [(anchor, r) for anchor in anchors.values()])
    for name, anchor in anchors.items():
        chassis.append(arch_lip(f"S_Arch_{name}", anchor, r, 0.955 if anchor[1] > 0 else -0.955, paint))

    wheel_specs = {}
    for wname, anchor in anchors.items():
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, 0.25,
                                                 (tire, rim, disc, caliper, rim), spokes=6, style="sport"))
    return "sedan", chassis, wheel_specs


# --------------------------------------------------------------------------- bosozoku
def build_bosozoku():
    """Bosozoku JDM street coupe: long nose, giant trunk wing, vertical pipes."""
    reset_scene()
    paint = material("MAT_BosoPaint", (0.42, 0.08, 0.52), metallic=0.60, roughness=0.20)
    accent = material("MAT_BosoAccent", (0.95, 0.55, 0.04), metallic=0.35, roughness=0.30)
    carbon = material("MAT_BosoCarbon", (0.025, 0.027, 0.032), metallic=0.25, roughness=0.42)
    chrome = material("MAT_BosoChrome", (0.82, 0.85, 0.90), metallic=0.96, roughness=0.12)
    glass = material("MAT_BosoGlass", (0.02, 0.04, 0.06), metallic=0.20, roughness=0.08)
    head = material("MAT_BosoHeadlight", (0.95, 0.96, 0.90), metallic=0.0, roughness=0.12,
                    emission=(0.9, 0.95, 0.85), emission_strength=1.5)
    tail = material("MAT_BosoTailRed", (0.80, 0.02, 0.03), metallic=0.0, roughness=0.20,
                    emission=(1.0, 0.03, 0.02), emission_strength=1.8)
    tire = material("MAT_BosoTire", (0.020, 0.021, 0.024), metallic=0.0, roughness=0.88)
    rim = material("MAT_BosoRim", (0.78, 0.58, 0.20), metallic=0.92, roughness=0.20)
    disc = material("MAT_BosoDisc", (0.32, 0.33, 0.35), metallic=0.85, roughness=0.38)
    caliper = material("MAT_BosoCaliper", (0.95, 0.35, 0.02), metallic=0.35, roughness=0.35)

    front_x, rear_x = 1.50, -1.38
    half_track = 0.90
    r_front, r_rear = 0.34, 0.36
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    chassis = []
    # Extended nose + low fastback cabin.
    chassis.append(loft("B_Body", [
        (2.62, ring(0.84, 0.20, 0.66, shoulder=0.88)),
        (2.40, ring(0.96, 0.18, 0.78, shoulder=0.90)),
        (1.50, ring(1.00, 0.18, 0.88, shoulder=0.90)),
        (0.65, ring(0.98, 0.18, 0.94, shoulder=0.88)),
        (-0.35, ring(0.98, 0.18, 0.98, shoulder=0.88)),
        (-1.25, ring(1.04, 0.18, 1.00, shoulder=0.90)),
        (-2.15, ring(0.96, 0.20, 0.92, shoulder=0.88)),
        (-2.42, ring(0.86, 0.24, 0.84, shoulder=0.86)),
    ], paint))
    chassis.append(loft("B_Cabin", [
        (0.62, [(0, 0.92), (0.76, 0.92), (0.72, 1.04), (-0.72, 1.04), (-0.76, 0.92)]),
        (0.05, [(0, 0.94), (0.74, 0.94), (0.64, 1.36), (-0.64, 1.36), (-0.74, 0.94)]),
        (-0.80, [(0, 0.96), (0.74, 0.96), (0.62, 1.36), (-0.62, 1.36), (-0.74, 0.96)]),
        (-1.45, [(0, 0.98), (0.76, 0.98), (0.62, 1.16), (-0.62, 1.16), (-0.76, 0.98)]),
        (-1.70, [(0, 0.98), (0.74, 0.98), (0.68, 1.02), (-0.68, 1.02), (-0.74, 0.98)]),
    ], glass))
    chassis.append(box("B_Roof", (1.45, 1.26, 0.04), (-0.38, 0.0, 1.36), paint, bevel=0.02))
    # Bolt-on wide over-fenders around each wheel.
    for name, (x, y, z) in anchors.items():
        r = r_front if "F" in name else r_rear
        side = 1.0 if y > 0 else -1.0
        chassis.append(box(f"B_Fender_{name}", (0.92, 0.20, 0.42), (x, side * 1.02, z + 0.36),
                           paint, bevel=0.06))
        chassis.append(box(f"B_FenderLip_{name}", (0.86, 0.05, 0.06), (x, side * 1.11, z + 0.16),
                           carbon, bevel=0.01))
    # Deep front splitter + canards + long hood vents.
    chassis.append(box("B_Splitter", (0.36, 2.08, 0.06), (2.60, 0.0, 0.16), carbon, bevel=0.01))
    for sy in (-0.98, 0.98):
        chassis.append(box(f"B_Canard_{sy}", (0.22, 0.06, 0.14), (2.42, sy, 0.34), carbon,
                           bevel=0.01, rot=(0.0, 0.0, math.radians(12 if sy > 0 else -12))))
    chassis.append(box("B_Grille", (0.08, 1.16, 0.26), (2.60, 0.0, 0.46), carbon, bevel=0.01))
    for sy in (-0.70, 0.70):
        chassis.append(box(f"B_Headlight_{sy}", (0.08, 0.38, 0.12), (2.58, sy, 0.64), head, bevel=0.015))
    for sy in (-0.28, 0.28):
        chassis.append(box(f"B_HoodVent_{sy}", (0.44, 0.28, 0.03), (1.85, sy, 0.91), carbon, bevel=0.005))
    # Signature oversized high-mount trunk wing with twin struts and endplates.
    for sy in (-0.52, 0.52):
        chassis.append(box(f"B_WingStrut_{sy}", (0.10, 0.06, 0.76), (-2.26, sy, 1.28), carbon, bevel=0.01))
    chassis.append(box("B_GiantWing", (0.48, 2.02, 0.06), (-2.32, 0.0, 1.68), paint, bevel=0.02,
                       rot=(0.0, math.radians(14), 0.0)))
    chassis.append(box("B_WingBlade", (0.16, 1.98, 0.03), (-2.12, 0.0, 1.62), accent, bevel=0.005,
                       rot=(0.0, math.radians(14), 0.0)))
    for sy in (-1.02, 1.02):
        chassis.append(box(f"B_WingEndplate_{sy}", (0.54, 0.04, 0.36), (-2.32, sy, 1.70), carbon, bevel=0.01))
    # Vertical takeyari exhaust pipes + tail lamps + side skirts.
    for sy in (-0.82, -0.64, 0.64, 0.82):
        chassis.append(cyl(f"B_Takeyari_{sy}", 0.048, 0.72, (-2.30, sy, 0.86), chrome, axis="Z", verts=18))
    chassis.append(box("B_TailPanel", (0.06, 1.70, 0.20), (-2.42, 0.0, 0.62), carbon, bevel=0.01))
    for sy in (-0.60, 0.60):
        chassis.append(box(f"B_TailLight_{sy}", (0.05, 0.40, 0.11), (-2.45, sy, 0.64), tail, bevel=0.01))
    for sy in (-1.05, 1.05):
        chassis.append(box(f"B_Skirt_{sy}", (2.40, 0.14, 0.12), (0.08, sy, 0.20), accent, bevel=0.01))
        chassis.append(box(f"B_Mirror_{sy}", (0.16, 0.20, 0.09), (0.52, sy * 1.06, 1.14), carbon, bevel=0.02))

    cut_wheel_arches(chassis[0], [(anchor, r_front if "F" in name else r_rear)
                                  for name, anchor in anchors.items()])
    wheel_specs = {}
    for wname, anchor in anchors.items():
        r = r_front if "F" in wname else r_rear
        w = 0.28 if "F" in wname else 0.34
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, w,
                                                 (tire, rim, disc, caliper, chrome), spokes=6, style="sport"))
    return "bosozoku", chassis, wheel_specs


BUILDERS = {
    "muscle": build_muscle,
    "sedan": build_sedan,
    "bosozoku": build_bosozoku,
}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    targets = argv or ["muscle"]
    if "all" in targets:
        targets = list(BUILDERS.keys())
    preview_path = os.environ.get("CAR_PREVIEW")
    for key in targets:
        name, chassis, wheels = BUILDERS[key]()
        out = os.path.join(ASSETS, name + ".glb")
        if len(argv) > 1 and argv[0] != "all" and argv[1].lower().endswith(".glb"):
            out = os.path.abspath(argv[1])
        export_car(name, chassis, wheels, out)
        if preview_path:
            preview(name, preview_path.replace("{car}", name))


if __name__ == "__main__":
    main()
