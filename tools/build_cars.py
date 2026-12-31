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
VEHICLES = os.path.join(ROOT, "vehicles")
PI = math.pi


# --------------------------------------------------------------------------- primitives
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material(name, color, metallic=0.0, roughness=0.5, emission=None, emission_strength=1.0,
             coat=0.0, coat_roughness=0.08):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    # Real automotive clear coat; exported as KHR_materials_clearcoat.
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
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
        mod.segments = 3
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


def torus(name, major_radius, minor_radius, loc, mat, scale=(1.0, 1.0, 1.0), rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_torus_add(major_segments=40, minor_segments=10,
                                     major_radius=major_radius, minor_radius=minor_radius,
                                     location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return _finish(o, mat, bevel=0.0, smooth_angle=45.0)


def rod(name, p1, p2, radius, mat):
    """Cylinder between two points (suspension wishbones, wing pylons, halo struts)."""
    a, b = Vector(p1), Vector(p2)
    mid = (a + b) * 0.5
    length = (b - a).length
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=radius, depth=length, location=mid)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference((b - a).normalized())
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return _finish(o, mat, bevel=0.0, smooth_angle=30.0)


def seam_loop(prefix, points, radius, mat):
    """Closed dark panel-gap loop in 3D (door shut lines, decklid outlines)."""
    parts = []
    for i in range(len(points)):
        a, b = points[i], points[(i + 1) % len(points)]
        parts.append(rod(f"{prefix}_Seam{i}", a, b, radius, mat))
    return parts


def slat_row(prefix, start, count, spacing, size, mat, axis="z", rot=(0.0, 0.0, 0.0)):
    """Repeated thin vent/grille slats offset along X or Z."""
    parts = []
    for i in range(count):
        loc = list(start)
        loc[0 if axis == "x" else 2] += spacing * i
        parts.append(box(f"{prefix}_Slat{i}", size, tuple(loc), mat, bevel=0.004, rot=rot))
    return parts


def fastener_row(prefix, positions, mat, radius=0.018):
    """Small side-facing fasteners/bolts (axis along Y)."""
    return [cyl(f"{prefix}_Bolt{i}", radius, 0.028, pos, mat, axis="Y", verts=12)
            for i, pos in enumerate(positions)]


def add_road_car_details(prefix, chassis, anchors, seam_mat, bright_mat, *,
                         side_y, door_x, sill_z, shoulder_z,
                         hood_front, hood_rear, hood_z_front, hood_z_rear,
                         grille_x, grille_z, light_z,
                         fuel_x=None, antenna_x=None, antenna_z=1.45,
                         rear_door_x=None):
    """Hard-surface detailing shared by the road cars: shut lines, handles,
    hood/deck seams, pins, grille slats, projector lamps, fuel cap, antenna."""
    for side in (-1.0, 1.0):
        y = side * side_y
        # Door shut line(s)
        door_xs = [door_x[0], door_x[1]]
        if rear_door_x is not None:
            door_xs = [door_x[0], door_x[1], rear_door_x]
        for dx in door_xs:
            chassis.append(rod(f"{prefix}_DoorSeam_{side}_{dx}", (dx, y, sill_z), (dx, y, shoulder_z),
                               0.008, seam_mat))
        chassis.append(rod(f"{prefix}_DoorTop_{side}", (door_xs[0], y, shoulder_z),
                           (door_xs[-1], y, shoulder_z), 0.008, seam_mat))
        # Handles centered on each door.
        handle_xs = [door_x[0] - 0.28]
        if rear_door_x is not None:
            handle_xs.append((door_x[1] + rear_door_x) * 0.5)
        for hx in handle_xs:
            chassis.append(box(f"{prefix}_Handle_{side}_{hx}", (0.17, 0.045, 0.035),
                               (hx, y + side * 0.012, shoulder_z - 0.09), bright_mat, bevel=0.008))
        # Hood and decklid shut lines following the top surface.
        for hy in (-0.60, 0.60):
            chassis.append(rod(f"{prefix}_HoodSeam_{side}_{hy}",
                               (hood_front, hy, hood_z_front), (hood_rear, hy, hood_z_rear),
                               0.007, seam_mat))
        # Hood pins.
        for px, pz in ((hood_front + 0.12, hood_z_front), (hood_rear - 0.08, hood_z_rear)):
            chassis.append(cyl(f"{prefix}_HoodPin_{side}_{px}", 0.022, 0.025,
                               (px, side * 0.52, pz + 0.012), bright_mat, axis="Z", verts=10))
        if fuel_x is not None:
            chassis.append(cyl(f"{prefix}_FuelCap_{side}", 0.055, 0.025,
                               (fuel_x, y + side * 0.006, shoulder_z - 0.04), bright_mat,
                               axis="Y", verts=20))
    # Grille slats and projector lamp internals.
    chassis.extend(slat_row(f"{prefix}_Grille", (grille_x, 0.0, grille_z - 0.07), 4, 0.055,
                            (0.035, 0.92, 0.022), seam_mat, axis="z"))
    for li, ly in enumerate((-0.52, -0.20, 0.20, 0.52)):
        chassis.append(cyl(f"{prefix}_Projector{li}", 0.045, 0.045,
                           (grille_x + 0.03, ly, light_z), bright_mat, axis="X", verts=16))
    # Shark-fin antenna.
    if antenna_x is not None:
        chassis.append(box(f"{prefix}_Antenna", (0.22, 0.025, 0.12), (antenna_x, 0.0, antenna_z),
                           seam_mat, bevel=0.008))
    return chassis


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
    # Lug nuts on both faces.
    for face in (-1.0, 1.0):
        for s in range(5):
            ang = 2.0 * PI * s / 5.0 + 0.31
            parts.append(cyl(f"{prefix}_Lug{face}_{s}", radius * 0.045, width * 0.10,
                             (math.cos(ang) * radius * 0.24, face * width * 0.50,
                              math.sin(ang) * radius * 0.24), accent, axis="Y", verts=10))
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
    paint = material("MAT_MusclePaint", (0.52, 0.045, 0.035), metallic=0.35, roughness=0.30,
                     coat=1.0, coat_roughness=0.06)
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
    add_road_car_details("M", chassis, anchors, carbon, chrome,
                         side_y=1.02, door_x=(0.65, -0.75), sill_z=0.38, shoulder_z=0.82,
                         hood_front=2.10, hood_rear=0.70, hood_z_front=0.90, hood_z_rear=1.005,
                         grille_x=2.51, grille_z=0.55, light_z=0.67,
                         fuel_x=-1.85, antenna_x=-0.90, antenna_z=1.50)
    chassis.extend(slat_row("M_DeckVent", (-1.95, 0.0, 0.97), 5, 0.11,
                            (0.05, 0.72, 0.025), carbon, axis="x"))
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
    paint = material("MAT_SedanPaint", (0.52, 0.62, 0.76), metallic=0.35, roughness=0.32,
                     coat=1.0, coat_roughness=0.08)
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
    add_road_car_details("S", chassis, anchors, trim, trim,
                         side_y=0.96, door_x=(0.55, -0.05), sill_z=0.38, shoulder_z=0.84,
                         hood_front=2.00, hood_rear=0.85, hood_z_front=0.945, hood_z_rear=0.945,
                         grille_x=2.37, grille_z=0.52, light_z=0.70,
                         fuel_x=-1.75, antenna_x=-0.65, antenna_z=1.50,
                         rear_door_x=-0.85)
    chassis.append(box("S_Badge", (0.035, 0.24, 0.07), (2.375, 0.0, 0.52), paint, bevel=0.006))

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
    paint = material("MAT_BosoPaint", (0.42, 0.08, 0.52), metallic=0.35, roughness=0.28,
                     coat=1.0, coat_roughness=0.07)
    accent = material("MAT_BosoAccent", (0.95, 0.55, 0.04), metallic=0.30, roughness=0.30, coat=0.7, coat_roughness=0.08)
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
    add_road_car_details("B", chassis, anchors, carbon, chrome,
                         side_y=1.00, door_x=(0.55, -0.75), sill_z=0.38, shoulder_z=0.82,
                         hood_front=2.25, hood_rear=0.65, hood_z_front=0.81, hood_z_rear=0.95,
                         grille_x=2.64, grille_z=0.46, light_z=0.64,
                         fuel_x=-1.80, antenna_x=-0.95, antenna_z=1.44)
    chassis.extend(fastener_row("B_Wing", [(-2.32, 1.045, 1.62), (-2.32, 1.045, 1.78),
                                           (-2.32, -1.045, 1.62), (-2.32, -1.045, 1.78)], chrome))

    cut_wheel_arches(chassis[0], [(anchor, r_front if "F" in name else r_rear)
                                  for name, anchor in anchors.items()])
    wheel_specs = {}
    for wname, anchor in anchors.items():
        r = r_front if "F" in wname else r_rear
        w = 0.28 if "F" in wname else 0.34
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, w,
                                                 (tire, rim, disc, caliper, chrome), spokes=6, style="sport"))
    return "bosozoku", chassis, wheel_specs


# --------------------------------------------------------------------------- formula 1
def build_f1():
    """Open-wheel single seater: exposed wheels, halo, wings, floor and diffuser."""
    reset_scene()
    paint = material("MAT_F1Paint", (0.02, 0.28, 0.55), metallic=0.25, roughness=0.25,
                     coat=0.9, coat_roughness=0.05)
    accent = material("MAT_F1Accent", (0.95, 0.32, 0.03), metallic=0.30, roughness=0.26, coat=0.8, coat_roughness=0.06)
    carbon = material("MAT_F1Carbon", (0.018, 0.021, 0.027), metallic=0.30, roughness=0.42)
    floor_mat = material("MAT_F1Floor", (0.030, 0.033, 0.040), metallic=0.20, roughness=0.55)
    glass = material("MAT_F1Visor", (0.015, 0.030, 0.045), metallic=0.45, roughness=0.08)
    tire = material("MAT_F1Tire", (0.016, 0.017, 0.020), metallic=0.0, roughness=0.78)
    rim = material("MAT_F1Rim", (0.10, 0.11, 0.13), metallic=0.75, roughness=0.30)
    disc = material("MAT_F1Disc", (0.42, 0.43, 0.46), metallic=0.80, roughness=0.35)
    caliper = material("MAT_F1Caliper", (0.95, 0.28, 0.02), metallic=0.35, roughness=0.35)
    rain_light = material("MAT_F1RainLight", (1.0, 0.03, 0.03), metallic=0.0, roughness=0.20,
                          emission=(1.0, 0.02, 0.02), emission_strength=2.2)

    front_x, rear_x = 1.55, -1.55
    half_track = 0.95
    r_front, r_rear = 0.36, 0.38
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    chassis = []
    # Flat floor and diffuser.
    chassis.append(box("F1_Floor", (4.55, 1.35, 0.06), (0.05, 0.0, 0.18), floor_mat, bevel=0.01))
    chassis.append(box("F1_Diffuser", (0.72, 1.28, 0.06), (-2.38, 0.0, 0.28), carbon, bevel=0.01,
                       rot=(0.0, math.radians(18), 0.0)))
    for fi in range(-2, 3):
        chassis.append(box(f"F1_DiffuserFin_{fi}", (0.62, 0.025, 0.28), (-2.38, fi * 0.28, 0.42),
                           carbon, bevel=0.005, rot=(0.0, math.radians(18), 0.0)))
    # Narrow raised nose into the monocoque.
    chassis.append(loft("F1_Nose", [
        (2.62, ring(0.10, 0.42, 0.58, shoulder=0.75)),
        (2.30, ring(0.17, 0.36, 0.64, shoulder=0.80)),
        (1.80, ring(0.23, 0.34, 0.76, shoulder=0.82)),
        (1.25, ring(0.31, 0.32, 0.92, shoulder=0.84)),
        (0.55, ring(0.36, 0.30, 1.02, shoulder=0.86)),
        (-0.55, ring(0.38, 0.28, 1.04, shoulder=0.86)),
        (-1.45, ring(0.36, 0.30, 1.00, shoulder=0.84)),
        (-2.05, ring(0.28, 0.36, 0.92, shoulder=0.82)),
        (-2.35, ring(0.18, 0.42, 0.80, shoulder=0.78)),
    ], paint))
    # Sidepods with inlet openings.
    for sy in (-1.0, 1.0):
        chassis.append(box(f"F1_Sidepod_{sy}", (1.45, 0.42, 0.46), (-0.62, sy * 0.52, 0.55),
                           paint, bevel=0.06))
        chassis.append(box(f"F1_PodInlet_{sy}", (0.55, 0.06, 0.28), (-0.25, sy * 0.74, 0.58),
                           carbon, bevel=0.01))
        chassis.append(box(f"F1_Bargeboard_{sy}", (0.42, 0.035, 0.34), (0.58, sy * 0.68, 0.42),
                           carbon, bevel=0.005))
    # Cockpit opening, driver helmet/visor and headrest.
    chassis.append(box("F1_Cockpit", (1.05, 0.58, 0.10), (-0.25, 0.0, 1.03), carbon, bevel=0.03))
    chassis.append(cyl("F1_Helmet", 0.19, 0.24, (-0.42, 0.0, 1.08), accent, axis="Z", verts=24, bevel=0.02))
    chassis.append(box("F1_Visor", (0.20, 0.30, 0.08), (-0.30, 0.0, 1.13), glass, bevel=0.015,
                       rot=(0.0, math.radians(-12), 0.0)))
    chassis.append(box("F1_Headrest", (0.28, 0.46, 0.20), (-0.72, 0.0, 1.10), carbon, bevel=0.04))
    # Halo hoop + center/aft struts.
    chassis.append(torus("F1_Halo", 0.48, 0.045, (-0.30, 0.0, 1.18), paint,
                         scale=(1.40, 0.78, 0.62)))
    chassis.append(rod("F1_HaloFront", (0.38, 0.0, 1.18), (0.55, 0.0, 0.98), 0.035, paint))
    chassis.append(rod("F1_HaloAftL", (-0.62, 0.28, 1.16), (-0.82, 0.30, 0.98), 0.032, paint))
    chassis.append(rod("F1_HaloAftR", (-0.62, -0.28, 1.16), (-0.82, -0.30, 0.98), 0.032, paint))
    # Airbox and shark fin / engine cover spine.
    chassis.append(loft("F1_Airbox", [
        (0.05, ring(0.20, 1.08, 1.30, shoulder=0.72)),
        (-0.45, ring(0.22, 1.06, 1.38, shoulder=0.74)),
        (-0.95, ring(0.20, 1.02, 1.32, shoulder=0.74)),
    ], paint))
    chassis.append(box("F1_AirboxInlet", (0.18, 0.28, 0.14), (0.02, 0.0, 1.22), carbon, bevel=0.02))
    chassis.append(box("F1_SharkFin", (1.45, 0.035, 0.42), (-1.55, 0.0, 1.22), paint, bevel=0.01,
                       rot=(0.0, math.radians(7), 0.0)))
    # Multi-element front wing.
    chassis.append(box("F1_FrontWingMain", (0.38, 2.02, 0.045), (2.72, 0.0, 0.24), carbon, bevel=0.008,
                       rot=(0.0, math.radians(-8), 0.0)))
    chassis.append(box("F1_FrontWingFlap", (0.26, 1.92, 0.04), (2.60, 0.0, 0.36), paint, bevel=0.008,
                       rot=(0.0, math.radians(-18), 0.0)))
    for sy in (-1.02, 1.02):
        chassis.append(box(f"F1_FrontEndplate_{sy}", (0.48, 0.025, 0.24), (2.68, sy, 0.32),
                           accent, bevel=0.008))
    chassis.append(rod("F1_NosePylonL", (2.42, 0.09, 0.34), (2.30, 0.14, 0.62), 0.022, carbon))
    chassis.append(rod("F1_NosePylonR", (2.42, -0.09, 0.34), (2.30, -0.14, 0.62), 0.022, carbon))
    # Rear wing assembly.
    for sy in (-0.20, 0.20):
        chassis.append(rod(f"F1_RearPylon_{sy}", (-2.12, sy, 0.92), (-2.42, sy, 1.32), 0.035, carbon))
    chassis.append(box("F1_RearWingMain", (0.36, 1.08, 0.05), (-2.48, 0.0, 1.42), paint, bevel=0.01,
                       rot=(0.0, math.radians(20), 0.0)))
    chassis.append(box("F1_RearWingDRS", (0.24, 1.02, 0.045), (-2.63, 0.0, 1.58), accent, bevel=0.008,
                       rot=(0.0, math.radians(32), 0.0)))
    for sy in (-0.56, 0.56):
        chassis.append(box(f"F1_RearEndplate_{sy}", (0.58, 0.03, 0.42), (-2.52, sy, 1.48), carbon, bevel=0.01))
    chassis.append(box("F1_RainLight", (0.05, 0.16, 0.10), (-2.72, 0.0, 1.18), rain_light, bevel=0.01))
    # Suspension wishbones and steering/track rods.
    for name, (x, y, z) in anchors.items():
        r = r_front if "F" in name else r_rear
        side = 1.0 if y > 0 else -1.0
        in_x = x + (0.28 if x > 0 else -0.28)
        chassis.append(rod(f"F1_SuspUpper_{name}", (in_x, side * 0.30, z + 0.16), (x, y - side * 0.10, z + 0.12), 0.022, carbon))
        chassis.append(rod(f"F1_SuspLower_{name}", (in_x, side * 0.30, z - 0.16), (x, y - side * 0.10, z - 0.12), 0.022, carbon))
        chassis.append(rod(f"F1_SuspDiagonal_{name}", (x + (0.34 if x > 0 else -0.34), side * 0.32, z), (x, y - side * 0.10, z), 0.020, carbon))
    # Mirrors.
    for sy in (-1.0, 1.0):
        chassis.append(box(f"F1_Mirror_{sy}", (0.10, 0.16, 0.07), (0.52, sy * 0.52, 1.16), carbon, bevel=0.015))
        chassis.append(rod(f"F1_MirrorStalk_{sy}", (0.46, sy * 0.38, 1.12), (0.52, sy * 0.48, 1.16), 0.012, carbon))
    # Hard-surface aero/cockpit hardware: floor edge, plank, cameras, antenna, steering wheel.
    chassis.append(box("F1_FloorEdgeL", (3.70, 0.05, 0.10), (-0.25, 0.69, 0.20), accent, bevel=0.008))
    chassis.append(box("F1_FloorEdgeR", (3.70, 0.05, 0.10), (-0.25, -0.69, 0.20), accent, bevel=0.008))
    chassis.append(box("F1_Plank", (2.40, 0.34, 0.025), (-0.25, 0.0, 0.145), accent, bevel=0.004))
    for sy in (-1.0, 1.0):
        chassis.append(box(f"F1_NoseCamera_{sy}", (0.16, 0.07, 0.07), (1.86, sy * 0.20, 0.82), carbon, bevel=0.01))
        chassis.append(cyl(f"F1_CameraLens_{sy}", 0.022, 0.03, (1.95, sy * 0.20, 0.82), glass, axis="X", verts=14))
    chassis.append(box("F1_TCam", (0.16, 0.07, 0.07), (-0.42, 0.0, 1.42), accent, bevel=0.01))
    chassis.append(rod("F1_Pitot", (1.55, 0.0, 0.96), (1.82, 0.0, 1.08), 0.012, carbon))
    chassis.append(torus("F1_SteeringWheel", 0.16, 0.022, (-0.12, 0.0, 1.12), carbon,
                         scale=(0.45, 1.0, 1.0), rot=(0.0, math.radians(68), 0.0)))
    chassis.extend(fastener_row("F1_Floor", [(1.15, 0.70, 0.22), (0.35, 0.70, 0.22),
                                             (-0.75, 0.70, 0.22), (-1.75, 0.70, 0.22),
                                             (1.15, -0.70, 0.22), (0.35, -0.70, 0.22),
                                             (-0.75, -0.70, 0.22), (-1.75, -0.70, 0.22)], accent, radius=0.015))

    wheel_specs = {}
    for wname, anchor in anchors.items():
        r = r_front if "F" in wname else r_rear
        w = 0.30 if "F" in wname else 0.34
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, w,
                                                 (tire, rim, disc, caliper, accent), spokes=6, style="sport"))
    return "formula", chassis, wheel_specs


# --------------------------------------------------------------------------- hypercar
def build_hypercar():
    """Low carbon hypercar: wedge nose, teardrop canopy, active rear wing."""
    reset_scene()
    paint = material("MAT_HyperPaint", (0.62, 0.66, 0.70), metallic=0.65, roughness=0.22,
                     coat=1.0, coat_roughness=0.04)
    accent = material("MAT_HyperAccent", (0.85, 0.12, 0.05), metallic=0.30, roughness=0.26, coat=0.8, coat_roughness=0.06)
    carbon = material("MAT_HyperCarbon", (0.016, 0.019, 0.024), metallic=0.35, roughness=0.38)
    glass = material("MAT_HyperGlass", (0.018, 0.035, 0.055), metallic=0.25, roughness=0.06)
    head = material("MAT_HyperHeadlight", (0.92, 0.96, 1.0), metallic=0.0, roughness=0.10,
                    emission=(0.85, 0.92, 1.0), emission_strength=1.5)
    tail = material("MAT_HyperTailRed", (0.85, 0.02, 0.03), metallic=0.0, roughness=0.16,
                    emission=(1.0, 0.03, 0.03), emission_strength=1.8)
    tire = material("MAT_HyperTire", (0.018, 0.019, 0.022), metallic=0.0, roughness=0.82)
    rim = material("MAT_HyperRim", (0.22, 0.23, 0.26), metallic=0.88, roughness=0.22)
    disc = material("MAT_HyperDisc", (0.38, 0.39, 0.42), metallic=0.85, roughness=0.34)
    caliper = material("MAT_HyperCaliper", (0.90, 0.10, 0.04), metallic=0.35, roughness=0.32)

    front_x, rear_x = 1.48, -1.48
    half_track = 0.92
    r_front, r_rear = 0.35, 0.38
    anchors = {
        "WHEEL_FL": (front_x, half_track, r_front),
        "WHEEL_FR": (front_x, -half_track, r_front),
        "WHEEL_RL": (rear_x, half_track, r_rear),
        "WHEEL_RR": (rear_x, -half_track, r_rear),
    }
    chassis = []
    # Very low, wide wedge body with broad rear haunches.
    chassis.append(loft("H_Body", [
        (2.42, ring(0.84, 0.16, 0.52, shoulder=0.86)),
        (2.20, ring(0.98, 0.14, 0.66, shoulder=0.90)),
        (1.48, ring(1.04, 0.14, 0.78, shoulder=0.92)),
        (0.55, ring(1.02, 0.14, 0.86, shoulder=0.90)),
        (-0.55, ring(1.05, 0.14, 0.92, shoulder=0.92)),
        (-1.48, ring(1.10, 0.14, 0.98, shoulder=0.94)),
        (-2.05, ring(1.04, 0.16, 0.96, shoulder=0.92)),
        (-2.42, ring(0.94, 0.22, 0.84, shoulder=0.88)),
    ], paint))
    # Teardrop canopy flowing into a long engine deck.
    chassis.append(loft("H_Canopy", [
        (0.86, [(0, 0.78), (0.68, 0.78), (0.56, 0.86), (-0.56, 0.86), (-0.68, 0.78)]),
        (0.35, [(0, 0.80), (0.72, 0.80), (0.58, 1.18), (-0.58, 1.18), (-0.72, 0.80)]),
        (-0.55, [(0, 0.86), (0.74, 0.86), (0.56, 1.20), (-0.56, 1.20), (-0.74, 0.86)]),
        (-1.45, [(0, 0.90), (0.76, 0.90), (0.58, 1.10), (-0.58, 1.10), (-0.76, 0.90)]),
        (-2.05, [(0, 0.92), (0.80, 0.92), (0.66, 0.98), (-0.66, 0.98), (-0.80, 0.92)]),
    ], glass))
    # Roof scoop / spine and engine-cover vents.
    chassis.append(box("H_RoofScoop", (0.62, 0.34, 0.10), (-0.18, 0.0, 1.22), paint, bevel=0.03))
    chassis.append(box("H_RoofScoopInlet", (0.08, 0.24, 0.06), (0.14, 0.0, 1.22), carbon, bevel=0.01))
    chassis.append(box("H_EngineSpine", (1.05, 0.22, 0.05), (-1.42, 0.0, 1.12), carbon, bevel=0.01))
    for sx in (-1.05, -1.45, -1.85):
        chassis.append(box(f"H_EngineVent_{sx}", (0.16, 0.52, 0.025), (sx, 0.0, 1.065), carbon, bevel=0.004))
    # Carbon front splitter, dive planes and slim LED lamps.
    chassis.append(box("H_Splitter", (0.34, 2.02, 0.055), (2.42, 0.0, 0.13), carbon, bevel=0.008))
    for sy in (-1.0, 1.0):
        chassis.append(box(f"H_DivePlane_{sy}", (0.24, 0.05, 0.10), (2.22, sy, 0.34), carbon,
                           bevel=0.008, rot=(0.0, 0.0, math.radians(10 * sy))))
        chassis.append(box(f"H_Headlight_{sy}", (0.07, 0.46, 0.07), (2.39, sy * 0.66, 0.56), head, bevel=0.012))
    chassis.append(box("H_FrontIntake", (0.07, 1.08, 0.16), (2.42, 0.0, 0.30), carbon, bevel=0.01))
    # Sculpted side intakes and sills.
    for sy in (-1.0, 1.0):
        chassis.append(box(f"H_SideIntake_{sy}", (0.78, 0.07, 0.34), (-0.72, sy * 1.03, 0.66),
                           carbon, bevel=0.02, rot=(0.0, math.radians(-8), 0.0)))
        chassis.append(box(f"H_Sill_{sy}", (2.35, 0.12, 0.10), (-0.05, sy * 1.04, 0.18), carbon, bevel=0.01))
        chassis.append(box(f"H_Mirror_{sy}", (0.16, 0.18, 0.08), (0.68, sy * 1.06, 0.98), paint, bevel=0.02))
    # Full-width rear light bar, center exhausts and aggressive diffuser.
    chassis.append(box("H_TailBar", (0.06, 1.72, 0.10), (-2.43, 0.0, 0.72), tail, bevel=0.01))
    chassis.append(box("H_RearPanel", (0.07, 1.88, 0.28), (-2.42, 0.0, 0.52), carbon, bevel=0.01))
    for i, sy in enumerate((-0.21, -0.07, 0.07, 0.21)):
        chassis.append(cyl(f"H_Exhaust_{i}", 0.052, 0.16, (-2.48, sy, 0.42), carbon, axis="X", verts=18))
    chassis.append(box("H_Diffuser", (0.66, 1.72, 0.06), (-2.32, 0.0, 0.20), carbon, bevel=0.01,
                       rot=(0.0, math.radians(16), 0.0)))
    for fi in range(-3, 4):
        chassis.append(box(f"H_DiffuserFin_{fi}", (0.58, 0.022, 0.26), (-2.32, fi * 0.24, 0.32),
                           carbon, bevel=0.004, rot=(0.0, math.radians(16), 0.0)))
    # Active-style rear wing on twin pylons.
    for sy in (-0.34, 0.34):
        chassis.append(rod(f"H_WingPylon_{sy}", (-2.08, sy, 0.92), (-2.30, sy, 1.18), 0.035, carbon))
    chassis.append(box("H_ActiveWing", (0.42, 1.72, 0.055), (-2.38, 0.0, 1.24), paint, bevel=0.012,
                       rot=(0.0, math.radians(16), 0.0)))
    chassis.append(box("H_WingStripe", (0.10, 1.68, 0.058), (-2.52, 0.0, 1.30), accent, bevel=0.004,
                       rot=(0.0, math.radians(16), 0.0)))
    for sy in (-0.88, 0.88):
        chassis.append(box(f"H_WingEndplate_{sy}", (0.50, 0.03, 0.22), (-2.38, sy, 1.24), carbon, bevel=0.01))
    add_road_car_details("H", chassis, anchors, carbon, carbon,
                         side_y=1.03, door_x=(0.45, -0.85), sill_z=0.35, shoulder_z=0.84,
                         hood_front=2.10, hood_rear=0.60, hood_z_front=0.70, hood_z_rear=0.89,
                         grille_x=2.46, grille_z=0.30, light_z=0.56,
                         fuel_x=-1.80, antenna_x=-1.70, antenna_z=1.17)
    chassis.extend(fastener_row("H_Splitter", [(2.48, -0.72, 0.13), (2.48, -0.36, 0.13),
                                               (2.48, 0.36, 0.13), (2.48, 0.72, 0.13)], accent, radius=0.016))

    cut_wheel_arches(chassis[0], [(anchor, r_front if "F" in name else r_rear)
                                  for name, anchor in anchors.items()])
    for name, anchor in anchors.items():
        r = r_front if "F" in name else r_rear
        chassis.append(arch_lip(f"H_Arch_{name}", anchor, r, 1.03 if anchor[1] > 0 else -1.03, carbon))

    wheel_specs = {}
    for wname, anchor in anchors.items():
        r = r_front if "F" in wname else r_rear
        w = 0.30 if "F" in wname else 0.36
        wheel_specs[wname] = (anchor, make_wheel(wname[:-2], anchor, r, w,
                                                 (tire, rim, disc, caliper, accent), spokes=7, style="sport"))
    return "hypercar", chassis, wheel_specs


BUILDERS = {
    "muscle": build_muscle,
    "sedan": build_sedan,
    "bosozoku": build_bosozoku,
    "formula": build_f1,
    "hypercar": build_hypercar,
}
ALIASES = {"f1": "formula"}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    targets = argv or ["muscle"]
    if "all" in targets:
        targets = list(BUILDERS.keys())
    preview_path = os.environ.get("CAR_PREVIEW")
    for key in targets:
        key = ALIASES.get(key, key)
        name, chassis, wheels = BUILDERS[key]()
        out = os.path.join(VEHICLES, name, "car.glb")
        if len(argv) > 1 and argv[0] != "all" and argv[1].lower().endswith(".glb"):
            out = os.path.abspath(argv[1])
        export_car(name, chassis, wheels, out)
        if preview_path:
            preview(name, preview_path.replace("{car}", name))


if __name__ == "__main__":
    main()
