import os
import sys

import bmesh
import bpy


MIN_COMPONENT_FACES = 200
TARGET_FACES = 80000


def delete_small_components(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    remaining = set(bm.faces)
    small = []
    kept_components = 0
    while remaining:
        seed = remaining.pop()
        component = [seed]
        stack = [seed]
        while stack:
            face = stack.pop()
            for edge in face.edges:
                for linked in edge.link_faces:
                    if linked in remaining:
                        remaining.remove(linked)
                        component.append(linked)
                        stack.append(linked)
        if len(component) < MIN_COMPONENT_FACES:
            small.extend(component)
        else:
            kept_components += 1
    if small:
        bmesh.ops.delete(bm, geom=small, context="FACES")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return kept_components


input_path = os.path.abspath(sys.argv[-2])
output_path = os.path.abspath(sys.argv[-1])

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.import_scene.gltf(filepath=input_path)
meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
if len(meshes) != 1:
    raise RuntimeError(f"Expected one collision mesh, got {len(meshes)}")
obj = meshes[0]
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

kept_components = delete_small_components(obj)
faces_before = len(obj.data.polygons)
if faces_before > TARGET_FACES:
    modifier = obj.modifiers.new(name="Collision decimation", type="DECIMATE")
    modifier.decimate_type = "COLLAPSE"
    modifier.ratio = TARGET_FACES / faces_before
    modifier.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=modifier.name)

os.makedirs(os.path.dirname(output_path), exist_ok=True)
bpy.ops.export_scene.fbx(
    filepath=output_path,
    use_selection=True,
    object_types={"MESH"},
    apply_unit_scale=True,
    apply_scale_options="FBX_SCALE_UNITS",
    axis_forward="-Z",
    axis_up="Y",
    bake_space_transform=True,
    add_leaf_bones=False,
    mesh_smooth_type="OFF",
    use_mesh_modifiers=True,
    use_triangles=True
)
print({
    "kept_components": kept_components,
    "faces_before_decimation": faces_before,
    "faces_after_decimation": len(obj.data.polygons),
    "output": output_path
})
