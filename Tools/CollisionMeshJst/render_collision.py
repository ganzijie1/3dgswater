import math
import os
import sys

import bpy
from mathutils import Vector


def world_bounds(objects):
    corners = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        corners.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
    low = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    high = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    return low, high


def point_camera(camera, target):
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()


input_path = os.path.abspath(sys.argv[-2])
output_path = os.path.abspath(sys.argv[-1])

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
if input_path.lower().endswith(".fbx"):
    bpy.ops.import_scene.fbx(filepath=input_path)
else:
    bpy.ops.import_scene.gltf(filepath=input_path)

meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
material = bpy.data.materials.new("Collision")
material.diffuse_color = (0.18, 0.55, 0.82, 1.0)
material.metallic = 0.0
material.roughness = 0.78
for obj in meshes:
    obj.data.materials.clear()
    obj.data.materials.append(material)

low, high = world_bounds(meshes)
center = (low + high) * 0.5
radius = max((high - low).length * 0.5, 1.0)

bpy.ops.object.camera_add(location=center + Vector((1.35, -1.55, 0.95)).normalized() * radius * 2.2)
camera = bpy.context.object
camera.data.type = "ORTHO"
camera.data.ortho_scale = radius * 2.25
point_camera(camera, center)
bpy.context.scene.camera = camera

bpy.ops.object.light_add(type="AREA", location=center + Vector((0.4, -0.7, 1.6)) * radius)
bpy.context.object.data.energy = 1800
bpy.context.object.data.shape = "DISK"
bpy.context.object.data.size = radius
bpy.ops.object.light_add(type="AREA", location=center + Vector((-1.0, 0.3, 0.5)) * radius)
bpy.context.object.data.energy = 900
bpy.context.object.data.size = radius * 0.7

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = 1200
scene.render.resolution_y = 900
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = output_path
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_shadows = True
scene.display.shading.show_cavity = True
scene.display.shading.cavity_type = "WORLD"
scene.display.shading.background_type = "WORLD"
scene.world.color = (0.035, 0.035, 0.035)
scene.render.film_transparent = False
bpy.ops.render.render(write_still=True)
