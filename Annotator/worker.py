# worker.py - THIS SCRIPT IS RUN BY BLENDER

import bpy
import os
import sys

# --- Helper functions from your original script ---

def clear_scene():
    if bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in bpy.data.meshes:
        if block.users == 0: bpy.data.meshes.remove(block)
    for block in bpy.data.objects:
        if block.users == 0: bpy.data.objects.remove(block)

def ensure_sun():
    if 'SceneKeyLight' not in bpy.data.objects:
        light_data = bpy.data.lights.new(name='SceneKeyLight', type='SUN')
        light_obj = bpy.data.objects.new(name='SceneKeyLight', object_data=light_data)
        bpy.context.collection.objects.link(light_obj)
        light_obj.location = (5, -5, 5)

def setup_render():
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x = 224
    scene.render.resolution_y = 224
    scene.render.image_settings.file_format = 'PNG'
    scene.render.film_transparent = True
    scene.render.use_freestyle = True
    layer = scene.view_layers[0]
    layer.use_freestyle = True
    if "LineStyle" in bpy.data.linestyles:
        bpy.data.linestyles["LineStyle"].thickness = 1.0

def render_obj_from_views(obj_path, output_dir):
    views = {
        "front": ((2.5, -2.5, 2.0), (1.1, 0, 0.78)),
        "top":   ((0, 0, 5.0), (0, 0, 0)),
        "side":  ((5.0, 0, 1.5), (1.57, 0, 1.57))
    }
    
    clear_scene()
    setup_render()

    try:
        bpy.ops.import_scene.obj(filepath=obj_path, use_split_objects=False, use_split_groups=False)
    except Exception as e:
        print(f"[IMPORT FAILED] {obj_path}: {e}")
        return

    mesh_objects = [o for o in bpy.context.selected_objects if o.type == 'MESH']
    if not mesh_objects: return
    obj = mesh_objects[0]

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=0.0001)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')

    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
    obj.location = (0, 0, 0)
    scale = 1.0 / (max(obj.dimensions) + 1e-6)
    obj.scale = (scale, scale, scale)

    ensure_sun()

    for view_name, (loc, rot) in views.items():
        os.makedirs(output_dir, exist_ok=True)
        bpy.ops.object.camera_add(location=loc, rotation=rot)
        bpy.context.scene.camera = bpy.context.active_object
        output_file = os.path.join(output_dir, os.path.basename(obj_path).replace('.obj', f'_{view_name}.png'))
        bpy.context.scene.render.filepath = output_file
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(bpy.context.scene.camera, do_unlink=True)

# --- Main execution for the worker ---
if __name__ == "__main__":
    # Get arguments passed from the manager script
    argv = sys.argv
    # The arguments are after the "--" separator
    argv = argv[argv.index("--") + 1:] 
    
    obj_file_path = argv[0]
    output_directory = argv[1]

    print(f"Worker processing: {obj_file_path}")
    render_obj_from_views(obj_file_path, output_directory)
    print("Worker finished.")