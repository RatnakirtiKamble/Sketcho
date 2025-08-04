# import bpy
# import os

# # === CONFIGURATION ===

# folders = [
#     'airplane', 'bathtub', 'bed', 'bench', 'bookshelf',
#     'bottle', 'bowl', 'car', 'chair', 'cone',
#     'cup', 'curtain', 'desk', 'door', 'dresser',
#     'flower_pot', 'glass_box', 'guitar', 'keyboard',
#     'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
#     'person', 'piano', 'plant', 'radio', 'range_hood',
#     'sink', 'sofa', 'stairs', 'stool', 'table',
#     'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
# ]

# views = {
#     "front": ((2.5, -2.5, 2.0), (1.1, 0, 0.78)),
#     "top":   ((0, 0, 5.0), (0, 0, 0)),
#     "side":  ((5.0, 0, 1.5), (1.57, 0, 1.57))
# }

# # === CLEANUP FUNCTIONS ===

# def clear_scene():
#     bpy.ops.object.select_all(action='SELECT')
#     bpy.ops.object.delete(use_global=False)
#     for block in bpy.data.meshes:
#         if block.users == 0:
#             bpy.data.meshes.remove(block)
#     for obj in bpy.data.objects:
#         if obj.users == 0:
#             bpy.data.objects.remove(obj)

# def ensure_sun():
#     if 'SceneKeyLight' not in bpy.data.objects:
#         light_data = bpy.data.lights.new(name='SceneKeyLight', type='SUN')
#         light_obj = bpy.data.objects.new(name='SceneKeyLight', object_data=light_data)
#         bpy.context.collection.objects.link(light_obj)
#         light_obj.location = (5, -5, 5)

# def setup_render():
#     scene = bpy.context.scene
#     scene.render.engine = 'BLENDER_EEVEE'
#     scene.render.resolution_x = 224
#     scene.render.resolution_y = 224
#     scene.render.image_settings.file_format = 'PNG'
#     scene.render.use_freestyle = True
#     layer = scene.view_layers[0]
#     layer.use_freestyle = True
#     if "LineStyle" in bpy.data.linestyles:
#         bpy.data.linestyles["LineStyle"].thickness = 1.0

# def convert_and_clean_objects():
#     for obj in bpy.context.selected_objects:
#         # Convert curves to mesh
#         if obj.type == 'CURVE':
#             bpy.context.view_layer.objects.active = obj
#             bpy.ops.object.convert(target='MESH')

#     for obj in bpy.context.selected_objects:
#         if obj.type == 'MESH':
#             bpy.context.view_layer.objects.active = obj
#             obj.select_set(True)
#             bpy.ops.object.mode_set(mode='EDIT')
#             bpy.ops.mesh.select_all(action='SELECT')
#             bpy.ops.mesh.normals_make_consistent(inside=False)
#             bpy.ops.object.mode_set(mode='OBJECT')

# # === RENDERING FUNCTION ===

# def render_obj_from_views(obj_path, output_dir):
#     clear_scene()

#     try:
#         bpy.ops.import_scene.obj(filepath=obj_path, use_split_objects=False, use_split_groups=False)
#     except Exception as e:
#         print(f"[IMPORT FAILED] {obj_path}: {e}")
#         return

#     convert_and_clean_objects()

#     # Use first mesh object to center and scale
#     obj = [o for o in bpy.context.selected_objects if o.type == 'MESH'][0]
#     bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
#     obj.location = (0, 0, 0)
#     scale = 1.0 / max(obj.dimensions)
#     obj.scale = (scale, scale, scale)

#     ensure_sun()

#     for view_name, (loc, rot) in views.items():
#         os.makedirs(output_dir, exist_ok=True)

#         bpy.ops.object.camera_add(location=loc)
#         cam = bpy.context.active_object
#         cam.rotation_euler = rot
#         bpy.context.scene.camera = cam

#         output_file = os.path.join(output_dir, os.path.basename(obj_path).replace('.obj', f'_{view_name}.png'))
#         bpy.context.scene.render.filepath = output_file

#         bpy.ops.render.render(write_still=True)
#         bpy.data.objects.remove(cam, do_unlink=True)

# # === MAIN EXECUTION ===

# setup_render()
# rendered_count = 0
# total_files = sum(
#     len(files)
#     for folder in folders
#     for split in ['train', 'test']
#     if os.path.exists(f'converted/{folder}/{split}')
#     for _, _, files in os.walk(f'converted/{folder}/{split}')
#     if files
# )



# for folder in folders:
#     for split in ['train', 'test']:
#         input_dir = f'converted/{folder}/{split}'
#         output_dir = f'sketches/{folder}/{split}'

#         if not os.path.exists(input_dir):
#             print(f"[SKIP] Missing folder: {input_dir}")
#             continue

#         os.makedirs(output_dir, exist_ok=True)

#         for file in os.listdir(input_dir):
#             if file.endswith('.obj'):
#                 obj_path = os.path.join(input_dir, file)
#                 render_obj_from_views(obj_path, output_dir)

#             print(f"[{rendered_count}/{total_files}] Rendering: {folder}/{split}/{file}")
#             render_obj_from_views(obj_path, output_dir)
#             print(f"→ Saved: {os.path.basename(file).replace('.obj','')}_front.png, _top.png, _side.png\n")

import bpy
import os
import csv
import signal

# === CONFIGURATION ===

folders = [
    'airplane', 'bathtub', 'bed', 'bench', 'bookshelf',
    'bottle', 'bowl', 'car', 'chair', 'cone',
    'cup', 'curtain', 'desk', 'door', 'dresser',
    'flower_pot', 'glass_box', 'guitar', 'keyboard',
    'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
    'person', 'piano', 'plant', 'radio', 'range_hood',
    'sink', 'sofa', 'stairs', 'stool', 'table',
    'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
]

views = {
    "front": ((2.5, -2.5, 2.0), (1.1, 0, 0.78)),
    "top":   ((0, 0, 5.0), (0, 0, 0)),
    "side":  ((5.0, 0, 1.5), (1.57, 0, 1.57))
}

# === HELPER FUNCTIONS ===
class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException

# Set the alarm signal handler
signal.signal(signal.SIGALRM, timeout_handler)

def clear_scene():
    if bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    for block in bpy.data.meshes:
        if block.users == 0:
            bpy.data.meshes.remove(block)
    for block in bpy.data.objects:
        if block.users == 0:
            bpy.data.objects.remove(block)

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
    clear_scene()

    try:
        bpy.ops.import_scene.obj(filepath=obj_path, use_split_objects=False, use_split_groups=False)
    except Exception as e:
        print(f"[IMPORT FAILED] {obj_path}: {e}")
        return

    mesh_objects = [o for o in bpy.context.selected_objects if o.type == 'MESH']
    if not mesh_objects:
        print(f"[WARNING] No mesh found in {obj_path}. Skipping.")
        return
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

        bpy.ops.object.camera_add(location=loc)
        cam = bpy.context.active_object
        cam.rotation_euler = rot
        bpy.context.scene.camera = cam

        output_file = os.path.join(output_dir, os.path.basename(obj_path).replace('.obj', f'_{view_name}.png'))
        bpy.context.scene.render.filepath = output_file

        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam, do_unlink=True)


# === MAIN EXECUTION (MODIFIED WITH MANIFEST) ===

setup_render()

total_files = sum(
    len(files)
    for folder in folders
    for split in ['train', 'test']
    if os.path.exists(f'converted/{folder}/{split}')
    for root, dirs, files in os.walk(f'converted/{folder}/{split}') if any(f.endswith('.obj') for f in files)
)

print(f"Found {total_files} .obj files to render.")

# Open manifest file and create a writer
with open('manifest.csv', 'w', newline='') as manifest_file:
    writer = csv.writer(manifest_file)
    # Write the header row
    writer.writerow(['source_obj', 'category', 'split', 'front_view', 'top_view', 'side_view'])

    rendered_count = 0
    for folder in folders:
        for split in ['train', 'test']:
            input_dir = f'converted/{folder}/{split}'
            output_dir = f'sketches/{folder}/{split}'

            if not os.path.exists(input_dir):
                continue

            os.makedirs(output_dir, exist_ok=True)

            for file in os.listdir(input_dir):
                if file.endswith('.obj'):
                    rendered_count += 1
                    obj_path = os.path.join(input_dir, file)
                    
                    print(f"[{rendered_count}/{total_files}] Rendering: {folder}/{split}/{file}")

                    # --- WRAP THE RENDER CALL IN A TIMEOUT ---
                    signal.alarm(60) # Set a 60-second timeout
                    try:
                        render_obj_from_views(obj_path, output_dir)
                        
                        # Log to manifest ONLY if successful
                        base_name = os.path.basename(file).replace('.obj', '')
                        front_png = os.path.join(output_dir, f'{base_name}_front.png')
                        top_png = os.path.join(output_dir, f'{base_name}_top.png')
                        side_png = os.path.join(output_dir, f'{base_name}_side.png')
                        writer.writerow([obj_path, folder, split, front_png, top_png, side_png])
                        
                        print(f"→ Saved to: {output_dir}\n")

                    except TimeoutException:
                        print(f"[TIMEOUT] Skipping {obj_path} after 60 seconds.\n")
                        # You might want to log failures to a separate file
                    except Exception as e:
                        print(f"[ERROR] An unexpected error occurred with {obj_path}: {e}\n")
                    finally:
                        signal.alarm(0) # Disable the alarm
                    # --- END OF TIMEOUT WRAPPER ---

print("--- All tasks completed ---")
print("Manifest file 'manifest.csv' created.")