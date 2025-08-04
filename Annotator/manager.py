# manager.py - RUN THIS SCRIPT FROM YOUR TERMINAL (e.g., "python manager.py")

import os
import csv
import subprocess

# === CONFIGURATION ===

# IMPORTANT: Set this to the command that launches Blender on your system.
# Windows (typical):
BLENDER_EXECUTABLE = "C:\\Program Files\\Blender Foundation\\Blender 3.6\\blender.exe"
# macOS (typical):
# BLENDER_EXECUTABLE = "/Applications/Blender.app/Contents/MacOS/Blender"
# Linux (if in PATH):
# BLENDER_EXECUTABLE = "blender"

TIMEOUT_SECONDS = 60 # Set your desired timeout here

folders = [
    'airplane', 'bathtub', 'bed', 'bench', 'bookshelf',
    'bottle', 'bowl', 'car', 'chair', 'cone', 'cup', 'curtain', 'desk',
    'door', 'dresser',
    'flower_pot', 'glass_box', 'guitar', 'keyboard',
    'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
    'person', 'piano', 'plant', 'radio', 'range_hood',
    'sink', 'sofa', 'stairs', 'stool', 'table',
    'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox'
]

# === MAIN EXECUTION ===

all_obj_files = []
for folder in folders:
    for split in ['train', 'test']:
        input_dir = f'converted/{folder}/{split}'
        if os.path.exists(input_dir):
            for file in os.listdir(input_dir):
                if file.endswith('.obj'):
                    all_obj_files.append((folder, split, os.path.join(input_dir, file)))

print(f"Found {len(all_obj_files)} .obj files to render.")

with open('manifest.csv', 'a', newline='') as manifest_file:
    writer = csv.writer(manifest_file)
    writer.writerow(['source_obj', 'category', 'split', 'front_view', 'top_view', 'side_view'])

    for i, (folder, split, obj_path) in enumerate(all_obj_files):
        output_dir = f'sketches/{folder}/{split}'
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"[{i+1}/{len(all_obj_files)}] Queuing: {obj_path}")

        command = [
            BLENDER_EXECUTABLE,
            '--background',      # Run without UI
            '--python', 'worker.py', # Run our worker script
            '--',                # Argument separator
            obj_path,            # Arg 1 for worker.py
            output_dir           # Arg 2 for worker.py
        ]

        try:
            # Run the Blender process with a timeout
            subprocess.run(command, timeout=TIMEOUT_SECONDS, check=True, capture_output=True, text=True)
            
            # If it succeeds, log it to the manifest
            base_name = os.path.basename(obj_path).replace('.obj', '')
            front_png = os.path.join(output_dir, f'{base_name}_front.png')
            top_png = os.path.join(output_dir, f'{base_name}_top.png')
            side_png = os.path.join(output_dir, f'{base_name}_side.png')
            writer.writerow([obj_path, folder, split, front_png, top_png, side_png])
            print(f"→ SUCCESS: Rendered {obj_path}\n")

        except subprocess.TimeoutExpired:
            print(f"→ TIMEOUT: {obj_path} took longer than {TIMEOUT_SECONDS} seconds. Skipping.\n")
        except subprocess.CalledProcessError as e:
            print(f"→ ERROR: Blender returned an error for {obj_path}. Skipping.\n")
            print("--- Blender Output ---")
            print(e.stdout)
            print(e.stderr)
            print("----------------------\n")


print("--- All tasks completed ---")
print("Manifest file 'manifest.csv' created.")