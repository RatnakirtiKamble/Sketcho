import os

def off_to_obj(off_path, obj_path):
    with open(off_path, 'r') as f:
        lines = f.readlines()

    # Skip empty/comment lines
    lines = [line.strip() for line in lines if line.strip() and not line.startswith('#')]

    if lines[0] != 'OFF':
        if lines[0].startswith('OFF'):
            lines[0] = lines[0][3:].strip()  # e.g., "OFF100 200 0" → "100 200 0"
        else:
            raise ValueError(f"{off_path} is not a valid OFF file.")

    if lines[0] == 'OFF':
        header = lines[1]
        data_start = 2
    else:
        header = lines[0]
        data_start = 1

    try:
        v_count, f_count, _ = map(int, header.strip().split())
    except ValueError as e:
        raise ValueError(f"Failed to parse header in {off_path}: {header}") from e

    vertices = lines[data_start:data_start + v_count]
    faces = lines[data_start + v_count:data_start + v_count + f_count]

    with open(obj_path, 'w') as f:
        for v in vertices:
            f.write('v ' + v + '\n')
        for face in faces:
            parts = face.strip().split()
            if parts[0] != '3':
                continue  # skip non-triangle faces
            idx = [int(i) + 1 for i in parts[1:4]]
            f.write(f'f {idx[0]} {idx[1]} {idx[2]}\n')


folders = ['airplane', 'bathtub', 'bed', 'bench', 'bookshelf',
           'bottle', 'bowl', 'car', 'chair', 'cone',
           'cup', 'curtain', 'desk', 'door', 'dresser',
           'flower_pot', 'glass_box', 'guitar', 'keyboard',
           'lamp', 'laptop', 'mantel', 'monitor', 'night_stand',
           'person', 'piano', 'plant', 'radio', 'range_hood',
           'sink', 'sofa', 'stairs', 'stool', 'table',
           'tent', 'toilet', 'tv_stand', 'vase', 'wardrobe', 'xbox']

# Example: convert all chairs
import glob
for folder in folders:
    os.makedirs(f'converted/{folder}/train', exist_ok=True)
    for off_file in glob.glob(f'ModelNet40/{folder}/train/*.off'):
        filename = os.path.basename(off_file).replace('.off', '.obj')
        off_to_obj(off_file, f'converted/{folder}/train/{filename}')

    os.makedirs(f'converted/{folder}/test', exist_ok=True)
    for off_file in glob.glob(f'ModelNet40/{folder}/test/*.off'):
        filename = os.path.basename(off_file).replace('.off', '.obj')
        off_to_obj(off_file, f'converted/{folder}/test/{filename}')
