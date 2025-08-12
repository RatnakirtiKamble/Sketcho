import csv
import os

FOLDERS = [
    'airplane', 'bed', 'bench', 'bookshelf', 'bottle',
    'bowl', 'cabinet', 'car', 'chair', 'cone',
    'cup', 'curtain', 'desk', 'door', 'faucet',
    'guitar', 'keyboard', 'lamp', 'laptop', 'microwave',
    'monitor', 'night_stand', 'person', 'piano',
    'plant', 'radio', 'range_hood', 'sink', 'sofa',
    'stool', 'table', 'tent', 'toilet', 'tv_stand',
    'vase', 'wardrobe', 'xbox'
]

with open('Annotations/sketchToSDF.csv', 'w', newline='') as manifest_file:
    writer = csv.writer(manifest_file)
    writer.writerow(['source_sdf', 'category', 'split', 'front_view', 'top_view', 'side_view'])

    for folder in FOLDERS:
        for split in ['train', 'test']:
            input_dir = f'Datasets/SDF_Data/{folder}/{split}'
            if os.path.exists(input_dir):
                for file in os.listdir(input_dir):
                    if file.endswith('.npz'):
                        voxel_path = os.path.join(input_dir, file)
                        base_name = os.path.splitext(file)[0]
            
                        front_png = f'Datasets/Sketches/{folder}/{split}/{base_name}_front.png'
                        top_png = f'Datasets/Sketches/{folder}/{split}/{base_name}_top.png'
                        side_png = f'Datasets/Sketches/{folder}/{split}/{base_name}_side.png'

                        if all(os.path.exists(p) for p in [front_png, top_png, side_png]):
                            writer.writerow([voxel_path, folder, split, front_png, top_png, side_png])
