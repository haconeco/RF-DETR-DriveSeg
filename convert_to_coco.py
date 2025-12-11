
import os
import json
import cv2
import numpy as np
import csv
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import tqdm

# Paths
DATA_DIR = "data"
IMAGES_DIR = os.path.join(DATA_DIR, "images")
LABELS_DIR = os.path.join(DATA_DIR, "labels")
RLMD_CSV = os.path.join(DATA_DIR, "rlmd.csv")

def load_categories(csv_path):
    categories = []
    color_map = {} # (R, G, B) -> class_id
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            try:
                class_id = int(row[0])
                name = row[1]
                r = int(row[2])
                g = int(row[3])
                b = int(row[4])
                
                categories.append({
                    "id": class_id,
                    "name": name,
                    "supercategory": "road_marking"
                })
                
                color_map[(r, g, b)] = class_id
            except ValueError:
                continue
    return categories, color_map

def process_image(task):
    img_path, label_path, image_id, color_map = task
    
    img = cv2.imread(img_path)
    if img is None:
        return None, []
    height, width = img.shape[:2]
    
    image_info = {
        "id": image_id,
        "file_name": os.path.basename(img_path),
        "height": height,
        "width": width,
        "date_captured": datetime.now().isoformat()
    }
    
    label_img = cv2.imread(label_path)
    if label_img is None:
        return image_info, []

    label_img = cv2.cvtColor(label_img, cv2.COLOR_BGR2RGB)
    
    annotations = []
    
    # Speed up: Check if mask is empty
    if np.count_nonzero(label_img) == 0:
        return image_info, []

    # Iterate known categories instead of unique colors to avoid sorting large array?
    # Actually, getting unique colors is usually faster if the image has large uniform areas.
    # But np.unique was slow.
    # Let's try to just iterate the color map. There are 25 colors.
    # 25 inRange operations.
    
    ann_id_start = image_id * 1000 
    
    for color_tuple, class_id in color_map.items():
        if class_id == 0: continue
        
        # Check if color exists (fast check)
        # Using np.all on the huge array might be slow but let's trust cv2.inRange
        # Actually constructing the mask IS the cost.
        
        # Optimization: Use lower/upper bound to be equality
        lower = np.array(color_tuple, dtype=np.uint8)
        upper = np.array(color_tuple, dtype=np.uint8)
        
        mask = cv2.inRange(label_img, lower, upper)
        
        if cv2.countNonZero(mask) == 0:
            continue
            
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if cv2.contourArea(contour) < 20: 
                continue
            
            segmentation = contour.flatten().tolist()
            x, y, w, h = cv2.boundingRect(contour)
            
            # Ensure bbox is within image
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)
            
            annotation = {
                "id": ann_id_start + len(annotations),
                "image_id": image_id,
                "category_id": class_id,
                "segmentation": [segmentation],
                "area": float(cv2.contourArea(contour)),
                "bbox": [x, y, w, h],
                "iscrowd": 0
            }
            annotations.append(annotation)
            
    return image_info, annotations

def convert_subset(subset_name, categories, color_map):
    # Map 'val' to 'valid' if necessary, but we renamed folders so assume names match
    folder_name = subset_name
    
    subset_img_dir = os.path.join(IMAGES_DIR, folder_name)
    subset_lbl_dir = os.path.join(LABELS_DIR, folder_name)
    
    if not os.path.exists(subset_img_dir):
        print(f"Subset directory not found: {subset_img_dir}")
        return

    print(f"Converting {subset_name} set...")
    
    image_files = [f for f in os.listdir(subset_img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    tasks = []
    
    print(f"Found {len(image_files)} images.")

    for i, filename in enumerate(image_files):
        basename = os.path.splitext(filename)[0]
        label_filename = basename + ".png"
        label_path = os.path.join(subset_lbl_dir, label_filename)
        img_path = os.path.join(subset_img_dir, filename)
        
        if os.path.exists(label_path):
            tasks.append((img_path, label_path, i + 1, color_map))

    images_coco = []
    annotations_coco = []

    # Use max_workers=os.cpu_count()
    with ProcessPoolExecutor() as executor:
        # Use tqdm for progress
        results = list(tqdm.tqdm(executor.map(process_image, tasks), total=len(tasks)))
        
    for img_info, anns in results:
        if img_info:
            images_coco.append(img_info)
            annotations_coco.extend(anns)

    coco_output = {
        "info": {
            "description": f"RLMD Dataset - {subset_name}",
            "year": 2025,
            "date_created": datetime.now().isoformat()
        },
        "licenses": [],
        "images": images_coco,
        "annotations": annotations_coco,
        "categories": categories
    }
    
    # Save to the images directory as _annotations.coco.json
    output_json = os.path.join(subset_img_dir, "_annotations.coco.json")
    with open(output_json, 'w') as f:
        json.dump(coco_output, f)
    print(f"Saved {output_json}")

def main():
    categories, color_map = load_categories(RLMD_CSV)
    print(f"Loaded {len(categories)} categories.")
    
    convert_subset("train", categories, color_map)
    convert_subset("valid", categories, color_map)

if __name__ == "__main__":
    # Windows support for multiprocessing
    main()
