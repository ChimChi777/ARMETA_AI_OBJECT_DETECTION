import os
import json
import fitz
from PIL import Image

PDFS_DIR = 'pdfs'
ANNOTATIONS_FILE = 'selected_annotations.json'

OUTPUT_IMAGES_DIR = 'data/images'
OUTPUT_LABELS_DIR = 'data/labels'

os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABELS_DIR, exist_ok=True)

CLASS_MAP = {
    "signature": 0,
    "stamp": 1,
    "qr": 2
}
NUM_CLASSES = len(CLASS_MAP)

def convert_bbox_to_yolo(bbox_json, img_width, img_height):
    center_x = (bbox_json['x'] + (bbox_json['width'] / 2))
    center_y = (bbox_json['y'] + (bbox_json['height'] / 2))

    yolo_center_x = center_x / img_width
    yolo_center_y = center_y / img_height
    yolo_width = bbox_json['width'] / img_width
    yolo_height = bbox_json['height'] / img_height

    return yolo_center_x, yolo_center_y, yolo_width, yolo_height

def process_dataset():

    with open(ANNOTATIONS_FILE, 'r', encoding='utf-8') as f:
        annotations_data = json.load(f)
    
    processed_files = 0
    total_annotations = 0

    for pdf_filename, pages_data in annotations_data.items():
        pdf_path = os.path.join(PDFS_DIR, pdf_filename)

        if not os.path.exists(pdf_path):
            print(f"File {pdf_path} not found. Continue.")
            continue

        try:
            doc = fitz.open(pdf_path)

            for page_index in range(len(doc)):
                page_key = f'page_{page_index + 1}'

                if page_key in pages_data:

                    page_info = pages_data[page_key]
                    original_w = page_info['page_size']['width']
                    original_h = page_info['page_size']['height']

                    matrix = fitz.Matrix(2, 2)
                    pix = doc[page_index].get_pixmap(matrix=matrix)

                    img_width = pix.width
                    img_height = pix.height

                    scale_factor_w = img_width / original_w
                    scale_factor_h = img_height / original_h

                    base_name = f"{pdf_filename.replace('.pdf', '')}_{page_key}"

                    img_path = os.path.join(OUTPUT_IMAGES_DIR, f"{base_name}.png")
                    pix.save(img_path)

                    label_path = os.path.join(OUTPUT_LABELS_DIR, f"{base_name}.txt")
                    yolo_annotations = []

                    for ann_data in page_info['annotations']:
                        
                        key = next(iter(ann_data))
                        ann = ann_data[key]

                        category_name = ann['category']
                        bbox_json = ann['bbox']

                        if category_name in CLASS_MAP:
                            class_id = CLASS_MAP[category_name]

                            scaled_x = bbox_json['x'] * scale_factor_w
                            scaled_y = bbox_json['y'] * scale_factor_h
                            scaled_w = bbox_json['width'] * scale_factor_w
                            scaled_h = bbox_json['height'] * scale_factor_h

                            yolo_x, yolo_y, yolo_w, yolo_h = convert_bbox_to_yolo(
                                {'x': scaled_x, 'y': scaled_y, "width": scaled_w, 'height': scaled_h},
                                img_width,
                                img_height
                            )

                            yolo_annotations.append(
                                f"{class_id} {yolo_x:.6f} {yolo_y:.6f} {yolo_w:.6f} {yolo_h:.6f}"
                            )
                            total_annotations += 1
                        else:
                            print(f" No match category: {category_name}. Continue")
                    
                    if yolo_annotations:
                        with open(label_path, 'w') as f:
                            f.write('\n'.join(yolo_annotations))
                        print(f" Number of completed annotations: {len(yolo_annotations)}, PNG name: {base_name}.png")
                        processed_files += 1
            doc.close()

        except Exception as e:
            print(f" Error in {pdf_filename}: {e}")

    print(f"\n--- DATA PREPARED TOTALLY ---")
    print(f"All processed files number: {processed_files}")
    print(f"All created YOLO-annotations: {total_annotations}")

process_dataset()            
                    
