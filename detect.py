import os
import json
import fitz
from ultralytics import YOLO
import numpy as np
from PIL import Image
import io
import traceback
import cv2



MODEL_PATH = "runs/detect/armeta_yolov8n_run15/weights/best.pt"
OUTPUT_JSON_FILE = 'detection_report.json'
OUTPUT_DETECTIONS_DIR = 'detections'

os.makedirs(OUTPUT_DETECTIONS_DIR, exist_ok=True)

CLASS_MAP = {
    0: "signature",
    1: "stamp",
    2: "qr"
}

def normalize_yolo_to_abs(x_center, y_center, width, height, img_w, img_h):
    x_min = int((x_center - width / 2) * img_w)
    y_min = int((y_center - height / 2) * img_h)
    x_max = int((x_center + width / 2) * img_w)
    y_max = int((y_center + height / 2) * img_h)

    return x_min, y_min, x_max, y_max

def process_and_detect_pdf(pdf_path, model):
    print(f"Launching detection: {pdf_path}...")
    detection_report = {}

    try:
        doc = fitz.open(pdf_path)
        pdf_filename_full = os.path.basename(pdf_path)

        pdf_filename_base = os.path.splitext(pdf_filename_full)[0]
        pdf_output_dir = os.path.join(OUTPUT_DETECTIONS_DIR, pdf_filename_base)
        os.makedirs(pdf_output_dir, exist_ok=True)
        print(f"   screen saving: {pdf_output_dir}/")

        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            page_key = f'page_{page_index + 1}'

            matrix = fitz.Matrix(2, 2)
            pix = doc[page_index].get_pixmap(matrix=matrix)
            img_data = pix.tobytes("ppm")
            img_pil = Image.open(io.BytesIO(img_data))

            img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            img_w, img_h = img_pil.size

            results = model.predict(img_cv, verbose=False)[0] 

            img_with_boxes = results.plot()

            output_image_path = os.path.join(pdf_output_dir, f"{page_key}.png")
            cv2.imwrite(output_image_path, img_with_boxes)
            print(f"   SCREEN SAVED for {page_key}")

            page_annotations = []

            if results:

                boxes = results[0].boxes.xywhn.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy()

                for i in range (len(boxes)):
                    box_yolo = boxes[i]
                    conf = confs[i]
                    class_id = int(classes[i])

                    x_min, y_min, x_max, y_max = normalize_yolo_to_abs(
                        box_yolo[0], box_yolo[1], box_yolo[2], box_yolo[3], img_w, img_h
                    )

                    page_annotations.append({
                        "category": CLASS_MAP.get(class_id, "unknown"),
                        "confidence": float(conf),
                        "bbox": {
                            "x_min": x_min,
                            "y_min": y_min,
                            "width": x_max-x_min,
                            "height": y_max - y_min
                        },
                        "page_size": {
                            "width": img_w,
                            "height": img_h
                        }
                    })
                if page_annotations:
                    if pdf_filename_full not in detection_report:
                        detection_report[pdf_filename_full] = {}

                    detection_report[pdf_filename_full][page_key] = page_annotations
                    print(f"Page: {page_key} Found objects: {len(page_annotations)}")
        doc.close()
    
    except Exception as e:
        print(f"Error in {pdf_path}: {e}")
        traceback.print_exc()
    return detection_report


if __name__ == "__main__":
    try:
        model = YOLO(MODEL_PATH)
        print(f"{MODEL_PATH} installed successfully")
    except Exception as e:
        print(f"Could not to install model from {MODEL_PATH}")
        print(e)
        exit()
    
    pdfs_dir = 'test'
    if os.path.exists(pdfs_dir):
        print("\n📂 Available pdf-files in 'test/':")
        available_pdfs = [f for f in os.listdir(pdfs_dir) if f.lower().endswith('.pdf')]
        for name in available_pdfs:
            print(f"- {name}")
    else:
        print(f"Warning: folder '{pdfs_dir}' not found.")
    
    while True:
        
        pdf_name = input("Enter whole name of pdf for detection (for example, АПЗ-2.pdf): ")
        
        TEST_PDF_PATH = os.path.join('test', pdf_name)

        if os.path.exists(TEST_PDF_PATH):
            break
        else:
            print(f"Error: '{TEST_PDF_PATH}' not found. Be sure that it is in folder /test")
    
    final_report = process_and_detect_pdf(TEST_PDF_PATH, model)

    with open(OUTPUT_JSON_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_report, f, ensure_ascii=False, indent=4)
    
    cv2.waitKey(0)
    print(f"n--- DONE!")
    print(f"JSON-file: {OUTPUT_JSON_FILE}")