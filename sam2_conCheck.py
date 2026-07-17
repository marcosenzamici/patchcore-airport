import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from ultralytics import SAM
import torch
 
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Esecuzione su dispositivo: {device}")
 
# Inizializzazione e spostamento sul device corretto
model = SAM("sam2_b.pt").to(device)

# Soglia di qualità
QUALITY_THRESHOLD = 0.88

# Percorsi
XML_DIR = "/app/anomaly_xml/Annotations"
IMAGE_DIR = "/app/patchcore-few-shot/datasets/runway/test/anomaly/"
OUTPUT_DIR = "/app/output_sam2_conCheck"

LOW_QUALITY_DIR = os.path.join(OUTPUT_DIR, "da_controllare")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOW_QUALITY_DIR, exist_ok=True)

# Report finale
total_xml = 0
matched_images = 0
missing_images = 0
low_quality_count = 0
perfect_masks = 0

for xml_file in os.listdir(XML_DIR):
    if not xml_file.endswith(".xml"):
        continue

    total_xml += 1
    base_name = os.path.splitext(xml_file)[0]
    xml_path = os.path.join(XML_DIR, xml_file)

    # Cerca SOLO .jpg
    img_path = os.path.join(IMAGE_DIR, f"{base_name}.jpg")

    if not os.path.exists(img_path):
        print(f" Nessuna immagine .jpg trovata per {xml_file}.")
        missing_images += 1
        continue

    matched_images += 1

    img = cv2.imread(img_path)
    if img is None:
        print(f"Immagine corrotta o non leggibile: {img_path}")
        missing_images += 1
        continue

    h, w, _ = img.shape

    # Estrazione bounding box
    tree = ET.parse(xml_path)
    root = tree.getroot()
    bboxes = []

    for obj in root.findall("object"):
        bndbox = obj.find("bndbox")
        bboxes.append([
            int(float(bndbox.find("xmin").text)),
            int(float(bndbox.find("ymin").text)),
            int(float(bndbox.find("xmax").text)),
            int(float(bndbox.find("ymax").text))
        ])

    if not bboxes:
        print(f" Nessun bounding box in {xml_file}.")
        continue

    # Segmentazione SAM2
    results = model.predict(source=img_path, bboxes=bboxes, verbose=False)

    final_combined_mask = np.zeros((h, w), dtype=np.uint8)
    is_low_quality = False

    for result in results:
        scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else []

        if result.masks is not None:
            for idx, mask in enumerate(result.masks.data):
                mask_np = (mask.cpu().numpy() * 255).astype("uint8")

                if mask_np.shape[:2] != (h, w):
                    mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)

                final_combined_mask = cv2.bitwise_or(final_combined_mask, mask_np)

                if idx < len(scores) and scores[idx] < QUALITY_THRESHOLD:
                    is_low_quality = True

    # Maschera completamente vuota → errore
    if np.sum(final_combined_mask) == 0:
        is_low_quality = True

    # Smistamento
    if is_low_quality:
        low_quality_count += 1

        cv2.imwrite(os.path.join(LOW_QUALITY_DIR, f"{base_name}.png"), final_combined_mask)

        colored_mask = np.zeros_like(img)
        colored_mask[final_combined_mask == 255] = [0, 0, 255]
        overlay = cv2.addWeighted(img, 0.7, colored_mask, 0.3, 0)

        cv2.imwrite(os.path.join(LOW_QUALITY_DIR, f"{base_name}_errore_visivo.jpg"), overlay)

        print(f"Maschera a bassa confidenza: {base_name}.png → da_controllare")
    else:
        perfect_masks += 1
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}.png"), final_combined_mask)

print("\n=== REPORT FINALE ===")
print(f"XML totali: {total_xml}")
print(f"Immagini .jpg trovate: {matched_images}")
print(f"Immagini mancanti: {missing_images}")
print(f"Maschere perfette: {perfect_masks}")
print(f"Maschere da controllare: {low_quality_count}")
print("Processo completato.")
