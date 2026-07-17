import os
import xml.etree.ElementTree as ET
import cv2
from ultralytics import SAM

# 1. Carica il modello SAM 3 dal tuo percorso locale
model = SAM("sam2_b.pt")  

# 2. Definisci i percorsi delle cartelle del tuo dataset
XML_DIR = "/app/anomaly_xml/Annotations"
IMAGE_DIR = "/app/patchcore-few-shot/datasets/runway/test/anomaly/"
OUTPUT_DIR = "/app/patchcore-few-shot/datasets/runway/ground_truth/anomaly"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# 3. Cicla su tutti i file XML presenti nella cartella
for xml_file in os.listdir(XML_DIR):
    if not xml_file.endswith('.xml'):
        continue
        
    # Ottieni il nome base senza estensione (es. "foto1")
    base_name = os.path.splitext(xml_file)[0]
    
    # costruzione nome del file
    img_name = f"{base_name}.jpg"
    img_path = os.path.join(IMAGE_DIR, img_name)
    xml_path = os.path.join(XML_DIR, xml_file)
            
    # Se non trova l'immagine associata all'XML, salta il file
    if img_name is None:
        print(f"Attenzione: Nessuna immagine trovata per {xml_file}. Salto.")
        continue
        
    img_path = os.path.join(IMAGE_DIR, img_name)
    xml_path = os.path.join(XML_DIR, xml_file)
    
    # Analizza l'XML ed estrae i bounding box
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    bboxes = []
    for obj in root.findall('object'):
        bndbox = obj.find('bndbox')
        xmin = int(float(bndbox.find('xmin').text))
        ymin = int(float(bndbox.find('ymin').text))
        xmax = int(float(bndbox.find('xmax').text))
        ymax = int(float(bndbox.find('ymax').text))
        bboxes.append([xmin, ymin, xmax, ymax])
    
    # Se ci sono box, genera le maschere con SAM 3
    if bboxes:
        results = model.predict(source=img_path, bboxes=bboxes, verbose=False)
        
        for result in results:
            if result.masks is not None:
                for i, mask in enumerate(result.masks.data):
                    # Converte la maschera in una matrice binaria (bianco e nero)
                    mask_np = (mask.cpu().numpy() * 255).astype("uint8")
                    
                    # Salva la maschera usando lo stesso nome base (es. "foto1_mask_0.png")
                    mask_filename = f"{base_name}_mask_{i}.png"
                    cv2.imwrite(os.path.join(OUTPUT_DIR, mask_filename), mask_np)

print("Elaborazione completata con SAM 3!")