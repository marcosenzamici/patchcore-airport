import os
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


def get_anomaly_type(xml_path):
    """Estrae la tipologia di anomalia (<name>) dal file XML."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        obj = root.find("object")
        if obj is not None:
            name_tag = obj.find("name")
            if name_tag is not None and name_tag.text:
                return name_tag.text.strip()
    except Exception as e:
        print(f"Errore nella lettura del file XML {xml_path}: {e}")
    return "Unknown"


def clean_and_sample_dataset_round_robin():
    # ---- CONFIGURAZIONE PERCORSI ----
    IMAGE_DIR = Path("/app/patchcore-few-shot/datasets/airport/runway/test/anomaly")
    MASK_DIR = Path("/app/patchcore-few-shot/datasets/airport/runway/ground_truth/anomaly")
    XML_DIR = Path("/app/anomaly_xml/Annotations")
    TARGET_COUNT = 25
    # ---------------------------------

    # Estensioni supportate per le immagini
    valid_img_extensions = {".jpg", ".jpeg", ".png", ".JPG", ".PNG"}

    # Mappature utili per l'algoritmo
    category_to_stems = defaultdict(list)
    
    # Iniziamo scansionando i file immagine effettivi nella cartella
    all_img_files = [f for f in os.listdir(IMAGE_DIR) if Path(f).suffix in valid_img_extensions]
    
    print("Fase 1: Verifica corrispondenza Immagine <-> Maschera <-> XML...")
    
    # Lista di tutti i file validi (completi di tutto)
    valid_stems = set()
    
    for img_file in all_img_files:
        stem = Path(img_file).stem
        
        # Definiamo i percorsi attesi per maschera (.png) e xml (.xml)
        mask_file = f"{stem}.png"
        mask_path = MASK_DIR / mask_file
        xml_path = XML_DIR / f"{stem}.xml"
        
        # Verifica la tripla corrispondenza sul nome del file
        if mask_path.exists() and xml_path.exists():
            # Il file ha immagine, maschera e XML associato. È valido!
            category = get_anomaly_type(xml_path)
            category_to_stems[category].append(stem)
            valid_stems.add(stem)

    categories = list(category_to_stems.keys())
    print(f"\nCategorie rilevate nei file XML validi: {categories}")
    for cat, stems in category_to_stems.items():
        print(f"  - {cat}: {len(stems)} coppie complete disponibili")

    # ---- ALGORITMO DI SELEZIONE BILANCIATO (Max 25) ----
    selected_stems = set()

    # Passo A: Garantisci almeno 1 immagine per tipologia (se disponibile)
    for cat in categories:
        if category_to_stems[cat] and len(selected_stems) < TARGET_COUNT:
            chosen = random.choice(category_to_stems[cat])
            selected_stems.add(chosen)
            category_to_stems[cat].remove(chosen)

    # Passo B: Riempimento Round-Robin (Turnazione Ciclica tra le Categorie)
    # Evita che le categorie più grandi monopolizzino i posti rimanenti
    category_index = 0
    
    while len(selected_stems) < TARGET_COUNT:
        # Crea una lista delle sole categorie che hanno ancora immagini disponibili
        active_categories = [cat for cat in categories if len(category_to_stems[cat]) > 0]
        if not active_categories:
            break  # Non ci sono più file completi da poter selezionare in nessuna categoria

        # Ordina le categorie attive per mantenere l'ordine ciclico costante
        active_categories.sort()
        
        # Scegli la categoria successiva usando l'indice a rotazione (Round-Robin)
        cat = active_categories[category_index % len(active_categories)]
        
        # Scegli randomicamente un'immagine all'interno di QUELLA specifica categoria
        chosen = random.choice(category_to_stems[cat])
        selected_stems.add(chosen)
        category_to_stems[cat].remove(chosen)
        
        # Passa al turno della categoria successiva
        category_index += 1

    print(f"\nSelezione completata. Saranno conservati {len(selected_stems)} elementi completi.")

    # ---- PROCESSO DI CANCELLAZIONE AUTOMATICA ----
    print("\nInizio pulizia automatica dei file non corrispondenti o in esubero...")

    # 1. Pulizia cartella Immagini
    deleted_imgs = 0
    for file in os.listdir(IMAGE_DIR):
        if Path(file).suffix in valid_img_extensions:
            file_stem = Path(file).stem
            if file_stem not in selected_stems:
                (IMAGE_DIR / file).unlink()
                deleted_imgs += 1

    # 2. Pulizia cartella Maschere (ground_truth)
    deleted_masks = 0
    for file in os.listdir(MASK_DIR):
        if Path(file).suffix in {".png", ".jpg", ".jpeg"}:
            file_stem = Path(file).stem
            if file_stem not in selected_stems:
                (MASK_DIR / file).unlink()
                deleted_masks += 1

    print("=" * 50)
    print(f"PULIZIA COMPLETATA CON SUCCESSO:")
    print(f" - Immagini totali conservate: {len(selected_stems)}")
    print(f" - Maschere totali conservate: {len(selected_stems)}")
    print(f" - Immagini eliminate (mancanti di maschera/xml o esubero): {deleted_imgs}")
    print(f" - Maschere eliminate (mancanti di immagine/xml o esubero): {deleted_masks}")
    print("=" * 50)


if __name__ == "__main__":
    clean_and_sample_dataset_round_robin()