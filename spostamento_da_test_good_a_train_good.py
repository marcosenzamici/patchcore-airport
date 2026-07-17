import os
import random
import shutil
from pathlib import Path


def reduce_test_good_images():
    # ---- CONFIGURAZIONE PERCORSI ----
    TEST_GOOD_DIR = Path("/app/patchcore-few-shot/datasets/airport/runway/test/good")
    TRAIN_GOOD_DIR = Path("/app/patchcore-few-shot/datasets/airport/runway/train/good")
    TARGET_COUNT = 25
    # ---------------------------------

    # Ci assicuriamo che la cartella di destinazione esista
    TRAIN_GOOD_DIR.mkdir(parents=True, exist_ok=True)

    # Estensioni supportate per le immagini
    valid_extensions = {".jpg", ".jpeg", ".JPG", ".JPEG", ".png", ".PNG"}

    # Raccogli tutte le immagini presenti in test/good
    all_images = [
        f for f in os.listdir(TEST_GOOD_DIR) if Path(f).suffix in valid_extensions
    ]
    total_images = len(all_images)

    print(f"Immagini totali trovate in 'test/good': {total_images}")

    if total_images <= TARGET_COUNT:
        print(
            f"Il numero di immagini ({total_images}) è già inferiore o uguale a {TARGET_COUNT}. Nessuno spostamento necessario."
        )
        return

    # Seleziona casualmente le 25 immagini da MANTENERE
    images_to_keep = set(random.sample(all_images, TARGET_COUNT))
    
    # Identifica le immagini da SPOSTARE
    images_to_move = [img for img in all_images if img not in images_to_keep]

    print(f"Mantenimento di {len(images_to_keep)} immagini in 'test/good'...")
    print(f"Spostamento di {len(images_to_move)} immagini in 'train/good'...")

    # Esegui lo spostamento fisico dei file
    moved_count = 0
    for img_name in images_to_move:
        src_path = TEST_GOOD_DIR / img_name
        dst_path = TRAIN_GOOD_DIR / img_name
        
        try:
            shutil.move(src_path, dst_path)
            moved_count += 1
        except Exception as e:
            print(f"Errore nello spostamento di {img_name}: {e}")

    print("=" * 50)
    print("OPERAZIONE COMPLETATA:")
    print(f" - Immagini rimaste in 'test/good': {TARGET_COUNT}")
    print(f" - Immagini spostate con successo in 'train/good': {moved_count}")
    print("=" * 50)


if __name__ == "__main__":
    reduce_test_good_images()