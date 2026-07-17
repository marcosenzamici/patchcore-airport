import os
from PIL import Image

# 🔧 Imposta qui la cartella di input e output
input_folder = "InPista_30Kmh_Pulito"
output_folder = "InPista_30Kmh_Pulito_jpg"

# 🔧 Formati supportati
valid_ext = (".tiff", ".tif", ".png", ".bmp", ".webp", ".jpeg", ".jpg")

os.makedirs(output_folder, exist_ok=True)

count = 0

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.lower().endswith(valid_ext):
            input_path = os.path.join(root, file)

            # Mantieni la struttura delle cartelle
            relative_path = os.path.relpath(root, input_folder)
            output_subfolder = os.path.join(output_folder, relative_path)
            os.makedirs(output_subfolder, exist_ok=True)

            # Nome file .jpg
            output_path = os.path.join(
                output_subfolder,
                os.path.splitext(file)[0] + ".jpg"
            )

            # Conversione
            img = Image.open(input_path).convert("RGB")
            img.save(output_path, "JPEG", quality=95)

            count += 1

print(f"Conversione completata! Immagini convertite: {count}")
