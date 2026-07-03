import os
import re

INPUT_DIR = r"C:\Users\MI PC\OneDrive\A limpiar"
OUTPUT_DIR = r"C:\Users\MI PC\OneDrive\Documentos\downloads_subs_limpio"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def limpiar_texto(texto):
    texto = texto.lower()

    # eliminar cosas raras
    texto = re.sub(r'\d+', '', texto)
    texto = re.sub(r'\s+', ' ', texto)

    # separar frases (aproximación)
    texto = re.sub(r'([.!?])', r'\1\n', texto)

    # arreglos básicos
    texto = texto.replace(" .", ".")
    texto = texto.replace(" ,", ",")

    return texto.strip()

for root, dirs, files in os.walk(INPUT_DIR):
    for file in files:
        if file.endswith(".txt"):
            ruta = os.path.join(root, file)

            with open(ruta, encoding="utf-8") as f:
                texto = f.read()

            limpio = limpiar_texto(texto)

            output_path = os.path.join(OUTPUT_DIR, file)

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(limpio)

print("✅ Limpieza básica completada")