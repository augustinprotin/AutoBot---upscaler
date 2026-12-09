
from pathlib import Path
from PIL import Image
import numpy as np

ALLOWED_FACTORS = (2, 4, 8, 16, 32, 64)


def pixelise_image(img: Image.Image, factor: int = 2) -> Image.Image:
    """
    Effectue un Average Pooling factor x factor sur une image PIL.
    """
    if factor not in ALLOWED_FACTORS:
        raise ValueError(f"Facteur invalide : {factor}. Valeurs autorisées : {ALLOWED_FACTORS}")

    rgb = img.convert("RGB")
    pixels = np.array(rgb, dtype=np.float32)
    height, width, _ = pixels.shape

    new_height = height // factor
    new_width = width // factor
    if new_height < 1 or new_width < 1:
        raise ValueError(
            f"L'image ({width}x{height}) est trop petite pour un facteur ÷{factor}."
        )

    pixels = pixels[: new_height * factor, : new_width * factor]
    pooled = pixels.reshape(new_height, factor, new_width, factor, 3).mean(axis=(1, 3))

    return Image.fromarray(np.clip(pooled, 0, 255).astype(np.uint8), mode="RGB")


def pixelisation(image, numero, factor: int = 2):
    """
    Effectue un Average Pooling factor x factor sur une image.

    Paramètres :
        image : chemin vers l'image à traiter (str ou Path)
        numero : numéro attribué à l'image
        factor : facteur de réduction (2, 4, 8, 16, 32 ou 64)

    Sorties :
        image_output/Image_X.png
        image_output/image_X_pxl.png
    """

    # Chemin du dossier contenant le script
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "image_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Ouverture de l'image
    with Image.open(image) as img:
        original = img.convert("RGB")
        width, height = original.size
        pixelated = pixelise_image(original, factor=factor)

    new_width, new_height = pixelated.size

    # Sauvegarde de la copie originale
    original.save(output_dir / f"Image_{numero}.png", format="PNG")

    # Sauvegarde de l'image pixelisée
    pixelated.save(output_dir / f"image_{numero}_pxl.png", format="PNG")

    print(
        f"[OK] Image {numero} (÷{factor}) : "
        f"{width}x{height} -> "
        f"{new_width}x{new_height}"
    )

    return pixelated


def check_image_resolution():
    """
    Analyse les images du dossier image_input.
    Détecte les images dont chaque pixel est répété en blocs de 2x2
    et réduit leur résolution par 2 si nécessaire.
    """

    # Chemin du dossier contenant ce script
    script_dir = Path(__file__).resolve().parent
    input_dir = script_dir / "image_input"

    if not input_dir.exists():
        print(f"Dossier introuvable : {input_dir}")
        return

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}

    for image_path in input_dir.iterdir():

        if not image_path.is_file() or image_path.suffix.lower() not in extensions:
            continue

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                pixels = np.array(img)

            height, width, _ = pixels.shape

            # Vérification : dimensions paires nécessaires
            if width % 2 != 0 or height % 2 != 0:
                print(f"[OK] {image_path.name} : dimensions non compatibles")
                continue

            # Vérifie si chaque pixel est répété sur un bloc 2x2
            top_left = pixels[0::2, 0::2]
            top_right = pixels[0::2, 1::2]
            bottom_left = pixels[1::2, 0::2]
            bottom_right = pixels[1::2, 1::2]

            is_duplicated = (
                np.array_equal(top_left, top_right)
                and np.array_equal(top_left, bottom_left)
                and np.array_equal(top_left, bottom_right)
            )

            if is_duplicated:

                # Réduction de résolution par 2
                reduced = img.resize(
                    (width // 2, height // 2),
                    Image.Resampling.LANCZOS
                )

                # Remplacement de l'image originale
                reduced.save(image_path)

                print(
                    f"[CORRIGÉ] {image_path.name} : "
                    f"{width}x{height} -> "
                    f"{width // 2}x{height // 2}"
                )

            else:
                print(f"[OK] {image_path.name} : {width}x{height}")

        except Exception as e:
            print(f"[ERREUR] {image_path.name} : {e}")


def process_all_images():
    """
    Parcourt image_input, récupère les noms des images
    et lance pixelisation() sur chacune d'elles.
    """

    script_dir = Path(__file__).resolve().parent
    input_dir = script_dir / "image_input"

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}

    if not input_dir.exists():
        print("[ERREUR] Dossier image_input introuvable.")
        return []

    # Récupération des images
    images = sorted([
        file for file in input_dir.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    ])

    # Liste des noms
    image_names = [image.name for image in images]

    print(f"{len(images)} image(s) trouvée(s).")

    # Traitement de chaque image
    for numero, image in enumerate(images, start=1):
        print(f"[TRAITEMENT] {image.name}")
        pixelisation(image, numero)

    return image_names


# Exemple d'utilisation
if __name__ == "__main__":
    check_image_resolution()
    process_all_images()
