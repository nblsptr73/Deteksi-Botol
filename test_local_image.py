import argparse
import json
import os
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "best_simple_cnn.keras"
DEFAULT_META_PATH = BASE_DIR / "evaluation_results.json"
DEFAULT_IMAGE_PATH = Path(r"N:\Kampus\Semester 7\CNN\WhatsApp Image 2026-12-09 at 17.32.43.jpeg")



def load_metadata(meta_path: Path) -> tuple[list[str], tuple[int, int]]:
    """Load class names and input size from evaluation_results.json if available."""
    default_classes = ["Damaged_Cap", "Damaged_Label", "Dented", "Normal"]
    default_size = (128, 128)
    if not meta_path.exists():
        return default_classes, default_size

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    class_names = meta.get("class_names", default_classes)
    img_size = tuple(meta.get("img_size", default_size))
    return class_names, (int(img_size[0]), int(img_size[1]))


def predict_local_image(
    image_path: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    save_output: Path | None = None,
    show: bool = False,
):
    """Run Simple CNN classification on a local image file."""
    if not image_path.exists():
        raise FileNotFoundError(f"File gambar tidak ditemukan: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

    class_names, img_size = load_metadata(meta_path)
    model = tf.keras.models.load_model(model_path)

    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        im_rgb = im.convert("RGB").resize(img_size, Image.BILINEAR)
        arr = np.asarray(im_rgb, dtype=np.float32)

    batch = np.expand_dims(arr, axis=0)
    probs = model(batch, training=False).numpy()[0]

    top_idx = int(np.argmax(probs))
    top_class = class_names[top_idx]
    top_conf = float(probs[top_idx])

    print(f"Gambar    : {image_path}")
    print(f"Prediksi  : {top_class} ({top_conf * 100:.2f}%)")
    print("Probabilitas:")
    for name, p in zip(class_names, probs):
        print(f"  - {name:14s}: {p * 100:.2f}%")

    if save_output is not None or show:
        frame = cv2.imread(str(image_path))
        if frame is not None:
            cv2.rectangle(frame, (10, 10), (380, 62), (20, 20, 20), -1)
            color = (60, 180, 75) if top_class == "Normal" else (0, 140, 255)
            cv2.putText(
                frame,
                f"{top_class}: {top_conf * 100:.1f}%",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                color,
                2,
                cv2.LINE_AA,
            )
            if save_output is not None:
                save_output.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(save_output), frame)
                print(f"Hasil anotasi disimpan ke: {save_output}")
            if show:
                cv2.imshow("Test Gambar Lokal - Simple CNN", frame)
                cv2.waitKey(0)
                cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Test gambar lokal dengan model Simple CNN")
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Path gambar lokal yang akan diuji",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Opsional: simpan gambar hasil prediksi",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Tampilkan jendela gambar hasil prediksi",
    )
    args = parser.parse_args()

    predict_local_image(
        image_path=args.image,
        save_output=args.save,
        show=args.show,
    )


if __name__ == "__main__":
    main()
