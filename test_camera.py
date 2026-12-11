import argparse
import json
import os
import time
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "best_simple_cnn.keras"
DEFAULT_META_PATH = BASE_DIR / "evaluation_results.json"

CLASS_COLORS_BGR = {
    "Normal": (60, 180, 75),          # Green
    "Damaged_Cap": (0, 140, 255),     # Orange
    "Damaged_Label": (0, 215, 255),   # Yellow
    "Dented": (50, 50, 230),          # Red
}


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


def predict_frame(
    model: tf.keras.Model,
    frame_bgr: np.ndarray,
    img_size: tuple[int, int],
) -> np.ndarray:
    """Preprocess a BGR OpenCV frame and return class probabilities."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, img_size, interpolation=cv2.INTER_LINEAR)
    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    probs = model(batch, training=False).numpy()[0]
    return probs


def draw_overlay(
    frame_bgr: np.ndarray,
    class_names: list[str],
    probs: np.ndarray,
    fps: float,
    conf_threshold: float,
    paused: bool = False,
) -> np.ndarray:
    """Draw prediction label, probability bars, and key hints on the frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    top_idx = int(np.argmax(probs))
    top_class = class_names[top_idx]
    top_conf = float(probs[top_idx])

    if top_conf >= conf_threshold:
        color = CLASS_COLORS_BGR.get(top_class, (255, 200, 0))
        header_text = f"{top_class}: {top_conf * 100:.1f}%"
    else:
        color = (180, 180, 180)
        header_text = f"Uncertain ({top_class}: {top_conf * 100:.1f}%)"

    # Semi-transparent panel on top-left
    panel_w = min(360, w - 20)
    panel_h = 56 + len(class_names) * 24 + 12
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    # Colored status bar
    cv2.rectangle(canvas, (10, 10), (18, 10 + panel_h), color, -1)

    cv2.putText(
        canvas,
        header_text,
        (28, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
        cv2.LINE_AA,
    )

    status_right = "PAUSED" if paused else f"FPS: {fps:.1f}"
    cv2.putText(
        canvas,
        status_right,
        (10 + panel_w - 105, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    # Probability bars per class
    bar_x = 155
    bar_max_w = max(60, panel_w - bar_x - 55)
    for i, cls_name in enumerate(class_names):
        y = 68 + i * 24
        p = float(probs[i])
        cls_color = CLASS_COLORS_BGR.get(cls_name, (200, 200, 200))

        cv2.putText(
            canvas,
            cls_name,
            (28, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (bar_x, y - 11), (bar_x + bar_max_w, y + 3), (70, 70, 70), -1)
        fill_w = int(bar_max_w * p)
        if fill_w > 0:
            cv2.rectangle(canvas, (bar_x, y - 11), (bar_x + fill_w, y + 3), cls_color, -1)
        cv2.putText(
            canvas,
            f"{p * 100:4.1f}%",
            (bar_x + bar_max_w + 6, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

    # Bottom controls bar
    cv2.putText(
        canvas,
        "[Q / ESC] Keluar   [SPACE] Pause   [S] Simpan Foto",
        (12, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def run_single_image(
    model: tf.keras.Model,
    image_path: Path,
    class_names: list[str],
    img_size: tuple[int, int],
    conf_threshold: float,
    show: bool,
):
    """Run inference on a single image file (useful to verify without webcam)."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise FileNotFoundError(f"Gagal membaca gambar: {image_path}")

    t0 = time.perf_counter()
    probs = predict_frame(model, frame, img_size)
    dt = time.perf_counter() - t0
    fps = 1.0 / max(dt, 1e-6)

    top_idx = int(np.argmax(probs))
    print(f"Gambar    : {image_path}")
    print(f"Prediksi  : {class_names[top_idx]} ({probs[top_idx] * 100:.2f}%)")
    print("Probabilitas:")
    for name, p in zip(class_names, probs):
        print(f"  - {name:14s}: {p * 100:.2f}%")

    if show:
        annotated = draw_overlay(frame, class_names, probs, fps, conf_threshold)
        cv2.imshow("Test Gambar - Simple CNN", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def list_available_cameras(max_index: int = 5):
    """Probe camera indices and print available devices."""
    print(f"Memindai kamera (index 0..{max_index})...")
    found = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, frame = cap.read()
            shape = frame.shape if ret and frame is not None else "unknown"
            print(f"  - Index {idx}: TERSEDIA (resolusi={shape})")
            found.append(idx)
        cap.release()
    if not found:
        print("  Tidak ada kamera lokal yang terdeteksi.")


def apply_rotation(frame: np.ndarray, rotate_deg: int) -> np.ndarray:
    """Rotate frame clockwise by 0, 90, 180, or 270 degrees."""
    if rotate_deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotate_deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotate_deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def run_camera(
    model: tf.keras.Model,
    camera_source: int | str,
    class_names: list[str],
    img_size: tuple[int, int],
    conf_threshold: float,
    save_dir: Path,
    rotate_deg: int = 0,
):
    """Open webcam or phone camera stream URL and perform live classification."""
    if isinstance(camera_source, int):
        # Use CAP_DSHOW on Windows for faster local/virtual webcam initialization
        cap = cv2.VideoCapture(camera_source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_source)
    else:
        cap = cv2.VideoCapture(camera_source)

    if not cap.isOpened():
        raise RuntimeError(
            f"Kamera '{camera_source}' tidak dapat dibuka. "
            "Jika memakai kamera HP: pastikan Phone Link/DroidCam/Iriun/IP Webcam aktif, "
            "atau jalankan --list-cameras untuk cek index kamera."
        )

    window_name = "Live Camera Test - Deteksi Kerusakan Botol"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    print("Kamera aktif. Tekan Q atau ESC untuk keluar, SPACE untuk pause, S untuk simpan.")

    paused = False
    last_frame = None
    last_probs = np.zeros(len(class_names), dtype=np.float32)
    fps = 0.0

    # Warmup inference
    ret, warm_frame = cap.read()
    if ret and warm_frame is not None:
        warm_frame = apply_rotation(warm_frame, rotate_deg)
        last_frame = warm_frame
        last_probs = predict_frame(model, warm_frame, img_size)

    try:
        while True:
            t_start = time.perf_counter()
            if not paused:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("Gagal membaca frame dari kamera.")
                    break
                frame = apply_rotation(frame, rotate_deg)
                last_frame = frame
                last_probs = predict_frame(model, frame, img_size)
                dt = time.perf_counter() - t_start
                inst_fps = 1.0 / max(dt, 1e-6)
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            if last_frame is not None:
                display = draw_overlay(
                    last_frame, class_names, last_probs, fps, conf_threshold, paused=paused
                )
                cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # q or ESC
                break
            elif key == 32:  # SPACE
                paused = not paused
            elif key in (ord("s"), ord("S")) and last_frame is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_file = save_dir / f"capture_{ts}.jpg"
                annotated = draw_overlay(
                    last_frame, class_names, last_probs, fps, conf_threshold, paused=paused
                )
                cv2.imwrite(str(out_file), annotated)
                print(f"Tangkapan disimpan ke: {out_file}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Live camera test untuk model Simple CNN Deteksi Kerusakan Kemasan Botol"
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="0",
        help="Index kamera (0, 1, ...) atau URL stream kamera HP (mis. http://192.168.1.5:8080/video)",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Cek daftar index kamera yang terdeteksi di Windows lalu keluar",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Putar frame kamera searah jarum jam (0, 90, 180, 270)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path ke file model .keras (default: {DEFAULT_MODEL_PATH.name})",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.50,
        help="Ambang batas confidence tampilan (default: 0.50)",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=BASE_DIR / "captures",
        help="Folder penyimpanan saat menekan tombol S",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Opsional: uji pada 1 file gambar tanpa membuka kamera",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Dengan --image, jangan tampilkan window GUI",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list_cameras:
        list_available_cameras()
        return

    if not args.model.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {args.model}")

    class_names, img_size = load_metadata(DEFAULT_META_PATH)
    print(f"Memuat model: {args.model}")
    model = tf.keras.models.load_model(args.model)
    print(f"Kelas: {class_names}, ukuran input: {img_size}")

    if args.image is not None:
        run_single_image(
            model,
            args.image,
            class_names,
            img_size,
            args.confidence,
            show=not args.no_show,
        )
    else:
        camera_source: int | str = (
            int(args.camera) if args.camera.isdigit() else args.camera
        )
        run_camera(
            model,
            camera_source,
            class_names,
            img_size,
            args.confidence,
            args.save_dir,
            rotate_deg=args.rotate,
        )


if __name__ == "__main__":
    main()
