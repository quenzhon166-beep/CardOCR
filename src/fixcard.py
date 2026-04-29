"""Detect and rectify payment card images.

This script scans an input directory for card photos, detects the card outline,
optionally applies a perspective transform, and writes rectified images plus
debug visualizations.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np


DEFAULT_INPUT_DIR = Path(r"D:\wcv\inputs")
DEFAULT_OUTPUT_DIR = Path(r"D:\wcv\fix")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
CARD_ASPECT_RATIO_RANGE = (1.3, 1.9)
CARD_MIN_AREA_RATIO = 0.05
HORIZONTAL_ANGLE_TOLERANCE_DEGREES = 5.0


def order_points(points: np.ndarray) -> np.ndarray:
    """Return four points ordered as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")

    sums = points.sum(axis=1)
    rect[0] = points[np.argmin(sums)]
    rect[2] = points[np.argmax(sums)]

    diffs = np.diff(points, axis=1)
    rect[1] = points[np.argmin(diffs)]
    rect[3] = points[np.argmax(diffs)]

    return rect


def warp_card(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a perspective transform so the detected card fills the output image."""
    rect = order_points(points)
    top_left, top_right, bottom_right, bottom_left = rect

    width_bottom = np.linalg.norm(bottom_right - bottom_left)
    width_top = np.linalg.norm(top_right - top_left)
    output_width = int(max(width_bottom, width_top))

    height_right = np.linalg.norm(top_right - bottom_right)
    height_left = np.linalg.norm(top_left - bottom_left)
    output_height = int(max(height_right, height_left))

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype="float32",
    )

    transform = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, transform, (output_width, output_height))


def normalize_min_area_rect_angle(rect: tuple) -> float:
    """Normalize OpenCV minAreaRect angle so near-horizontal cards are near 0 degrees."""
    (_, _), (width, height), angle = rect
    if width < height:
        angle += 90.0
    return float(angle)


def detect_card(image: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Detect the most plausible card rectangle in an image.

    Returns the four rectangle points and a flag indicating whether the card is
    already nearly horizontal.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, False

    image_height, image_width = image.shape[:2]
    image_area = image_height * image_width

    best_box = None
    best_area = 0.0
    best_rect = None

    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < CARD_MIN_AREA_RATIO * image_area:
            continue

        rect = cv2.minAreaRect(contour)
        (_, _), (rect_width, rect_height), _ = rect
        if rect_width == 0 or rect_height == 0:
            continue

        aspect_ratio = max(rect_width, rect_height) / min(rect_width, rect_height)
        min_ratio, max_ratio = CARD_ASPECT_RATIO_RANGE
        if not (min_ratio < aspect_ratio < max_ratio):
            continue

        rect_area = rect_width * rect_height
        if rect_area > best_area:
            best_area = rect_area
            best_box = cv2.boxPoints(rect).astype("float32")
            best_rect = rect

    if best_box is None or best_rect is None:
        return None, False

    angle = normalize_min_area_rect_angle(best_rect)
    already_horizontal = abs(angle) < HORIZONTAL_ANGLE_TOLERANCE_DEGREES
    return best_box, already_horizontal


def save_debug_image(path: Path, image: np.ndarray, box: np.ndarray | None) -> None:
    """Write a debug image showing the detected card boundary and corner order."""
    debug_image = image.copy()

    if box is not None:
        box_i = box.astype(int)
        cv2.drawContours(debug_image, [box_i], -1, (0, 255, 0), 3)

        for index, point in enumerate(box_i):
            cv2.circle(debug_image, tuple(point), 8, (0, 0, 255), -1)
            cv2.putText(
                debug_image,
                str(index),
                (point[0] + 10, point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

    cv2.imwrite(str(path), debug_image)


def iter_image_paths(input_dir: Path) -> list[Path]:
    """Return supported image files from a directory."""
    paths = [Path(path) for path in glob.glob(str(input_dir / "*.*"))]
    return sorted(path for path in paths if path.suffix.lower() in IMAGE_EXTENSIONS)


def process_image(path: Path, output_dir: Path) -> bool:
    """Rectify one image and return whether processing succeeded."""
    image = cv2.imread(str(path))
    if image is None:
        print(f"[WARN] {path.name}: image could not be read")
        return False

    box, already_horizontal = detect_card(image)
    save_debug_image(output_dir / f"{path.stem}_debug.jpg", image, box)

    if box is None:
        print(f"[FAIL] {path.stem}: card not detected")
        return False

    rectified = image if already_horizontal else warp_card(image, box)
    output_path = output_dir / f"{path.stem}_rectified.jpg"
    cv2.imwrite(str(output_path), rectified)
    print(f"[OK] {path.name} -> {output_path}")
    return True


def process_directory(input_dir: Path, output_dir: Path) -> tuple[int, int]:
    """Process all supported images in a directory and return success/total counts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = iter_image_paths(input_dir)

    success_count = 0
    for path in image_paths:
        if process_image(path, output_dir):
            success_count += 1

    return success_count, len(image_paths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and rectify card images.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing source images. Default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for rectified images and debug files. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    success_count, total_count = process_directory(args.input_dir, args.output_dir)
    print(f"Done. Processed {success_count}/{total_count} images.")


if __name__ == "__main__":
    main()
