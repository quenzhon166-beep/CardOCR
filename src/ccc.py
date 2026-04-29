"""Template-based payment card number OCR.

The script locates the card-number band, segments candidate digit blobs, matches
them against a digit template image, and writes annotated result images plus
intermediate debug artifacts.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np


DEFAULT_IMAGES_DIR = Path(r"D:\wcv\images")
DEFAULT_DIGITS_PATH = Path(r"D:\wcv\images\digits.png")
DEFAULT_OUTPUT_DIR = Path(r"D:\wcv\outputs")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
TEMPLATE_SIZE = (57, 88)
MIN_RECOGNIZED_DIGITS = 12

Box = tuple[int, int, int, int]
RoiBox = tuple[int, int, int, int]
DigitTemplateMap = dict[int, np.ndarray]


def sort_boxes_left_to_right(boxes: list[Box]) -> list[Box]:
    return sorted(boxes, key=lambda box: box[0])


def build_digit_templates(digits_img_path: Path) -> DigitTemplateMap:
    """Extract 0-9 digit templates from a single template image."""
    image = cv2.imread(str(digits_img_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read digit template image: {digits_img_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) < 10:
        raise RuntimeError(f"Expected at least 10 digit contours in {digits_img_path}, got {len(contours)}")

    contour_indexes = [
        index
        for _, index in sorted(
            ((cv2.contourArea(contour), index) for index, contour in enumerate(contours)),
            reverse=True,
        )[:10]
    ]
    digit_contours = sorted(
        (contours[index] for index in contour_indexes),
        key=lambda contour: cv2.boundingRect(contour)[0],
    )

    templates: DigitTemplateMap = {}
    for digit, contour in enumerate(digit_contours):
        x, y, width, height = cv2.boundingRect(contour)
        roi = threshold[y : y + height, x : x + width]
        templates[digit] = cv2.resize(roi, TEMPLATE_SIZE)

    return templates


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    return clahe.apply(gray)


def enhance_dual_polarity(gray: np.ndarray) -> np.ndarray:
    """Enhance both bright-on-dark and dark-on-bright embossed text."""
    enhanced_gray = apply_clahe(gray)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    tophat = cv2.morphologyEx(enhanced_gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(enhanced_gray, cv2.MORPH_BLACKHAT, kernel)
    return cv2.max(tophat, blackhat)


def binarize_roi_for_grouping(roi_bgr: np.ndarray) -> np.ndarray:
    """Create a binary mask used to estimate card-number groups."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = apply_clahe(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    enhanced = cv2.max(tophat, blackhat)

    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel, iterations=1)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    if (binary > 0).mean() > 0.65:
        binary = cv2.bitwise_not(binary)
    return binary


def split_into_4_groups(mask_bin: np.ndarray) -> list[Box]:
    """Split a card-number mask into four horizontal groups when gaps are visible."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    mask = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel, iterations=1)

    height, width = mask.shape
    projection = (mask > 0).sum(axis=0).astype(np.float32)
    if projection.max() <= 1:
        return [(0, 0, width, height)]

    gap_threshold = 0.10 * projection.max()
    is_gap = projection < gap_threshold

    gaps: list[tuple[int, int]] = []
    in_gap = False
    start = 0
    for index, gap in enumerate(is_gap):
        if gap and not in_gap:
            in_gap = True
            start = index
        elif not gap and in_gap:
            in_gap = False
            if index - start > 10:
                gaps.append((start, index))

    if in_gap and len(is_gap) - start > 10:
        gaps.append((start, len(is_gap)))

    gap_centers = sorted(((start + end) // 2, end - start) for start, end in gaps)
    cuts = sorted(center for center, _ in sorted(gap_centers, key=lambda item: -item[1])[:3])

    if len(cuts) < 3:
        step = width // 4
        groups: list[Box] = []
        for index in range(4):
            x0 = index * step
            x1 = (index + 1) * step if index < 3 else width
            padding = int(0.03 * step)
            x0 = max(0, x0 - padding)
            x1 = min(width, x1 + padding)
            groups.append((x0, 0, x1 - x0, height))
        return groups

    boundaries = [0, *cuts, width]
    groups = []
    for index in range(4):
        x0, x1 = boundaries[index], boundaries[index + 1]
        if x1 - x0 >= 25:
            groups.append((x0, 0, x1 - x0, height))
    return groups


def score_number_roi_candidate(image: np.ndarray, rect: Box, image_shape: tuple[int, int]) -> float:
    """Score whether a detected rectangle is likely to contain a full card number."""
    image_height, image_width = image_shape
    x, y, width, height = rect
    area = width * height
    aspect_ratio = width / (height + 1e-6)

    if area < 0.006 * image_height * image_width:
        return -1e9
    if aspect_ratio < 3.0 or width < 0.45 * image_width:
        return -1e9
    if height < 12:
        return -1e9

    center_y = y + height / 2
    if not (0.40 * image_height <= center_y <= 0.80 * image_height):
        return -1e9

    roi = image[y : y + height, x : x + width]
    roi_binary = binarize_roi_for_grouping(roi)
    groups = split_into_4_groups(roi_binary)

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(roi_binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if component_count > 1 else np.array([])
    areas = areas[(areas > 20) & (areas < 8000)]
    foreground_ratio = float((roi_binary > 0).mean())

    score = 0.5 * aspect_ratio
    score += 30 if len(groups) == 4 else -20
    score -= abs(int(areas.size) - 20)
    score -= 50 * max(0.0, foreground_ratio - 0.55)
    return score


def merge_aligned_rectangles(rects: list[Box]) -> list[Box]:
    """Merge nearby rectangles that appear to belong to the same text line."""
    merged: list[list[int]] = []

    for x, y, width, height in sorted(rects, key=lambda rect: rect[0]):
        if not merged:
            merged.append([x, y, width, height])
            continue

        prev_x, prev_y, prev_width, prev_height = merged[-1]
        same_line = abs((y + height / 2) - (prev_y + prev_height / 2)) < 0.4 * max(height, prev_height)
        close_x = x - (prev_x + prev_width) < 40

        if same_line and close_x:
            new_x = min(prev_x, x)
            new_y = min(prev_y, y)
            new_width = max(prev_x + prev_width, x + width) - new_x
            new_height = max(prev_y + prev_height, y + height) - new_y
            merged[-1] = [new_x, new_y, new_width, new_height]
        else:
            merged.append([x, y, width, height])

    return [tuple(rect) for rect in merged]


def find_card_number_roi(image_bgr: np.ndarray) -> tuple[RoiBox | None, dict[str, np.ndarray]]:
    """Locate the likely card-number region in a full card image."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    enhanced = enhance_dual_polarity(gray)

    grad_x = cv2.Scharr(enhanced, cv2.CV_32F, 1, 0)
    grad_x = np.abs(grad_x)
    grad_x = (255 * (grad_x / (grad_x.max() + 1e-6))).astype(np.uint8)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (65, 9))
    closed = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    _, binary = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (55, 5))
    binary = cv2.dilate(binary, dilate_kernel, iterations=1)

    cleanup_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cleanup_kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cleanup_kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_height, image_width = binary.shape
    debug = {"enhance": enhanced, "grad_x": grad_x, "number_roi_mask": binary}

    if not contours:
        return None, debug

    rects = [cv2.boundingRect(contour) for contour in contours]
    merged_rects = merge_aligned_rectangles(rects)

    best_rect = None
    best_score = -1e9
    for rect in merged_rects:
        score = score_number_roi_candidate(image_bgr, rect, (image_height, image_width))
        if score > best_score:
            best_score = score
            best_rect = rect

    if best_rect is None or best_score < -1e8:
        return None, debug

    x, y, width, height = best_rect
    pad_x = int(0.06 * image_width)
    pad_y = int(0.35 * height)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(image_width, x + width + pad_x)
    y1 = min(image_height, y + height + pad_y)

    return (x0, y0, x1 - x0, y1 - y0), debug


def fallback_number_roi(card_bgr: np.ndarray) -> RoiBox:
    """Return a conservative central band when automatic ROI detection fails."""
    height, width = card_bgr.shape[:2]
    x1 = int(0.06 * width)
    x2 = int(0.94 * width)
    y1 = int(0.36 * height)
    y2 = int(0.66 * height)
    return (x1, y1, x2, y2)


def locate_number_roi(card_bgr: np.ndarray) -> RoiBox:
    roi_rect, _ = find_card_number_roi(card_bgr)
    if roi_rect is None:
        return fallback_number_roi(card_bgr)

    x, y, width, height = roi_rect
    return (x, y, x + width, y + height)


def ensure_digits_white(threshold: np.ndarray) -> np.ndarray:
    """Ensure the foreground digits are white on a black background."""
    if threshold.mean() > 127:
        return cv2.bitwise_not(threshold)
    return threshold


def preprocess_roi(
    roi_bgr: np.ndarray,
    debug_dir: Path | None = None,
    save_prefix: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare the card-number region for digit segmentation."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = apply_clahe(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    if gray.mean() < 120:
        background = cv2.GaussianBlur(gray, (51, 51), 0)
        gray = cv2.subtract(gray, background)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    threshold_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    threshold_adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    )
    threshold_otsu = ensure_digits_white(threshold_otsu)
    threshold_adaptive = ensure_digits_white(threshold_adaptive)

    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    threshold_otsu = cv2.morphologyEx(threshold_otsu, cv2.MORPH_OPEN, open_kernel, iterations=1)
    threshold_adaptive = cv2.morphologyEx(threshold_adaptive, cv2.MORPH_OPEN, open_kernel, iterations=1)
    threshold_otsu = cv2.morphologyEx(threshold_otsu, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    threshold_adaptive = cv2.morphologyEx(threshold_adaptive, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    threshold = threshold_adaptive if char_like_score(threshold_adaptive) > 1.3 * char_like_score(threshold_otsu) else threshold_otsu

    if debug_dir is not None and save_prefix:
        cv2.imwrite(str(debug_dir / f"{save_prefix}_roi_gray.jpg"), gray)
        cv2.imwrite(str(debug_dir / f"{save_prefix}_roi_thresh.jpg"), threshold)

    return gray, threshold


def char_like_score(threshold: np.ndarray) -> int:
    """Count components whose geometry resembles a single card digit."""
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = threshold.shape[:2]
    score = 0

    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        aspect_ratio = box_width / float(box_height + 1e-6)
        area = box_width * box_height

        if box_height < 0.15 * height or box_height > 0.95 * height:
            continue
        if box_width < 0.008 * width or box_width > 0.22 * width:
            continue
        if area < 0.0015 * (width * height):
            continue
        if aspect_ratio > 1.3:
            continue
        score += 1

    return score


def filter_aligned_boxes(boxes: list[Box], height: int) -> list[Box]:
    """Keep boxes whose vertical centers lie on the dominant digit baseline."""
    if not boxes:
        return boxes

    centers_y = np.array([y + box_height / 2 for _, y, _, box_height in boxes], dtype=np.float32)
    median_center_y = float(np.median(centers_y))
    tolerance = 0.28 * height
    return [
        box
        for box in boxes
        if abs((box[1] + box[3] / 2) - median_center_y) <= tolerance
    ]


def boxes_from_contours(threshold: np.ndarray) -> list[Box]:
    """Extract digit candidate boxes from a binary mask."""
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = threshold.shape[:2]
    boxes: list[Box] = []

    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        aspect_ratio = box_width / float(box_height + 1e-6)
        area = box_width * box_height

        if box_height < 0.14 * height or box_height > 0.98 * height:
            continue
        if box_width < 0.008 * width or box_width > 0.22 * width:
            continue
        if area < 0.001 * (width * height):
            continue
        if aspect_ratio > 1.3:
            continue
        boxes.append((x, y, box_width, box_height))

    return sort_boxes_left_to_right(filter_aligned_boxes(boxes, height))


def boxes_from_mser(gray: np.ndarray) -> list[Box]:
    """Use MSER as a fallback detector for digit-like regions."""
    height, width = gray.shape[:2]
    mser = cv2.MSER_create()
    regions, _ = mser.detectRegions(gray)

    boxes: list[Box] = []
    for points in regions:
        x, y, box_width, box_height = cv2.boundingRect(points.reshape(-1, 1, 2))
        aspect_ratio = box_width / float(box_height + 1e-6)
        area = box_width * box_height

        if box_height < 0.20 * height or box_height > 0.90 * height:
            continue
        if box_width < 0.008 * width or box_width > 0.22 * width:
            continue
        if area < 0.0010 * (width * height):
            continue
        if aspect_ratio > 1.3:
            continue
        boxes.append((x, y, box_width, box_height))

    deduped: list[Box] = []
    for box in sort_boxes_left_to_right(boxes):
        x, y, box_width, box_height = box
        duplicate = False
        for existing in deduped:
            ex, ey, ew, eh = existing
            same_center = abs((x + box_width / 2) - (ex + ew / 2)) < 5 and abs((y + box_height / 2) - (ey + eh / 2)) < 5
            if same_center:
                duplicate = True
                break
        if not duplicate:
            deduped.append(box)

    return sort_boxes_left_to_right(filter_aligned_boxes(deduped, height))


def match_digit(threshold: np.ndarray, box: Box, templates: DigitTemplateMap) -> tuple[str, float]:
    """Match one digit candidate against the 0-9 templates."""
    x, y, width, height = box
    roi = threshold[y : y + height, x : x + width]
    roi = cv2.resize(roi, TEMPLATE_SIZE)

    scores: dict[int, float] = {}
    best_digit = 0
    best_score = -1.0

    for digit, template in templates.items():
        score = float(cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED).max())
        scores[digit] = score
        if score > best_score:
            best_score = score
            best_digit = digit

    if best_digit == 0 and scores.get(6, -1) >= best_score - 0.03:
        return disambiguate_zero_and_six(roi, best_score)

    return str(best_digit), best_score


def disambiguate_zero_and_six(roi: np.ndarray, score: float) -> tuple[str, float]:
    """Use hole position to distinguish template matches between 0 and 6."""
    contours, hierarchy = cv2.findContours(roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hole_centers: list[float] = []

    if hierarchy is not None:
        for index, contour in enumerate(contours):
            if hierarchy[0][index][3] == -1:
                continue
            if cv2.contourArea(contour) < 30:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            hole_centers.append(moments["m01"] / moments["m00"])

    if not hole_centers:
        return "0", score

    hole_ratio = float(np.median(hole_centers)) / TEMPLATE_SIZE[1]
    return ("6" if hole_ratio > 0.58 else "0"), score


def split_wide_box_by_edges(gray: np.ndarray, box: Box, reference_width: int) -> list[Box]:
    """Split a wide connected component into likely single-digit boxes."""
    x, y, width, height = box
    sub_image = gray[y : y + height, x : x + width]
    if sub_image.size == 0:
        return [box]

    edges = cv2.Canny(sub_image, 50, 150)
    projection = np.sum(edges > 0, axis=0).astype(np.float32)
    if len(projection) < 10:
        return [box]

    smoothed_projection = cv2.GaussianBlur(projection.reshape(1, -1), (1, 19), 0).ravel()
    low_indexes = np.where(smoothed_projection <= np.percentile(smoothed_projection, 25))[0]

    cut_candidates: list[int] = []
    if len(low_indexes) > 0:
        start = int(low_indexes[0])
        previous = int(low_indexes[0])
        for index in low_indexes[1:]:
            index = int(index)
            if index == previous + 1:
                previous = index
                continue
            midpoint = (start + previous) // 2
            if 3 < midpoint < width - 3:
                cut_candidates.append(midpoint)
            start = previous = index

        midpoint = (start + previous) // 2
        if 3 < midpoint < width - 3:
            cut_candidates.append(midpoint)

    parts: list[Box] = []
    left = 0
    min_width = max(6, int(0.55 * reference_width))
    max_width = int(1.60 * reference_width)
    cut_candidates = sorted(set(cut_candidates))

    for _ in range(50):
        if left >= width - 1:
            break

        target = left + int(reference_width)
        lower = left + min_width
        upper = min(width - 1, left + max_width)

        best_cut = None
        best_distance = 1e9
        for candidate in cut_candidates:
            if lower <= candidate <= upper:
                distance = abs(candidate - target)
                if distance < best_distance:
                    best_distance = distance
                    best_cut = candidate

        if best_cut is None:
            best_cut = max(lower, min(upper, target))
        if best_cut <= left + 2:
            break

        segment_width = best_cut - left
        if segment_width >= min_width:
            parts.append((x + left, y, segment_width, height))
        left = best_cut

    if width - left >= min_width:
        parts.append((x + left, y, width - left, height))

    return parts if len(parts) > 1 else [box]


def recognize_digits_in_roi(
    roi_bgr: np.ndarray,
    templates: DigitTemplateMap,
    debug_dir: Path | None = None,
    save_prefix: str | None = None,
) -> tuple[str, list[Box]]:
    """Recognize a card-number string inside a cropped ROI."""
    gray, threshold = preprocess_roi(roi_bgr, debug_dir=debug_dir, save_prefix=save_prefix)

    boxes = boxes_from_contours(threshold)
    if len(boxes) < 10:
        boxes = boxes_from_mser(gray)
    if len(boxes) < 10:
        return "", []

    widths = sorted(box[2] for box in boxes)
    reference_width = max(widths[max(0, len(widths) // 4 - 1)], 8)

    split_boxes: list[Box] = []
    for box in boxes:
        if box[2] > 1.5 * reference_width:
            split_boxes.extend(split_wide_box_by_edges(gray, box, reference_width))
        else:
            split_boxes.append(box)

    boxes = sort_boxes_left_to_right(split_boxes)
    if len(boxes) < 10:
        return "", []

    candidates = []
    for box in boxes:
        digit, score = match_digit(threshold, box, templates)
        x, y, width, height = box
        candidates.append((x, y, width, height, digit, score))

    candidates = [candidate for candidate in candidates if candidate[5] >= 0.45]
    if len(candidates) < 12:
        candidates = sorted(candidates, key=lambda item: item[5], reverse=True)[:16]
    if len(candidates) > 16:
        candidates = sorted(candidates, key=lambda item: item[5], reverse=True)[:16]

    candidates = sorted(candidates, key=lambda item: item[0])
    digit_boxes = [(x, y, width, height) for x, y, width, height, _, _ in candidates]
    digits = [digit for _, _, _, _, digit, _ in candidates]

    return apply_group_spacing(digits, digit_boxes), digit_boxes


def apply_group_spacing(digits: list[str], digit_boxes: list[Box]) -> str:
    """Insert spaces between digit groups based on large horizontal gaps."""
    if not digits:
        return ""

    x_positions = [box[0] for box in digit_boxes]
    gaps = [
        x_positions[index + 1] - (x_positions[index] + digit_boxes[index][2])
        for index in range(len(x_positions) - 1)
    ]
    gap_threshold = max(10, int(np.percentile(gaps, 80))) if gaps else 999999

    spaced_digits: list[str] = []
    for index, digit in enumerate(digits):
        spaced_digits.append(digit)
        if index < len(gaps) and gaps[index] > gap_threshold:
            spaced_digits.append(" ")

    return "".join(spaced_digits)


def annotate(card_bgr: np.ndarray, roi_box: RoiBox, digits: str, digit_boxes_in_roi: list[Box]) -> np.ndarray:
    """Draw the detected ROI, digit boxes, and recognized text on the source card."""
    x1, y1, x2, y2 = roi_box
    output = card_bgr.copy()

    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for x, y, width, height in digit_boxes_in_roi:
        cv2.rectangle(output, (x1 + x, y1 + y), (x1 + x + width, y1 + y + height), (0, 0, 255), 2)

    cv2.putText(
        output,
        digits,
        (x1, max(35, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 255),
        3,
    )
    return output


def iter_image_paths(images_dir: Path, digits_path: Path) -> list[Path]:
    """Return supported images, excluding the template image if it is in the same directory."""
    paths = [Path(path) for path in glob.glob(str(images_dir / "*.*"))]
    result = []
    for path in paths:
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.resolve() == digits_path.resolve():
            continue
        result.append(path)
    return sorted(result)


def process_image(path: Path, templates: DigitTemplateMap, output_dir: Path, debug_dir: Path) -> str:
    """Run OCR on one image and return the recognized card number or a failure marker."""
    card = cv2.imread(str(path))
    if card is None:
        print(f"[WARN] {path.name}: image could not be read")
        return "READ_FAILED"

    roi_box = locate_number_roi(card)
    x1, y1, x2, y2 = roi_box
    roi = card[y1:y2, x1:x2]
    cv2.imwrite(str(debug_dir / f"{path.stem}_roi.jpg"), roi)

    digits, digit_boxes = recognize_digits_in_roi(
        roi,
        templates,
        debug_dir=debug_dir,
        save_prefix=path.stem,
    )

    if not digits or len(digits.replace(" ", "")) < MIN_RECOGNIZED_DIGITS:
        digits = "RECOGNITION_FAILED"
        digit_boxes = []

    output = annotate(card, roi_box, digits, digit_boxes)
    output_path = output_dir / f"{path.stem}_out.jpg"
    cv2.imwrite(str(output_path), output)

    print(f"[{path.name}] -> {digits} | saved: {output_path}")
    return digits


def process_directory(images_dir: Path, digits_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = output_dir / "_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    templates = build_digit_templates(digits_path)
    print(f"Loaded digit templates from: {digits_path}")

    image_paths = iter_image_paths(images_dir, digits_path)
    for path in image_paths:
        process_image(path, templates, output_dir, debug_dir)

    print(f"Done. Processed {len(image_paths)} images. Check {output_dir} and {debug_dir}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recognize card numbers with template-based OCR.")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help=f"Directory containing card images. Default: {DEFAULT_IMAGES_DIR}",
    )
    parser.add_argument(
        "--digits-path",
        type=Path,
        default=DEFAULT_DIGITS_PATH,
        help=f"Path to the 0-9 digit template image. Default: {DEFAULT_DIGITS_PATH}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for annotated results and debug files. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_directory(args.images_dir, args.digits_path, args.output_dir)


if __name__ == "__main__":
    main()
