import argparse
import hashlib
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
QC_TOP_K = 50
RUNS_DIRNAME = "runs"
DEFAULT_KEEP_LAST_RUNS = 5

def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def _ensure_logger(run_dir: Path) -> Tuple[logging.Logger, Path]:
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "preprocess.log"

    logger = logging.getLogger("preprocess")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path

def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS

def _collect_images(input_dir: Path) -> List[Path]:
    return [p for p in input_dir.rglob("*") if _is_image(p)]

def _update_latest_run_pointer(output_dir: Path, run_manifest_path: Path, pointer_name: str) -> Path:
    pointer_path = output_dir / RUNS_DIRNAME / pointer_name
    payload = {
        "updated_at": _timestamp(),
        "manifest_file": str(run_manifest_path),
    }
    with pointer_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return pointer_path

def _prune_old_runs(output_dir: Path, run_prefix: str, keep_last_runs: int, logger: logging.Logger) -> int:
    runs_root = output_dir / RUNS_DIRNAME
    if keep_last_runs <= 0 or not runs_root.exists():
        return 0
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(run_prefix)]
    run_dirs.sort(key=lambda p: p.name, reverse=True)
    removed = 0
    for old_dir in run_dirs[keep_last_runs:]:
        shutil.rmtree(old_dir, ignore_errors=True)
        removed += 1
    if removed > 0:
        logger.info("Pruned %d old %s runs (keep_last_runs=%d)", removed, run_prefix, keep_last_runs)
    return removed

def _file_md5(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def _find_split_tag(path: Path) -> Optional[str]:
    for part in path.parts:
        token = part.lower()
        if token in {"train", "training"}:
            return "train"
        if token in {"test", "testing"}:
            return "test"
    return None

def _remove_train_test_leakage(preprocessed_root: Path, logger: logging.Logger) -> Dict[str, object]:
    hash_to_train: Dict[str, List[Path]] = {}
    test_candidates: List[Tuple[Path, str]] = []

    for image_path in _collect_images(preprocessed_root):
        split_tag = _find_split_tag(image_path.relative_to(preprocessed_root))
        if split_tag not in {"train", "test"}:
            continue
        try:
            image_hash = _file_md5(image_path)
        except Exception:
            logger.exception("Kiểm tra rò rỉ thất bại: %s", image_path)
            continue
        if split_tag == "train":
            hash_to_train.setdefault(image_hash, []).append(image_path)
        else:
            test_candidates.append((image_path, image_hash))

    removed_test_images: List[str] = []
    removed_count = 0
    for test_path, image_hash in test_candidates:
        if image_hash not in hash_to_train:
            continue
        try:
            test_path.unlink()
            removed_count += 1
            removed_test_images.append(str(test_path.relative_to(preprocessed_root)))
        except Exception:
            logger.exception("Không thể xóa ảnh bị rò rỉ.: %s", test_path)

    logger.info("Đã xóa rò rỉ %d ảnh thử nghiệm trùng lặp", removed_count)
    return {
        "enabled": True,
        "removed_test_images": removed_count,
        "removed_test_samples": removed_test_images[:200],
    }

def _remove_small_components(mask: np.ndarray, min_area_ratio: float = 0.002) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape[:2]
    min_area = max(int(h * w * min_area_ratio), 50)
    cleaned = np.zeros_like(mask)
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == label_id] = 255
    return cleaned

def _build_border_mask(height: int, width: int, border_ratio: float = 0.07) -> np.ndarray:
    border = max(int(min(height, width) * border_ratio), 6)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[:border, :] = 255
    mask[-border:, :] = 255
    mask[:, :border] = 255
    mask[:, -border:] = 255
    return mask

def _select_best_bbox(mask: np.ndarray, meat_score_map: np.ndarray, border_mask: np.ndarray, min_area_ratio: float = 0.015) -> Optional[Tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    h, w = mask.shape[:2]
    image_area = float(h * w)
    center_x = w / 2.0
    center_y = h / 2.0
    best_score = -1.0
    best_bbox = None

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if image_area <= 0:
            continue
        area_ratio = area / image_area
        if area_ratio < min_area_ratio:
            continue

        roi_border = border_mask[y : y + bh, x : x + bw]
        border_overlap_ratio = float(np.count_nonzero(roi_border)) / float(max(bw * bh, 1))
        if border_overlap_ratio > 0.14:
            continue

        roi_score = meat_score_map[y : y + bh, x : x + bw]
        color_score = float(np.mean(roi_score))

        bx = x + bw / 2.0
        by = y + bh / 2.0
        dx = (bx - center_x) / max(center_x, 1.0)
        dy = (by - center_y) / max(center_y, 1.0)
        center_dist = float(np.sqrt(dx * dx + dy * dy))
        center_score = max(0.0, 1.0 - center_dist)

        score = (0.45 * color_score) + (0.35 * area_ratio) + (0.20 * center_score) - (0.25 * border_overlap_ratio)
        if score > best_score:
            best_score = score
            best_bbox = (x, y, bw, bh)

    return best_bbox

def _center_fallback_bbox(h: int, w: int, crop_ratio: float = 0.8) -> Tuple[int, int, int, int]:
    cw = int(w * crop_ratio)
    ch = int(h * crop_ratio)
    x = max((w - cw) // 2, 0)
    y = max((h - ch) // 2, 0)
    return x, y, cw, ch

def _expand_bbox(x: int, y: int, bw: int, bh: int, width: int, height: int, margin_ratio: float = 0.08) -> Tuple[int, int, int, int]:
    mx = int(bw * margin_ratio)
    my = int(bh * margin_ratio)
    x1 = max(x - mx, 0)
    y1 = max(y - my, 0)
    x2 = min(x + bw + mx, width)
    y2 = min(y + bh + my, height)
    return x1, y1, x2 - x1, y2 - y1

def _qc_crop_risk_score(
    image_height: int,
    image_width: int,
    bbox: Tuple[int, int, int, int],
    mode: str,
) -> Tuple[float, List[str]]:
    x, y, bw, bh = bbox
    area_ratio = (bw * bh) / float(max(image_height * image_width, 1))
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    dx = (cx - (image_width / 2.0)) / max(image_width / 2.0, 1.0)
    dy = (cy - (image_height / 2.0)) / max(image_height / 2.0, 1.0)
    center_dist = float(np.sqrt(dx * dx + dy * dy))
    aspect = bw / float(max(bh, 1))

    score = 0.0
    flags: List[str] = []

    if area_ratio < 0.15:
        score += 0.45
        flags.append("small_crop_area")
    elif area_ratio < 0.22:
        score += 0.20
        flags.append("medium_crop_area")
    elif area_ratio > 0.92:
        score += 0.25
        flags.append("too_large_crop_area")

    if center_dist > 0.50:
        score += 0.35
        flags.append("off_center")
    elif center_dist > 0.36:
        score += 0.15
        flags.append("slightly_off_center")

    if aspect < 0.55 or aspect > 1.90:
        score += 0.20
        flags.append("odd_aspect_ratio")

    if mode.startswith("fallback"):
        score += 0.30
        flags.append("fallback_mode")

    return min(score, 1.0), flags

def _clean_and_crop(
    image_bgr: np.ndarray,
    class_hint: Optional[str] = None,
) -> Tuple[np.ndarray, str, Tuple[int, int, int, int], float, List[str]]:
    denoised = cv2.bilateralFilter(image_bgr, d=9, sigmaColor=60, sigmaSpace=60)
    denoised = cv2.medianBlur(denoised, 3)

    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    ycrcb = cv2.cvtColor(denoised, cv2.COLOR_BGR2YCrCb)

    b_channel, g_channel, r_channel = cv2.split(denoised)
    h_channel, s_channel, v_channel = cv2.split(hsv)
    _, a_channel, _ = cv2.split(lab)
    _, cr_channel, cb_channel = cv2.split(ycrcb)

    r_dom = (
        np.maximum(r_channel.astype(np.float32) - g_channel.astype(np.float32), 0.0)
        + np.maximum(r_channel.astype(np.float32) - b_channel.astype(np.float32), 0.0)
    ) / 255.0
    a_norm = cv2.normalize(a_channel.astype(np.float32), None, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    s_norm = s_channel.astype(np.float32) / 255.0

    meat_score_map = (0.45 * a_norm) + (0.35 * r_dom) + (0.20 * s_norm)
    if class_hint == "rotten":
        # Rotten meat tends to be darker/browner, so use a softer threshold.
        score_threshold = max(float(np.percentile(meat_score_map, 58)), 0.14)
    else:
        score_threshold = max(float(np.percentile(meat_score_map, 66)), 0.18)
    meat_mask = (meat_score_map >= score_threshold).astype(np.uint8) * 255

    # Remove hand/skin-like colors to reduce false crops.
    skin_mask = np.zeros_like(meat_mask)
    skin_hsv = (
        (h_channel >= 0) & (h_channel <= 25) &
        (s_channel >= 28) & (s_channel <= 180) &
        (v_channel >= 45)
    )
    skin_ycrcb = (
        (cr_channel >= 133) & (cr_channel <= 173) &
        (cb_channel >= 77) & (cb_channel <= 127)
    )
    skin_mask[np.where(skin_hsv & skin_ycrcb)] = 255

    h, w = image_bgr.shape[:2]
    border_mask = _build_border_mask(h, w, border_ratio=0.07)
    meat_mask[skin_mask > 0] = 0
    meat_mask[border_mask > 0] = 0

    kernel = np.ones((5, 5), dtype=np.uint8)
    meat_mask = cv2.morphologyEx(meat_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    meat_mask = cv2.morphologyEx(meat_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    meat_mask = _remove_small_components(meat_mask, min_area_ratio=0.0025)
    meat_mask = cv2.dilate(meat_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)

    min_area_ratio = 0.012 if class_hint == "rotten" else 0.015
    bbox = _select_best_bbox(meat_mask, meat_score_map, border_mask, min_area_ratio=min_area_ratio)
    mode = "contour_center_scored"
    if bbox is None:
        bbox = _center_fallback_bbox(h, w, crop_ratio=0.8)
        mode = "fallback_center"

    bbox_area_ratio = (bbox[2] * bbox[3]) / float(max(h * w, 1))
    if bbox_area_ratio < 0.06:
        bbox = _center_fallback_bbox(h, w, crop_ratio=0.78)
        mode = "fallback_center_small_bbox"

    margin_ratio = 0.15 if class_hint == "rotten" else 0.10
    x, y, bw, bh = _expand_bbox(*bbox, width=w, height=h, margin_ratio=margin_ratio)
    cropped = denoised[y : y + bh, x : x + bw]
    qc_score, qc_flags = _qc_crop_risk_score(h, w, (x, y, bw, bh), mode)
    return cropped, mode, (x, y, bw, bh), qc_score, qc_flags

def preprocess_dataset(
    input_dir: Path,
    output_dir: Path,
    image_size: int,
    keep_structure_depth: int = 3,
    clean_existing: bool = True,
    qc_risk_threshold: float = 0.45,
    leakage_cleanup_enabled: bool = True,
    keep_last_runs: int = DEFAULT_KEEP_LAST_RUNS,
) -> Dict[str, object]:
    run_id = f"preprocess_{_timestamp()}"
    run_dir = output_dir / RUNS_DIRNAME / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger, log_path = _ensure_logger(run_dir)
    logger.info("Start preprocessing")
    logger.info("Input directory: %s", input_dir)
    logger.info("Output directory: %s", output_dir)
    logger.info("Run directory: %s", run_dir)
    logger.info("Target image size: %sx%s", image_size, image_size)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    preprocessed_root = output_dir / "preprocessed"
    if clean_existing and preprocessed_root.exists():
        logger.info("Removing existing folder: %s", preprocessed_root)
        shutil.rmtree(preprocessed_root)
    preprocessed_root.mkdir(parents=True, exist_ok=True)
    qc_root = run_dir / "qc_review"
    qc_root.mkdir(parents=True, exist_ok=True)

    images = _collect_images(input_dir)
    logger.info("Total images found: %d", len(images))

    fallback_count = 0
    risky_count = 0
    success_count = 0
    error_count = 0
    risky_candidates: List[Dict[str, object]] = []

    input_dir_parts = len(input_dir.parts)

    for idx, image_path in enumerate(images, start=1):
        relative_path = image_path.parts[input_dir_parts:]
        relative_subpath = Path(*relative_path[-keep_structure_depth:])
        output_path = preprocessed_root / relative_subpath
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError("cv2.imread returned None")

            class_hint = relative_subpath.parts[-2].lower() if len(relative_subpath.parts) >= 2 else None
            cropped, mode, bbox, qc_score, qc_flags = _clean_and_crop(image, class_hint=class_hint)
            resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)
            ok = cv2.imwrite(str(output_path.with_suffix(".jpg")), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                raise ValueError("cv2.imwrite failed")

            if mode.startswith("fallback"):
                fallback_count += 1
            if qc_score >= qc_risk_threshold:
                risky_count += 1
                risky_candidates.append(
                    {
                        "qc_score": qc_score,
                        "qc_flags": qc_flags,
                        "relative_input": str(Path(*relative_path)),
                        "relative_output": str(relative_subpath.with_suffix(".jpg")),
                        "class_hint": class_hint,
                        "mode": mode,
                        "bbox": bbox,
                        "source_path": str(image_path),
                        "processed_path": str(output_path.with_suffix(".jpg")),
                    }
                )
            success_count += 1
        except Exception as exc:
            error_count += 1
            logger.exception("Failed image: %s", image_path)

        if idx % 200 == 0:
            logger.info("Processed %d/%d images", idx, len(images))

    if leakage_cleanup_enabled:
        leakage_cleanup = _remove_train_test_leakage(preprocessed_root, logger)
    else:
        logger.info("Leakage cleanup is disabled by CLI option")
        leakage_cleanup = {
            "enabled": False,
            "removed_test_images": 0,
            "removed_test_samples": [],
        }
    summary = {
        "run_id": run_id,
        "input_dir": str(input_dir),
        "output_dir": str(preprocessed_root),
        "run_dir": str(run_dir),
        "total_images": len(images),
        "success_images": success_count,
        "error_images": error_count,
        "fallback_center_crop_images": fallback_count,
        "qc_risky_images": risky_count,
        "qc_risk_threshold": qc_risk_threshold,
        "qc_top_k": QC_TOP_K,
        "keep_last_runs": keep_last_runs,
        "leakage_cleanup": leakage_cleanup,
        "target_size": [image_size, image_size],
        "log_file": str(log_path),
    }

    qc_run_dir = qc_root
    qc_run_images = qc_run_dir / "images"
    qc_run_images.mkdir(parents=True, exist_ok=True)
    top_risky = sorted(risky_candidates, key=lambda item: float(item["qc_score"]), reverse=True)[:QC_TOP_K]
    qc_manifest: List[Dict[str, object]] = []
    for rank, item in enumerate(top_risky, start=1):
        dst_processed = Path(str(item["processed_path"]))
        class_hint = str(item.get("class_hint") or "unknown")
        out_name = f"{rank:03d}_{class_hint}_{dst_processed.name}"
        exported_path = qc_run_images / out_name
        if not dst_processed.exists():
            # The file may be removed by train-test leakage cleanup.
            continue
        shutil.copy2(dst_processed, exported_path)
        qc_manifest.append(
            {
                "rank": rank,
                "file_name": out_name,
                "qc_score": round(float(item["qc_score"]), 4),
                "qc_flags": item["qc_flags"],
                "mode": item["mode"],
                "class_hint": class_hint,
                "bbox": item["bbox"],
                "relative_input": item["relative_input"],
                "relative_output": item["relative_output"],
            }
        )
    qc_manifest_path = qc_run_dir / "qc_manifest.json"
    with qc_manifest_path.open("w", encoding="utf-8") as f:
        json.dump(qc_manifest, f, ensure_ascii=False, indent=2)
    summary["qc_output_dir"] = str(qc_run_dir)
    summary["qc_exported_images"] = len(qc_manifest)
    summary["qc_manifest_file"] = str(qc_manifest_path)

    report_path = run_dir / "preprocess_summary.json"
    run_manifest_path = run_dir / "manifest.json"
    run_manifest = {
        "run_id": run_id,
        "type": "preprocess",
        "artifacts": {
            "log_file": str(log_path),
            "summary_file": str(report_path),
            "preprocessed_dir": str(preprocessed_root),
            "qc_manifest_file": str(qc_manifest_path),
            "qc_images_dir": str(qc_run_images),
        },
    }
    with run_manifest_path.open("w", encoding="utf-8") as f:
        json.dump(run_manifest, f, ensure_ascii=False, indent=2)
    latest_pointer_path = _update_latest_run_pointer(output_dir, run_manifest_path, "latest_preprocess.json")
    pruned_runs = _prune_old_runs(output_dir, "preprocess_", keep_last_runs, logger)
    summary["latest_pointer_file"] = str(latest_pointer_path)
    summary["pruned_old_runs"] = pruned_runs
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "qc_review": qc_manifest,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    logger.info("Completed preprocessing")
    logger.info(
        "Success: %d | Error: %d | Fallback crop: %d | QC risky: %d",
        success_count,
        error_count,
        fallback_count,
        risky_count,
    )
    logger.info("QC exported %d images to: %s", len(qc_manifest), qc_run_dir)
    logger.info("Summary saved to: %s", report_path)
    logger.info("Run manifest saved to: %s", run_manifest_path)
    logger.info("Latest pointer saved to: %s", latest_pointer_path)
    return summary

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess meat freshness dataset")
    parser.add_argument("--input", type=Path, default=Path("Data_Raw"), help="Input dataset directory")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Output root directory")
    parser.add_argument("--size", type=int, default=224, help="Output square image size")
    parser.add_argument("--qc-threshold", type=float, default=0.45, help="Risk score threshold for QC candidate")
    parser.add_argument(
        "--keep-last-runs",
        type=int,
        default=DEFAULT_KEEP_LAST_RUNS,
        help="Number of latest preprocess runs to keep under output/runs",
    )
    parser.add_argument(
        "--disable-leakage-cleanup",
        action="store_true",
        help="Disable removing duplicated images between train and test splits",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not remove existing output/preprocessed before running",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    preprocess_dataset(
        input_dir=args.input,
        output_dir=args.output,
        image_size=args.size,
        clean_existing=not args.no_clean,
        qc_risk_threshold=args.qc_threshold,
        leakage_cleanup_enabled=not args.disable_leakage_cleanup,
        keep_last_runs=args.keep_last_runs,
    )

if __name__ == "__main__":
    main()
