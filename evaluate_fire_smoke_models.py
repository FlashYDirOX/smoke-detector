#!/usr/bin/env python3
"""Evaluate a locally fine-tuned YOLOE checkpoint on a YOLO-format test set."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from smoke_monitor import DEFAULT_WEIGHTS, YoloEDetector, annotate


@dataclass
class GroundTruth:
    label: str
    box: list[float]


def iou(first: list[float], second: list[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if not intersection:
        return 0.0
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection / max(first_area + second_area - intersection, 1e-9)


def read_labels(label_path: Path, image_width: int, image_height: int, classes: list[str]) -> list[GroundTruth]:
    targets: list[GroundTruth] = []
    if not label_path.exists():
        return targets
    for line in label_path.read_text().splitlines():
        values = line.split()
        if len(values) != 5:
            continue
        class_id, center_x, center_y, width, height = map(float, values)
        class_index = int(class_id)
        if not 0 <= class_index < len(classes):
            continue
        center_x, width = center_x * image_width, width * image_width
        center_y, height = center_y * image_height, height * image_height
        targets.append(GroundTruth(classes[class_index], [center_x - width / 2, center_y - height / 2,
                                                          center_x + width / 2, center_y + height / 2]))
    return targets


def average_precision(predictions: list[tuple[float, bool]], ground_truths: int) -> float:
    if not ground_truths:
        return 0.0
    predictions.sort(key=lambda item: item[0], reverse=True)
    true_positives, false_positives = 0, 0
    points: list[tuple[float, float]] = [(0.0, 1.0)]
    for _, is_true_positive in predictions:
        true_positives += int(is_true_positive)
        false_positives += int(not is_true_positive)
        points.append((true_positives / ground_truths, true_positives / (true_positives + false_positives)))
    points.append((1.0, 0.0))
    envelope = [point[1] for point in points]
    for index in range(len(envelope) - 2, -1, -1):
        envelope[index] = max(envelope[index], envelope[index + 1])
    return sum((points[index + 1][0] - points[index][0]) * envelope[index + 1] for index in range(len(points) - 1))


def box_details(label: str, box: list[float], confidence: float | None = None) -> dict:
    detail = {"label": label, "box": [round(float(value), 2) for value in box]}
    if confidence is not None:
        detail["confidence"] = round(float(confidence), 4)
    return detail


def evaluate(
    name: str,
    detector,
    image_paths: list[Path],
    classes: list[str],
    iou_threshold: float,
    output_dir: Path,
) -> dict:
    image_output = output_dir / name
    image_output.mkdir(parents=True, exist_ok=True)
    total_ground_truths = {label: 0 for label in classes}
    prediction_scores = {label: [] for label in classes}
    true_positive, false_positive, false_negative = 0, 0, 0
    timings: list[float] = []
    failed_cases: list[dict] = []
    for number, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        targets = read_labels(image_path.parent.parent / "labels" / f"{image_path.stem}.txt", image.shape[1], image.shape[0], classes)
        for target in targets:
            total_ground_truths[target.label] += 1
        started = time.perf_counter()
        predictions = detector.detect(image)
        elapsed_ms = (time.perf_counter() - started) * 1000
        timings.append(elapsed_ms)
        annotated_path = image_output / image_path.name
        cv2.imwrite(str(annotated_path), annotate(image, predictions))
        matched: set[int] = set()
        unmatched_predictions: list[dict] = []
        for prediction in sorted(predictions, key=lambda item: item["confidence"], reverse=True):
            label = prediction["label"]
            if label not in classes:
                false_positive += 1
                unmatched_predictions.append(
                    {
                        **box_details(label, prediction["box"], prediction["confidence"]),
                        "best_iou": 0.0,
                        "reason": "label is outside the evaluation classes",
                    }
                )
                continue
            same_class = [(index, target) for index, target in enumerate(targets)
                          if index not in matched and target.label == label]
            best_index, best_iou = None, 0.0
            for index, target in same_class:
                overlap = iou(prediction["box"], target.box)
                if overlap > best_iou:
                    best_index, best_iou = index, overlap
            is_tp = best_index is not None and best_iou >= iou_threshold
            if is_tp:
                matched.add(best_index)
                true_positive += 1
            else:
                false_positive += 1
                unmatched_predictions.append(
                    {
                        **box_details(label, prediction["box"], prediction["confidence"]),
                        "best_iou": round(best_iou, 4),
                        "reason": "no unmatched same-class target meets the IoU threshold",
                    }
                )
            prediction_scores[label].append((prediction["confidence"], is_tp))
        missed_targets = [
            box_details(target.label, target.box)
            for index, target in enumerate(targets)
            if index not in matched
        ]
        false_negative += len(missed_targets)
        if unmatched_predictions or missed_targets:
            failure = {
                "image": str(image_path),
                "annotated_image": str(annotated_path),
                "inference_ms": round(elapsed_ms, 2),
                "iou_threshold": iou_threshold,
                "ground_truth": [box_details(target.label, target.box) for target in targets],
                "predictions": [
                    box_details(item["label"], item["box"], item["confidence"])
                    for item in predictions
                ],
                "false_positives": unmatched_predictions,
                "false_negatives": missed_targets,
            }
            failed_cases.append(failure)
            print(f"FAILED {image_path.name}: {json.dumps(failure, ensure_ascii=False)}")
        print(f"{name}: {number}/{len(image_paths)} {image_path.name} {elapsed_ms:.2f} ms")
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    ap_per_class = {label: average_precision(prediction_scores[label], total_ground_truths[label]) for label in classes}
    classes_with_ground_truth = [ap_per_class[label] for label in classes if total_ground_truths[label] > 0]
    return {
        "model": name,
        "images": len(timings),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mAP50": round(statistics.mean(classes_with_ground_truth), 4) if classes_with_ground_truth else 0,
        "AP50_per_class": {label: round(score, 4) for label, score in ap_per_class.items()},
        "mean_inference_ms": round(statistics.mean(timings), 2) if timings else 0,
        "p50_inference_ms": round(statistics.median(timings), 2) if timings else 0,
        "p95_inference_ms": round(sorted(timings)[max(0, int(len(timings) * .95) - 1)], 2) if timings else 0,
        "failed_case_count": len(failed_cases),
        "failed_cases": failed_cases,
    }


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "data/Indoor Fire Smoke")
    parser.add_argument("--split", default="test", choices=("test", "valid"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--classes", nargs=2, default=["fire", "smoke"])
    parser.add_argument("--confidence", type=float, default=.30)
    parser.add_argument("--iou", type=float, default=.50)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation_results"),
        help="directory containing results.json and annotated YOLOE images",
    )
    args = parser.parse_args()
    image_paths = sorted((args.dataset / args.split / "images").glob("*"))
    image_paths = [path for path in image_paths if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        parser.error("no images found in the requested dataset split")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detector = YoloEDetector(args.weights, args.confidence, args.image_size, args.device)
    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "classes": args.classes,
        "iou_threshold": args.iou,
        "weights": str(args.weights),
        "results": [evaluate("yoloe", detector, image_paths, args.classes, args.iou, args.output_dir)],
    }
    results_path = args.output_dir / "results.json"
    results_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Results saved to: {results_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
