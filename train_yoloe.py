#!/usr/bin/env python3
"""Fine-tune a YOLOE detection model on the Indoor Fire Smoke dataset."""
from __future__ import annotations

import argparse
from pathlib import Path


def resolve_dataset_config(source: Path, output_dir: Path) -> Path:
    """Write a copy whose dataset root is absolute for Ultralytics."""
    try:
        import yaml
    except ImportError as error:
        raise SystemExit("Install PyYAML first: python -m pip install PyYAML") from error
    config = yaml.safe_load(source.read_text())
    if not isinstance(config, dict) or "path" not in config:
        raise SystemExit(f"invalid dataset configuration: {source}")
    dataset_root = Path(str(config["path"]))
    if not dataset_root.is_absolute():
        dataset_root = (source.parent / dataset_root).resolve()
    for split in ("train", "val"):
        split_path = dataset_root / str(config.get(split, ""))
        if not split_path.is_dir():
            raise SystemExit(f"dataset {split} images not found: {split_path}")
    config["path"] = str(dataset_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = output_dir / ".indoor_fire_smoke.absolute.yaml"
    resolved.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True, width=4096))
    return resolved


def main() -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "configs/indoor_fire_smoke.yaml")
    parser.add_argument("--model", default="yoloe-26s.yaml", help="YOLOE detection YAML")
    parser.add_argument(
        "--pretrained", default="yoloe-26s-seg.pt", help="matching pretrained YOLOE segmentation checkpoint"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--batch", type=int, default=-1, help="-1 chooses an automatic batch size")
    parser.add_argument("--device", default="", help="0 for CUDA, mps for Apple Silicon, or cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=root / "runs/yoloe")
    parser.add_argument("--name", default="indoor_fire_smoke")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"dataset configuration not found: {args.data}")
    resolved_data = resolve_dataset_config(args.data, args.project)

    try:
        import ultralytics
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEPETrainer
    except ImportError as error:
        raise SystemExit(
            "YOLOE training support is unavailable in this Python environment. "
            "Install or update it with: python -m pip install -U 'ultralytics>=8.4.0'\n"
            f"Original import error: {error}"
        ) from error
    print(f"Using ultralytics {ultralytics.__version__}")

    # Detection labels contain boxes, not segmentation polygons.  Create the
    # matching detection architecture, then transfer weights from YOLOE-Seg.
    model = YOLOE(args.model)
    model.load(args.pretrained)
    results = model.train(
        data=str(resolved_data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.image_size,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        trainer=YOLOEPETrainer,
    )
    print(f"Training complete. Best weight: {args.project / args.name / 'weights/best.pt'}")
    return 0 if results is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
