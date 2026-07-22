#!/usr/bin/env python3
"""Discover authorized Hikvision RTSP cameras and monitor them for fire/smoke.

This program is intended for a factory network that you administer. It probes
only the CIDR supplied on the command line, persists camera *addresses* in a
small CSV file, and never writes RTSP passwords to that file.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import hashlib
import ipaddress
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import quote

import cv2
import numpy as np

# Use the pinned YOLOv5 implementation that ships with the supplied best.pt.
YOLOV5_ROOT = Path(__file__).resolve().parent / "fire-smoke-detect-yolov4" / "yolov5"

# Internal deployment configuration. Fill in these three values before running.
# Keep this file restricted to authorized factory operators.
RTSP_USERNAME = ""
RTSP_PASSWORD = ""
WECOM_WEBHOOK = ""

DEFAULT_RTSP_PATHS = ("/Streaming/Channels/101", "/Streaming/Channels/102")


@dataclass(frozen=True)
class Camera:
    host: str
    rtsp_path: str
    last_seen: str | None = None

    def url(self, username: str, password: str) -> str:
        return "rtsp://{}:{}@{}:554{}".format(
            quote(username, safe=""),
            quote(password, safe=""),
            self.host,
            self.rtsp_path,
        )


class CameraRegistry:
    """Durable CSV list of reachable cameras; it contains no authentication data."""

    fieldnames = ("host", "rtsp_path", "last_seen")

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self.lock = threading.Lock()
        self.entries: dict[str, Camera] = {}
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    if all(row.get(key) for key in self.fieldnames):
                        camera = Camera(row["host"], row["rtsp_path"], row["last_seen"])
                        self.entries[camera.host] = camera

    def _write(self) -> None:
        """Atomically replace the small list so interrupted writes do not corrupt it."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.csv_path.with_suffix(self.csv_path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(
                {
                    "host": camera.host,
                    "rtsp_path": camera.rtsp_path,
                    "last_seen": camera.last_seen,
                }
                for camera in sorted(
                    self.entries.values(),
                    key=lambda item: ipaddress.ip_address(item.host),
                )
            )
        os.replace(temporary, self.csv_path)

    def upsert(self, camera: Camera) -> None:
        seen = camera.last_seen or utc_now()
        with self.lock:
            self.entries[camera.host] = Camera(camera.host, camera.rtsp_path, seen)
            self._write()

    def cameras(self) -> list[Camera]:
        with self.lock:
            return sorted(
                self.entries.values(), key=lambda item: ipaddress.ip_address(item.host)
            )

    def close(self) -> None:
        pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_rtsp(url: str, timeout_ms: int) -> cv2.VideoCapture:
    """Open an RTSP stream with bounded open/read times where OpenCV supports it."""
    cap = cv2.VideoCapture()
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms)
    cap.open(url, cv2.CAP_FFMPEG)
    return cap


def probe_camera(
    host: str,
    paths: Iterable[str],
    username: str | None,
    password: str | None,
    timeout_ms: int,
) -> Camera | None:
    """Probe an RTSP stream, or only TCP/554 when credentials are intentionally absent."""
    if not username or not password:
        try:
            with socket.create_connection((host, 554), timeout=timeout_ms / 1000):
                return Camera(host, next(iter(paths)))
        except OSError:
            return None
    for path in paths:
        candidate = Camera(host, path)
        cap = open_rtsp(candidate.url(username, password), timeout_ms)
        ok, _ = cap.read()
        cap.release()
        if ok:
            return candidate
    return None


def discover(
    registry: CameraRegistry,
    network: str,
    paths: Iterable[str],
    username: str | None,
    password: str | None,
    workers: int,
    timeout_ms: int,
) -> list[Camera]:
    net = ipaddress.ip_network(network, strict=False)
    if net.version != 4:
        raise ValueError("only IPv4 networks are supported")
    hosts = [str(host) for host in net.hosts()]
    mode = (
        "authenticated RTSP frame"
        if username and password
        else "unauthenticated TCP port 554"
    )
    logging.info(
        "Scanning %d authorized addresses in %s using %s probes", len(hosts), net, mode
    )
    found: list[Camera] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(probe_camera, host, paths, username, password, timeout_ms)
            for host in hosts
        ]
        for future in concurrent.futures.as_completed(futures):
            camera = future.result()
            if camera:
                registry.upsert(camera)
                found.append(camera)
                logging.info(
                    "Discovered camera candidate %s%s", camera.host, camera.rtsp_path
                )
    logging.info("Discovery complete: %d camera(s) reachable", len(found))
    return found


class YoloV5Detector:
    """Inference adapter for the bundled YOLOv5 fire/smoke `best.pt` model."""

    def __init__(
        self,
        weights: Path,
        confidence: float,
        nms: float,
        image_size: int,
        device_name: str,
    ) -> None:
        if not weights.is_file() or weights.stat().st_size == 0:
            raise FileNotFoundError(f"YOLO weights are missing or empty: {weights}")
        sys.path.insert(0, str(YOLOV5_ROOT))
        import torch
        from models.experimental import attempt_load
        from utils.datasets import letterbox
        from utils.general import check_img_size, non_max_suppression, scale_coords
        from utils.torch_utils import select_device

        self.torch = torch
        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
        self.scale_coords = scale_coords
        self.device = select_device(device_name)
        self.model = attempt_load(str(weights), map_location=self.device)
        self.stride = int(self.model.stride.max())
        self.image_size = check_img_size(image_size, s=self.stride)
        self.half = self.device.type != "cpu"
        if self.half:
            self.model.half()
        self.names = (
            self.model.module.names
            if hasattr(self.model, "module")
            else self.model.names
        )
        self.confidence, self.nms = confidence, nms

    def detect(self, frame: np.ndarray) -> list[dict]:
        # This repository vendors an early YOLOv5 implementation whose
        # letterbox() API predates the `stride` parameter.
        image = self.letterbox(frame, new_shape=self.image_size)[0]
        image = image[:, :, ::-1].transpose(2, 0, 1)  # BGR HWC -> RGB CHW
        image = np.ascontiguousarray(image)
        tensor = self.torch.from_numpy(image).to(self.device)
        tensor = tensor.half() if self.half else tensor.float()
        tensor /= 255.0
        if tensor.ndimension() == 3:
            tensor = tensor.unsqueeze(0)
        with self.torch.no_grad():
            prediction = self.model(tensor, augment=False)[0]
        detections = self.non_max_suppression(prediction, self.confidence, self.nms)[0]
        if detections is None or not len(detections):
            return []
        detections[:, :4] = self.scale_coords(
            tensor.shape[2:], detections[:, :4], frame.shape
        ).round()
        return [
            {
                "label": self.names[int(class_id)],
                "confidence": round(float(confidence), 4),
                "box": [int(value) for value in xyxy],
            }
            for *xyxy, confidence, class_id in detections
        ]


def read_frame(
    camera: Camera, username: str, password: str, timeout_ms: int
) -> np.ndarray | None:
    cap = open_rtsp(camera.url(username, password), timeout_ms)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def wecom_image_payload(frame: np.ndarray) -> dict:
    """Encode an annotated frame for a WeCom image message (maximum 2 MiB)."""
    image = frame
    for quality in (85, 70, 55, 40):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(encoded) <= 2 * 1024 * 1024:
            content = encoded.tobytes()
            return {
                "msgtype": "image",
                "image": {
                    "base64": base64.b64encode(content).decode("ascii"),
                    "md5": hashlib.md5(content).hexdigest(),
                },
            }
        image = cv2.resize(image, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    raise ValueError(
        "camera frame could not be compressed below WeCom's 2 MiB image limit"
    )


def emit_alarm(
    event: dict,
    frame: np.ndarray,
    webhook: str | None,
    wecom_webhook: str | None,
    command: str | None,
) -> None:
    """Emit structured alert to logs, optional webhook, and optional local alarm command."""
    logging.warning("SMOKE/FIRE ALERT %s", json.dumps(event, sort_keys=True))
    if webhook:
        # curl avoids adding a non-standard HTTP package; command gets event over stdin.
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "-X",
                "POST",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
                webhook,
            ],
            input=json.dumps(event).encode(),
            timeout=10,
            check=False,
        )
    if wecom_webhook:
        summary = ", ".join(
            f"{item['label']} ({item['confidence']:.0%})"
            for item in event["detections"]
        )
        message = {
            "msgtype": "text",
            "text": {
                "content": "疑似火灾/烟雾\n"
                f"时间: {event['timestamp']}\n"
                f"摄像头: {event['camera']}\n"
                f"检测: {summary}"
            },
        }
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "-X",
                "POST",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
                wecom_webhook,
            ],
            input=json.dumps(message).encode(),
            timeout=10,
            check=False,
        )
        try:
            image_message = wecom_image_payload(frame)
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "-X",
                    "POST",
                    "-H",
                    "Content-Type: application/json",
                    "--data-binary",
                    "@-",
                    wecom_webhook,
                ],
                input=json.dumps(image_message).encode(),
                timeout=20,
                check=False,
            )
        except ValueError as error:
            logging.error("Could not prepare WeCom camera image: %s", error)
    if command:
        subprocess.run(
            command,
            shell=True,
            input=json.dumps(event).encode(),
            timeout=10,
            check=False,
        )


def annotate(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Return a copy of a frame marked with its YOLOv5 detections."""
    result = frame.copy()
    colors = {"smoke": (0, 165, 255), "fire": (0, 0, 255)}  # BGR
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        color = colors.get(item["label"].lower(), (0, 255, 0))
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            result,
            f"{item['label']} {item['confidence']:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return result


def test_local(
    detector: YoloV5Detector, source: Path, output: Path, alert_labels: set[str]
) -> None:
    """Run inference on an image folder (VOC roots automatically use JPEGImages)."""
    image_root = source / "JPEGImages" if (source / "JPEGImages").is_dir() else source
    if not image_root.is_dir():
        raise FileNotFoundError(
            f"local test image directory does not exist: {image_root}"
        )
    extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
    image_paths = sorted(
        path for path in image_root.rglob("*") if path.suffix.lower() in extensions
    )
    if not image_paths:
        raise FileNotFoundError(f"no images found under {image_root}")
    output.mkdir(parents=True, exist_ok=True)
    events_path = output / "detections.jsonl"
    positives = 0
    with events_path.open("w", encoding="utf-8") as events:
        for number, image_path in enumerate(image_paths, start=1):
            frame = cv2.imread(str(image_path))
            if frame is None:
                logging.warning("Skipping unreadable image %s", image_path)
                continue
            detections = detector.detect(frame)
            alerts = [
                item for item in detections if item["label"].lower() in alert_labels
            ]
            positives += bool(alerts)
            relative = image_path.relative_to(image_root)
            saved_image = output / relative
            saved_image.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(saved_image), annotate(frame, detections))
            events.write(
                json.dumps(
                    {
                        "source": str(relative),
                        "detections": detections,
                        "alerts": alerts,
                    }
                )
                + "\n"
            )
            logging.info(
                "[%d/%d] %s: %d detection(s), %d alert(s)",
                number,
                len(image_paths),
                relative,
                len(detections),
                len(alerts),
            )
    logging.info(
        "Local test complete: %d image(s), %d positive image(s); results: %s",
        len(image_paths),
        positives,
        output,
    )


def monitor(
    registry: CameraRegistry,
    detector: YoloV5Detector,
    username: str,
    password: str,
    interval: float,
    timeout_ms: int,
    webhook: str | None,
    wecom_webhook: str | None,
    alarm_command: str | None,
    cooldown: float,
    alert_labels: set[str],
) -> None:
    last_alert: dict[str, float] = {}
    while True:
        started = time.monotonic()
        cameras = registry.cameras()
        if not cameras:
            logging.warning(
                "No cameras registered; run with --discover or wait for the next discovery interval"
            )
        for camera in cameras:
            frame = read_frame(camera, username, password, timeout_ms)
            if frame is None:
                logging.warning("Could not read frame from %s", camera.host)
                continue
            registry.upsert(camera)
            detections = [
                item
                for item in detector.detect(frame)
                if item["label"].lower() in alert_labels
            ]
            if (
                detections
                and time.monotonic() - last_alert.get(camera.host, 0) >= cooldown
            ):
                event = {
                    "event": "smoke_or_fire_detected",
                    "timestamp": utc_now(),
                    "camera": camera.host,
                    "rtsp_path": camera.rtsp_path,
                    "detections": detections,
                }
                emit_alarm(
                    event,
                    annotate(frame, detections),
                    webhook,
                    wecom_webhook,
                    alarm_command,
                )
                last_alert[camera.host] = time.monotonic()
        time.sleep(max(0, interval - (time.monotonic() - started)))


def main() -> int:
    default_weights = YOLOV5_ROOT / "best.pt"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--network", default="192.168.10.0/24", help="authorized IPv4 CIDR to scan"
    )
    parser.add_argument(
        "--discover", action="store_true", help="scan network before monitoring"
    )
    parser.add_argument(
        "--discover-only", action="store_true", help="update camera CSV list then exit"
    )
    parser.add_argument(
        "--discovery-every",
        type=float,
        default=0,
        help="rescan every N seconds (0 disables)",
    )
    parser.add_argument(
        "--username", default=RTSP_USERNAME, help="or set RTSP_USERNAME"
    )
    parser.add_argument(
        "--password", default=RTSP_PASSWORD, help="or set RTSP_PASSWORD"
    )
    parser.add_argument(
        "--rtsp-path",
        action="append",
        dest="paths",
        help="repeat for paths; default Hikvision main/sub",
    )
    parser.add_argument(
        "--camera-list",
        type=Path,
        default=Path("cameras.csv"),
        help="CSV camera registry (default: cameras.csv)",
    )
    parser.add_argument(
        "--test-local",
        type=Path,
        metavar="DIRECTORY",
        help="run inference on a local image folder or VOC root, then exit",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("local_test_output"),
        help="annotated output directory for --test-local",
    )
    parser.add_argument(
        "--weights", type=Path, default=default_weights, help="YOLOv5 .pt model"
    )
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu", help="YOLO device, e.g. cpu or 0")
    parser.add_argument(
        "--interval", type=float, default=5, help="seconds between capture rounds"
    )
    parser.add_argument("--confidence", type=float, default=0.30)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout-ms", type=int, default=1500)
    parser.add_argument("--webhook", help="HTTPS endpoint for JSON alarm events")
    parser.add_argument(
        "--wecom-webhook",
        default=WECOM_WEBHOOK,
        help="WeCom group-bot webhook, or set WECOM_WEBHOOK",
    )
    parser.add_argument(
        "--alarm-command", help="local command; receives event JSON on stdin"
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=60,
        help="minimum seconds between alerts per camera",
    )
    parser.add_argument(
        "--alert-label",
        action="append",
        dest="alert_labels",
        default=["smoke", "fire"],
        help="label that triggers alarm; repeatable (default: smoke and fire)",
    )
    args = parser.parse_args()
    requires_credentials = (args.discover and not args.discover_only) or (
        not args.test_local and not args.discover_only
    )
    if requires_credentials and (not args.username or not args.password):
        parser.error("provide --username/--password or RTSP_USERNAME/RTSP_PASSWORD")
    if args.interval <= 0 or args.workers <= 0:
        parser.error("--interval and --workers must be positive")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    registry = CameraRegistry(args.camera_list)
    try:
        paths = tuple(args.paths or DEFAULT_RTSP_PATHS)
        if args.discover:
            discover(
                registry,
                args.network,
                paths,
                args.username,
                args.password,
                args.workers,
                args.timeout_ms,
            )
        if args.discover_only:
            if not args.discover:
                parser.error("--discover-only requires --discover")
            return 0
        detector = YoloV5Detector(
            args.weights, args.confidence, args.nms, args.image_size, args.device
        )
        alert_labels = {label.lower() for label in args.alert_labels}
        if args.test_local:
            test_local(detector, args.test_local, args.output, alert_labels)
            return 0
        if args.discovery_every > 0:

            def rediscover() -> None:
                while True:
                    time.sleep(args.discovery_every)
                    discover(
                        registry,
                        args.network,
                        paths,
                        args.username,
                        args.password,
                        args.workers,
                        args.timeout_ms,
                    )

            threading.Thread(target=rediscover, daemon=True).start()
        monitor(
            registry,
            detector,
            args.username,
            args.password,
            args.interval,
            args.timeout_ms,
            args.webhook,
            args.wecom_webhook,
            args.alarm_command,
            args.cooldown,
            alert_labels,
        )
    finally:
        registry.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, cv2.error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
