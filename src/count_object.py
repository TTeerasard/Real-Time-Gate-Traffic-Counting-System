import argparse
from pathlib import Path
import cv2
import yaml
from ultralytics import solutions

FALLBACK_REGION = [(200, 240), (500, 240), (1400, 500), (260, 700)]


def load_region_points(zones_file: Path, zone_name: str):
    if not zones_file.exists():
        return FALLBACK_REGION

    with open(zones_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if zone_name not in config:
        available = ", ".join(config.keys()) or "none"
        raise KeyError(f"Zone '{zone_name}' not found in {zones_file}. Available zones: {available}")

    points = config[zone_name]
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError(f"Zone '{zone_name}' must contain at least 3 [x, y] points.")

    return [tuple(pt) for pt in points]


def resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Gate Traffic Counting System")
    parser.add_argument("--source", type=str, required=True, help="Video file path, RTSP/stream URL, or camera index (e.g., 0)")
    parser.add_argument("--weights", type=str, default="weights/yolo11s_gate_traffic_v1.pt", help="Path to YOLO .pt model weights")
    parser.add_argument("--zones", type=str, default="configs/zones.yaml", help="Path to YAML file containing zone coordinates")
    parser.add_argument("--zone-name", type=str, default="default_region", help="Key name of the zone inside zones YAML")
    parser.add_argument("--classes", type=int, nargs="+", default=[0, 1], help="Class IDs to detect and count (e.g., 0 1)")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--output", type=str, default="runs/counting_output.mp4", help="Output video file path")
    parser.add_argument("--no-save", action="store_true", help="Do not write an output video file")
    parser.add_argument("--show", action="store_true", help="Show live preview window (press 'q' to quit)")
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent

    weights_path = resolve_path(args.weights, project_root)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights (.pt) not found at '{weights_path}'. "
            "Please download the .pt weights file from GitHub Releases and place it inside 'weights/' "
            "(or pass a valid file path via --weights)."
        )

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video source: {args.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

    zones_path = resolve_path(args.zones, project_root)
    region_points = load_region_points(zones_path, args.zone_name)

    writer = None
    output_path = None
    if not args.no_save:
        output_path = resolve_path(args.output, project_root)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    counter = solutions.ObjectCounter(
        show=False,
        region=region_points,
        model=str(weights_path),
        classes=args.classes,
        conf=args.conf,
    )

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            annotated = counter.count(frame)

            if writer is not None:
                writer.write(annotated)

            if args.show:
                cv2.imshow("Real-Time Object Counting", annotated)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if output_path is not None:
        print(f"Saved output video to: {output_path}")


if __name__ == "__main__":
    main()