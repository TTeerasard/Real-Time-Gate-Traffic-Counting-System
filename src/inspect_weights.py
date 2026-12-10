import argparse
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser(description="Inspect YOLO checkpoint metadata")
    parser.add_argument("--weights", type=str, required=True, help="Path to .pt checkpoint file")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weights_path}")

    ckpt = torch.load(str(weights_path), map_location=torch.device("cpu"))
    if isinstance(ckpt, dict):
        print("Keys:", list(ckpt.keys()))
        for key in ("train_args", "training_args", "epoch", "best_fitness"):
            if key in ckpt:
                print(f"{key}: {ckpt[key]}")
    else:
        print("Loaded object type:", type(ckpt))


if __name__ == "__main__":
    main()