import argparse
import json
import os
from typing import Dict, List

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select 2D boxes for target entities.")
    parser.add_argument("--images_dir", required=True, help="Directory with frame_*.png images")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing JSON instead of overwriting",
    )
    parser.add_argument(
        "--entities",
        default="ethernet_socket,power_socket",
        help="Comma-separated entity names",
    )
    parser.add_argument(
        "--image_names",
        default="",
        help="Comma-separated image names to annotate (default: all images)",
    )
    parser.add_argument(
        "--image_list_file",
        default="",
        help="Text file with one image name per line",
    )
    return parser.parse_args()


def load_image_list(images_dir: str, image_names: str, image_list_file: str) -> List[str]:
    if image_names:
        names = [name.strip() for name in image_names.split(",") if name.strip()]
        return names
    if image_list_file:
        with open(image_list_file, "r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]
    files = [f for f in os.listdir(images_dir) if f.lower().startswith("frame_") and f.lower().endswith(".png")]
    return sorted(files)


def main() -> None:
    args = parse_args()
    entities = [e.strip() for e in args.entities.split(",") if e.strip()]
    image_names = load_image_list(args.images_dir, args.image_names, args.image_list_file)

    results: Dict[str, Dict[str, List[int]]] = {"images": {}}
    if args.append and os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if isinstance(existing, dict) and "images" in existing:
            results["images"].update(existing.get("images", {}))

    for image_name in image_names:
        image_path = os.path.join(args.images_dir, image_name)
        image = cv2.imread(image_path)
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        results["images"].setdefault(image_name, {})
        for entity in entities:
            window_name = f"{image_name} - {entity}"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            box = cv2.selectROI(window_name, image, fromCenter=False, showCrosshair=True)
            cv2.destroyWindow(window_name)

            x, y, w, h = [int(v) for v in box]
            if w == 0 or h == 0:
                print(f"Skipped {entity} in {image_name}")
                continue
            results["images"][image_name][entity] = [x, y, w, h]

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Wrote boxes to {args.output}")


if __name__ == "__main__":
    main()
