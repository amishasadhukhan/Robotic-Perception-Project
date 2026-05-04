import argparse
import json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print box areas per frame.")
    parser.add_argument("--boxes", required=True, help="Path to boxes JSON")
    parser.add_argument("--entity", required=True, help="Entity name to report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.boxes, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    images = data.get("images", {})
    rows = []
    for image_name, per_image in images.items():
        if args.entity not in per_image:
            continue
        x, y, w, h = per_image[args.entity]
        area = int(w) * int(h)
        rows.append((area, image_name, w, h, x, y))

    rows.sort(reverse=True)
    for area, image_name, w, h, x, y in rows:
        print(f"{image_name}: area={area} w={w} h={h} x={x} y={y}")


if __name__ == "__main__":
    main()
