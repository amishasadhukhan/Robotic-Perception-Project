import argparse
import json
import math
from typing import Dict, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two OBBs for a given entity.")
    parser.add_argument("--a", required=True, help="First answers JSON")
    parser.add_argument("--b", required=True, help="Second answers JSON")
    parser.add_argument("--entity", required=True, help="Entity name to compare")
    return parser.parse_args()


def load_entity(path: str, entity: str) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    for item in data:
        if item.get("entity") == entity:
            obb = item.get("obb", {})
            return {
                "center": np.array(obb["center"], dtype=np.float64),
                "extent": np.array(obb["extent"], dtype=np.float64),
                "rotation": np.array(obb["rotation"], dtype=np.float64),
            }
    raise ValueError(f"Entity not found in {path}: {entity}")


def rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    r = r_b @ r_a.T
    trace = np.clip((np.trace(r) - 1.0) * 0.5, -1.0, 1.0)
    return math.degrees(math.acos(trace))


def best_rotation_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    sign_options = [
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    ]
    best = None
    for sx, sy, sz in sign_options:
        s = np.diag([sx, sy, sz])
        angle = rotation_angle_deg(r_a @ s, r_b)
        best = angle if best is None else min(best, angle)
    return float(best)


def main() -> None:
    args = parse_args()
    a = load_entity(args.a, args.entity)
    b = load_entity(args.b, args.entity)

    center_diff = np.linalg.norm(a["center"] - b["center"])
    extent_diff = np.linalg.norm(a["extent"] - b["extent"])
    rot_deg = best_rotation_angle_deg(a["rotation"], b["rotation"])

    print(f"Center L2: {center_diff:.6f}")
    print(f"Extent L2: {extent_diff:.6f}")
    print(f"Rotation angle: {rot_deg:.3f} deg")


if __name__ == "__main__":
    main()
