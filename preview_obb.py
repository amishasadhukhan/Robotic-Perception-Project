import argparse
import json
import os
from typing import Dict, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project OBB to image and visualize.")
    parser.add_argument("--images_dir", required=True, help="Directory with frame_*.png images")
    parser.add_argument("--image", required=True, help="Image name, e.g., frame_000449.png")
    parser.add_argument("--answers", required=True, help="Path to answers JSON")
    parser.add_argument("--entity", required=True, help="Entity name to visualize")
    parser.add_argument("--poses", required=True, help="poses.json path")
    parser.add_argument("--intrinsics", required=True, help="intrinsic.json path")
    parser.add_argument("--pose_is_c2w", action="store_true", help="Treat poses as camera-to-world")
    parser.add_argument("--output", default="", help="Optional output image path")
    return parser.parse_args()


def load_intrinsics(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    return np.array(data["camera_matrix"], dtype=np.float64)


def load_poses(path: str) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    poses = {}
    for key, value in data.items():
        poses[str(key)] = np.array(value, dtype=np.float64)
    return poses


def frame_index_from_name(name: str) -> str:
    base = os.path.splitext(name)[0]
    idx = base.split("_")[-1]
    return str(int(idx))


def world_to_camera_matrix(pose: np.ndarray, pose_is_c2w: bool) -> Tuple[np.ndarray, np.ndarray]:
    if pose_is_c2w:
        r_wc = pose[:3, :3]
        t_wc = pose[:3, 3]
        r_cw = r_wc.T
        t_cw = -r_cw @ t_wc
    else:
        r_cw = pose[:3, :3]
        t_cw = pose[:3, 3]
    return r_cw, t_cw


def load_obb(answers_path: str, entity: str) -> Dict[str, np.ndarray]:
    with open(answers_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    for item in data:
        if item.get("entity") == entity:
            obb = item.get("obb", {})
            center = np.array(obb["center"], dtype=np.float64)
            extent = np.array(obb["extent"], dtype=np.float64)
            rotation = np.array(obb["rotation"], dtype=np.float64)
            return {"center": center, "extent": extent, "rotation": rotation}
    raise ValueError(f"Entity not found: {entity}")


def obb_corners(obb: Dict[str, np.ndarray]) -> np.ndarray:
    center = obb["center"]
    extent = obb["extent"] * 0.5
    rotation = obb["rotation"]

    corners = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                local = np.array([sx * extent[0], sy * extent[1], sz * extent[2]], dtype=np.float64)
                world = rotation @ local + center
                corners.append(world)
    return np.stack(corners, axis=0)


def project_points(points: np.ndarray, k: np.ndarray, r_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
    pts_cam = (r_cw @ points.T).T + t_cw
    z = pts_cam[:, 2]
    u = k[0, 0] * (pts_cam[:, 0] / z) + k[0, 2]
    v = k[1, 1] * (pts_cam[:, 1] / z) + k[1, 2]
    return np.stack([u, v], axis=1)


def draw_obb(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(int)
    edges = [
        (0, 1), (0, 2), (0, 4),
        (1, 3), (1, 5),
        (2, 3), (2, 6),
        (3, 7),
        (4, 5), (4, 6),
        (5, 7),
        (6, 7),
    ]
    for a, b in edges:
        cv2.line(image, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
    return image


def main() -> None:
    args = parse_args()
    image_path = os.path.join(args.images_dir, args.image)
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    k = load_intrinsics(args.intrinsics)
    poses = load_poses(args.poses)
    frame_idx = frame_index_from_name(args.image)
    if frame_idx not in poses:
        raise ValueError(f"Pose missing for image: {args.image}")

    r_cw, t_cw = world_to_camera_matrix(poses[frame_idx], args.pose_is_c2w)
    obb = load_obb(args.answers, args.entity)
    corners = obb_corners(obb)
    projected = project_points(corners, k, r_cw, t_cw)
    output = draw_obb(image, projected)

    if args.output:
        cv2.imwrite(args.output, output)
        print(f"Wrote {args.output}")
    else:
        cv2.imshow("OBB Preview", output)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
