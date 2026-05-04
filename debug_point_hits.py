import argparse
import json
import os
from typing import Dict, Tuple

import numpy as np
import open3d as o3d


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count 3D points falling inside 2D boxes.")
    parser.add_argument("--point_cloud", required=True, help="Path to reconstructed point cloud (.ply)")
    parser.add_argument("--boxes", required=True, help="Boxes JSON from select_boxes.py")
    parser.add_argument("--entity", required=True, help="Entity name to analyze")
    parser.add_argument("--colmap_model", required=True, help="Path to COLMAP text model folder")
    return parser.parse_args()


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = qvec
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def load_colmap_text_model(model_path: str) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[int, Dict[str, np.ndarray]]]:
    cameras_path = os.path.join(model_path, "cameras.txt")
    images_path = os.path.join(model_path, "images.txt")

    cameras: Dict[int, Dict[str, np.ndarray]] = {}
    with open(cameras_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = np.array([float(v) for v in parts[4:]], dtype=np.float64)
            cameras[camera_id] = {"model": model, "width": width, "height": height, "params": params}

    images: Dict[str, Dict[str, np.ndarray]] = {}
    with open(images_path, "r", encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle if line.strip() and not line.startswith("#")]
    for idx in range(0, len(lines), 2):
        parts = lines[idx].split()
        qvec = np.array([float(v) for v in parts[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in parts[5:8]], dtype=np.float64)
        camera_id = int(parts[8])
        name = parts[9]
        r_cw = qvec_to_rotmat(qvec)
        images[name] = {
            "r_cw": r_cw,
            "t_cw": tvec,
            "camera_id": camera_id,
        }

    return images, cameras


def camera_k_from_colmap(camera: Dict[str, np.ndarray]) -> np.ndarray:
    model = camera["model"].upper()
    params = camera["params"]
    if model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
    elif model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
        f, cx, cy = params[:3]
        fx = fy = f
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def main() -> None:
    args = parse_args()
    with open(args.boxes, "r", encoding="utf-8") as handle:
        boxes = json.load(handle).get("images", {})

    colmap_images, colmap_cameras = load_colmap_text_model(args.colmap_model)
    cloud = o3d.io.read_point_cloud(args.point_cloud)
    points = np.asarray(cloud.points)

    totals = []
    for image_name, per_image in boxes.items():
        if args.entity not in per_image:
            continue
        if image_name not in colmap_images:
            print(f"Missing COLMAP pose for {image_name}")
            continue
        x, y, w, h = per_image[args.entity]
        meta = colmap_images[image_name]
        camera = colmap_cameras[meta["camera_id"]]
        k = camera_k_from_colmap(camera)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        r_cw = meta["r_cw"]
        t_cw = meta["t_cw"]

        pts_cam = (r_cw @ points.T).T + t_cw
        z = pts_cam[:, 2]
        valid = z > 1e-6
        u = fx * (pts_cam[:, 0] / z) + cx
        v = fy * (pts_cam[:, 1] / z) + cy
        inside = (u >= x) & (u <= x + w) & (v >= y) & (v <= y + h)
        count = int(np.sum(valid & inside))
        totals.append((count, image_name))

    totals.sort(reverse=True)
    for count, name in totals:
        print(f"{name}: {count} points")


if __name__ == "__main__":
    main()
