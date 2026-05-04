import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import open3d as o3d


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit OBBs from projected point clouds.")
    parser.add_argument("--point_cloud", required=True, help="Path to reconstructed point cloud (.ply)")
    parser.add_argument("--images_dir", required=True, help="Directory with frame_*.png images")
    parser.add_argument("--poses", required=True, help="poses.json path")
    parser.add_argument("--intrinsics", required=True, help="intrinsic.json path")
    parser.add_argument(
        "--colmap_model",
        default="",
        help="Path to COLMAP text model folder (cameras.txt, images.txt)",
    )
    parser.add_argument(
        "--align_to_poses",
        action="store_true",
        help="Align COLMAP world to provided poses for final output",
    )
    parser.add_argument("--boxes", required=True, help="Boxes JSON from select_boxes.py")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument(
        "--base_answers",
        default="",
        help="Existing answers JSON to update (e.g., sample_answers.json)",
    )
    parser.add_argument("--min_views", type=int, default=2, help="Min views for point consistency")
    parser.add_argument("--pose_is_c2w", action="store_true", help="Treat poses as camera-to-world")
    parser.add_argument(
        "--trim_percent",
        type=float,
        default=0.0,
        help="Percent to trim from each end along PCA axes (e.g., 5 for 5%%)",
    )
    parser.add_argument(
        "--axis_convention",
        default="none",
        choices=["none", "extent_world", "camera_view"],
        help="Axis convention for deterministic rotation",
    )
    return parser.parse_args()


def load_intrinsics(path: str) -> Tuple[np.ndarray, int, int]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    k = np.array(data["camera_matrix"], dtype=np.float64)
    width = int(data["image_width"])
    height = int(data["image_height"])
    return k, width, height


def load_poses(path: str) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    poses = {}
    for key, value in data.items():
        poses[str(key)] = np.array(value, dtype=np.float64)
    return poses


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
        image_id = int(parts[0])
        qvec = np.array([float(v) for v in parts[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in parts[5:8]], dtype=np.float64)
        camera_id = int(parts[8])
        name = parts[9]
        r_cw = qvec_to_rotmat(qvec)
        images[name] = {
            "image_id": image_id,
            "r_cw": r_cw,
            "t_cw": tvec,
            "camera_id": camera_id,
        }

    return images, cameras


def frame_index_from_name(name: str) -> str:
    base = os.path.splitext(name)[0]
    idx = base.split("_")[-1]
    return str(int(idx))


def camera_center_from_pose(pose: np.ndarray, pose_is_c2w: bool) -> np.ndarray:
    r_cw, t_cw = world_to_camera_matrix(pose, pose_is_c2w)
    return -r_cw.T @ t_cw


def camera_center_from_colmap(r_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
    return -r_cw.T @ t_cw


def compute_view_direction(
    poses: Dict[str, np.ndarray],
    boxes: Dict[str, Dict[str, List[int]]],
    entity: str,
    pose_is_c2w: bool,
    obb_center: np.ndarray,
) -> np.ndarray:
    directions = []
    for image_name, per_image in boxes.items():
        if entity not in per_image:
            continue
        frame_idx = frame_index_from_name(image_name)
        if frame_idx not in poses:
            continue
        cam_center = camera_center_from_pose(poses[frame_idx], pose_is_c2w)
        directions.append(cam_center - obb_center)
    if not directions:
        return np.zeros(3)
    mean_dir = np.mean(np.stack(directions, axis=0), axis=0)
    norm = np.linalg.norm(mean_dir)
    if norm < 1e-9:
        return np.zeros(3)
    return mean_dir / norm


def apply_camera_view_convention(
    rotation: np.ndarray,
    extent: np.ndarray,
    view_dir: np.ndarray,
) -> np.ndarray:
    if np.linalg.norm(view_dir) < 1e-9:
        return rotation

    depth_idx = int(np.argmin(extent))
    if np.dot(rotation[:, depth_idx], view_dir) < 0:
        rotation[:, depth_idx] *= -1.0

    if np.linalg.det(rotation) < 0:
        other_axes = [0, 1, 2]
        other_axes.remove(depth_idx)
        flip_idx = other_axes[int(np.argmin(extent[other_axes]))]
        rotation[:, flip_idx] *= -1.0
    return rotation


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    cov = (dst_centered.T @ src_centered) / src.shape[0]
    u, s, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    var_src = np.sum(src_centered ** 2) / src.shape[0]
    scale = np.sum(s) / var_src
    t = dst_mean - scale * r @ src_mean
    return scale, r, t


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


def filter_points_for_entity(
    points: np.ndarray,
    k: np.ndarray,
    boxes: Dict[str, Dict[str, List[int]]],
    poses: Dict[str, np.ndarray],
    entity: str,
    min_views: int,
    pose_is_c2w: bool,
) -> np.ndarray:
    counts = np.zeros(points.shape[0], dtype=np.int32)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]

    for image_name, per_image in boxes.items():
        if entity not in per_image:
            continue
        frame_idx = frame_index_from_name(image_name)
        if frame_idx not in poses:
            print(f"Missing pose for {image_name} (index {frame_idx})")
            continue
        x, y, w, h = per_image[entity]

        r_cw, t_cw = world_to_camera_matrix(poses[frame_idx], pose_is_c2w)
        pts_cam = (r_cw @ points.T).T + t_cw
        z = pts_cam[:, 2]
        valid = z > 1e-6
        u = fx * (pts_cam[:, 0] / z) + cx
        v = fy * (pts_cam[:, 1] / z) + cy
        inside = (u >= x) & (u <= x + w) & (v >= y) & (v <= y + h)
        counts[valid & inside] += 1

    return points[counts >= min_views]


def filter_points_with_colmap(
    points: np.ndarray,
    boxes: Dict[str, Dict[str, List[int]]],
    colmap_images: Dict[str, Dict[str, np.ndarray]],
    colmap_cameras: Dict[int, Dict[str, np.ndarray]],
    entity: str,
    min_views: int,
) -> np.ndarray:
    counts = np.zeros(points.shape[0], dtype=np.int32)

    for image_name, per_image in boxes.items():
        if entity not in per_image:
            continue
        if image_name not in colmap_images:
            print(f"Missing COLMAP pose for {image_name}")
            continue
        x, y, w, h = per_image[entity]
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
        counts[valid & inside] += 1

    return points[counts >= min_views]


def remove_outliers(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 10:
        return points
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    filtered, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return np.asarray(filtered.points)


def fit_obb(points: np.ndarray, axis_convention: str) -> Dict[str, List[List[float]]]:
    if points.shape[0] < 3:
        raise ValueError("Not enough points to fit OBB")

    centroid = points.mean(axis=0)
    centered = points - centroid
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    r = eigvecs[:, order]

    if np.linalg.det(r) < 0:
        r[:, 2] *= -1.0

    local = (r.T @ centered.T).T
    if points.shape[0] >= 10:
        trim = np.clip(TRIM_PERCENT / 100.0, 0.0, 0.45)
        if trim > 0:
            lower = np.quantile(local, trim, axis=0)
            upper = np.quantile(local, 1.0 - trim, axis=0)
            keep = np.all((local >= lower) & (local <= upper), axis=1)
            if np.sum(keep) >= 3:
                local = local[keep]

    if axis_convention == "extent_world":
        min_local = local.min(axis=0)
        max_local = local.max(axis=0)
        extent = max_local - min_local
        order = np.argsort(extent)[::-1]
        r = r[:, order]

        world_axes = np.eye(3)
        for idx in range(3):
            if np.dot(r[:, idx], world_axes[:, idx]) < 0:
                r[:, idx] *= -1.0

        if np.linalg.det(r) < 0:
            r[:, 2] *= -1.0

        local = (r.T @ centered.T).T
    min_local = local.min(axis=0)
    max_local = local.max(axis=0)
    extent = (max_local - min_local).tolist()
    center_local = (min_local + max_local) * 0.5
    center_world = (r @ center_local) + centroid

    return {
        "center": center_world.tolist(),
        "extent": extent,
        "rotation": r.tolist(),
    }


def main() -> None:
    args = parse_args()
    k, _, _ = load_intrinsics(args.intrinsics)
    poses = load_poses(args.poses)
    colmap_images = {}
    colmap_cameras = {}
    if args.colmap_model:
        colmap_images, colmap_cameras = load_colmap_text_model(args.colmap_model)

    align_scale = 1.0
    align_r = np.eye(3)
    align_t = np.zeros(3)
    if args.colmap_model and args.align_to_poses:
        src_centers = []
        dst_centers = []
        for image_name, meta in colmap_images.items():
            frame_idx = frame_index_from_name(image_name)
            if frame_idx not in poses:
                continue
            src_centers.append(camera_center_from_colmap(meta["r_cw"], meta["t_cw"]))
            dst_centers.append(camera_center_from_pose(poses[frame_idx], args.pose_is_c2w))
        if len(src_centers) < 3:
            raise ValueError("Not enough camera correspondences to align COLMAP to poses")
        src = np.stack(src_centers, axis=0)
        dst = np.stack(dst_centers, axis=0)
        align_scale, align_r, align_t = estimate_similarity_transform(src, dst)
        print("Aligned COLMAP to provided poses")

    with open(args.boxes, "r", encoding="utf-8") as handle:
        boxes_data = json.load(handle)
    boxes = boxes_data.get("images", {})

    cloud = o3d.io.read_point_cloud(args.point_cloud)
    points = np.asarray(cloud.points)

    entities = sorted({entity for per_image in boxes.values() for entity in per_image.keys()})
    results = []

    for entity in entities:
        if args.colmap_model:
            filtered = filter_points_with_colmap(
                points,
                boxes,
                colmap_images,
                colmap_cameras,
                entity,
                args.min_views,
            )
        else:
            filtered = filter_points_for_entity(points, k, boxes, poses, entity, args.min_views, args.pose_is_c2w)
        filtered = remove_outliers(filtered)
        global TRIM_PERCENT
        TRIM_PERCENT = args.trim_percent
        obb = fit_obb(filtered, args.axis_convention)
        if args.colmap_model and args.align_to_poses:
            center = np.array(obb["center"], dtype=np.float64)
            rotation = np.array(obb["rotation"], dtype=np.float64)
            center = align_scale * (align_r @ center) + align_t
            rotation = align_r @ rotation
            obb["center"] = center.tolist()
            obb["rotation"] = rotation.tolist()
            obb["extent"] = (align_scale * np.array(obb["extent"], dtype=np.float64)).tolist()
        if args.axis_convention == "camera_view":
            if not (args.colmap_model and args.align_to_poses):
                raise ValueError("camera_view convention requires --colmap_model and --align_to_poses")
            center = np.array(obb["center"], dtype=np.float64)
            extent = np.array(obb["extent"], dtype=np.float64)
            rotation = np.array(obb["rotation"], dtype=np.float64)
            view_dir = compute_view_direction(poses, boxes, entity, args.pose_is_c2w, center)
            rotation = apply_camera_view_convention(rotation, extent, view_dir)
            obb["rotation"] = rotation.tolist()
        results.append({"entity": entity, "obb": obb})
        print(f"{entity}: {filtered.shape[0]} points")

    if args.base_answers and os.path.exists(args.base_answers):
        with open(args.base_answers, "r", encoding="utf-8") as handle:
            base = json.load(handle)
        base_by_entity = {item["entity"]: item for item in base}
        for item in results:
            base_by_entity[item["entity"]] = item
        results = [base_by_entity[key] for key in sorted(base_by_entity.keys())]

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Wrote answers to {args.output}")


if __name__ == "__main__":
    main()
