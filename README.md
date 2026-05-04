# Perception Project - OBB Estimation Pipeline

This repo contains a full pipeline to reconstruct a scene with COLMAP, select 2D boxes for objects, and fit oriented 3D bounding boxes (OBB) for export in JSON.

## Prerequisites

- Windows
- Python 3.10 (recommended)
- COLMAP (Windows, nocuda build)

## Setup

Create a Python 3.10 venv and install dependencies:

```powershell
py -3.10 -m venv .venv310
.\.venv310\Scripts\python.exe -m pip install --upgrade pip
.\.venv310\Scripts\python.exe -m pip install open3d opencv-python
```

## Data Layout

The expected dataset directory is:

```
Data_per\Data\
  frame_000319.png
  ...
  poses.json
```

Intrinsics file:

```
intrinsic.json
```

## 1) COLMAP Sparse Reconstruction (CPU)

Set paths in PowerShell:

```powershell
$COLMAP="C:\Tools\COLMAP_CPU\colmap-x64-windows-nocuda\COLMAP"
$IMAGES="C:\Users\acer\OneDrive\Documents\percep\Data_per\Data"
$OUT="C:\Users\acer\OneDrive\Documents\percep\colmap_out"
$DB="$OUT\database.db"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null
Get-ChildItem -Path $IMAGES -Filter "frame_*.png" | Select-Object -ExpandProperty Name | Out-File "$OUT\image_list.txt" -Encoding ascii
```

Feature extraction and matching (CPU):

```powershell
& $COLMAP feature_extractor --database_path $DB --image_path $IMAGES --image_list_path "$OUT\image_list.txt" --ImageReader.single_camera 1 --ImageReader.camera_model PINHOLE --ImageReader.camera_params "1477.00974684544,1480.4424455584467,1298.2501500778505,686.8201623541711"
& $COLMAP exhaustive_matcher --database_path $DB --FeatureMatching.use_gpu 0
```

Mapper and export sparse points:

```powershell
New-Item -ItemType Directory -Force -Path "$OUT\sparse" | Out-Null
& $COLMAP mapper --database_path $DB --image_path $IMAGES --output_path "$OUT\sparse"
& $COLMAP model_converter --input_path "$OUT\sparse\0" --output_path "$OUT\sparse\points3D.ply" --output_type PLY
& $COLMAP model_converter --input_path "$OUT\sparse\0" --output_path "$OUT\sparse_txt" --output_type TXT
```

Outputs:

- Sparse point cloud: `colmap_out\sparse\points3D.ply`
- COLMAP text model: `colmap_out\sparse_txt` (cameras.txt, images.txt)

## 2) Annotate 2D Boxes

Use OpenCV to draw rectangles for each object in selected images.

Example (single entity, selected frames):

```powershell
.\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --output "C:\Temp\boxes_vga.json" --entities vga_socket --image_names "frame_000449.png,frame_000461.png,frame_000468.png"
```

Example (all frames for ethernet):

```powershell
.\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --output "C:\Temp\boxes_ethernet.json" --entities ethernet_socket --append
```

Recommended: create one combined boxes file for all three entities:

```powershell
\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --entities vga_socket --output "C:\Users\acer\OneDrive\Documents\percep\final_boxes.json"
\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --entities ethernet_socket --output "C:\Users\acer\OneDrive\Documents\percep\final_boxes.json" --append
\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --entities power_socket --output "C:\Users\acer\OneDrive\Documents\percep\final_boxes.json" --append
```

Tips:
- Draw tight boxes around the target object.
- Press **Enter** or **Space** to accept a box.
- Press **C** to skip if object is not visible.

## 3) Fit OBBs

The OBB fitting uses COLMAP poses for projection and aligns the result to `poses.json`.

Example (all entities from final_boxes.json):

```powershell
.\.venv310\Scripts\python.exe src\fit_obb.py --point_cloud "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse\points3D.ply" --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --poses "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data\poses.json" --intrinsics "C:\Users\acer\OneDrive\Documents\percep\intrinsic.json" --boxes "C:\Users\acer\OneDrive\Documents\percep\final_boxes.json" --output "C:\Users\acer\OneDrive\Documents\percep\final_answers.json" --min_views 3 --colmap_model "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse_txt" --align_to_poses --pose_is_c2w --trim_percent 5 --axis_convention camera_view
```

Final submission (four ports) is stored in:
- submit_boxes.json
- submit_answers.json

Final answers for the updated power socket annotations are stored in:
- final_answers.json

Example (final submission boxes and answers):

```powershell
.\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --entities ethernet_socket --image_names "frame_000465.png" --output "C:\Users\acer\OneDrive\Documents\percep\submit_boxes.json"
.\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --entities power_socket --image_names "frame_000465.png" --output "C:\Users\acer\OneDrive\Documents\percep\submit_boxes.json" --append
.\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --entities hdmi_socket_left --image_names "frame_000465.png" --output "C:\Users\acer\OneDrive\Documents\percep\submit_boxes.json" --append
.\.venv310\Scripts\python.exe src\select_boxes.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --entities usb_socket_top_right --image_names "frame_000465.png" --output "C:\Users\acer\OneDrive\Documents\percep\submit_boxes.json" --append

.\.venv310\Scripts\python.exe src\fit_obb.py --point_cloud "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse\points3D.ply" --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --poses "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data\poses.json" --intrinsics "C:\Users\acer\OneDrive\Documents\percep\intrinsic.json" --boxes "C:\Users\acer\OneDrive\Documents\percep\submit_boxes.json" --output "C:\Users\acer\OneDrive\Documents\percep\submit_answers.json" --min_views 1 --colmap_model "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse_txt" --align_to_poses --pose_is_c2w --trim_percent 5 --axis_convention camera_view
```

Optional trimming (drops extreme points along PCA axes):

```powershell
.\.venv310\Scripts\python.exe src\fit_obb.py --point_cloud "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse\points3D.ply" --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --poses "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data\poses.json" --intrinsics "C:\Users\acer\OneDrive\Documents\percep\intrinsic.json" --boxes "C:\Temp\boxes_vga.json" --output "C:\Users\acer\OneDrive\Documents\percep\answers_vga_trim5.json" --min_views 3 --colmap_model "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse_txt" --align_to_poses --pose_is_c2w --trim_percent 5
```

## 4) Visualize OBB Projection

Project OBB onto an image for sanity check:

```powershell
.\.venv310\Scripts\python.exe src\preview_obb.py --images_dir "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data" --image "frame_000359.png" --answers "C:\Users\acer\OneDrive\Documents\percep\answers_vga.json" --entity "vga_socket" --poses "C:\Users\acer\OneDrive\Documents\percep\Data_per\Data\poses.json" --intrinsics "C:\Users\acer\OneDrive\Documents\percep\intrinsic.json" --pose_is_c2w --output "C:\Temp\vga_preview_359.png"
```

## 5) Diagnostics

Box area report:

```powershell
.\.venv310\Scripts\python.exe src\print_box_areas.py --boxes "C:\Temp\boxes_vga.json" --entity "vga_socket"
```

Point hits per frame:

```powershell
.\.venv310\Scripts\python.exe src\debug_point_hits.py --point_cloud "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse\points3D.ply" --boxes "C:\Temp\boxes_power.json" --entity "power_socket" --colmap_model "C:\Users\acer\OneDrive\Documents\percep\colmap_out\sparse_txt"
```

Compare OBBs (VGA vs sample):

```powershell
.\.venv310\Scripts\python.exe src\compare_obb.py --a "C:\Users\acer\OneDrive\Documents\percep\answers_vga_trim5.json" --b "C:\Users\acer\OneDrive\Documents\percep\sample_vga_only.json" --entity "vga_socket"
```

## Notes

- `sample_answers.json` is not valid JSON due to placeholders (X, Y, rx, ...). Use `sample_vga_only.json` for comparisons.
- Sparse reconstruction may produce very few points on small objects (power socket). In that case, expect noisy OBBs unless you can run dense reconstruction with CUDA.

## Scripts

- `src/select_boxes.py` - Draw 2D boxes on images
- `src/fit_obb.py` - Fit OBB from filtered 3D points
- `src/preview_obb.py` - Project OBB to 2D image
- `src/print_box_areas.py` - Box area report
- `src/debug_point_hits.py` - Count 3D points inside boxes
- `src/compare_obb.py` - Compare two OBB JSON files
