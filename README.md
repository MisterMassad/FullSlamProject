# Monocular Visual Odometry and Sparse Mapping

A Python/OpenCV coursework prototype that estimates a camera trajectory and builds a sparse 3D map from an ordered monocular RGB image sequence. This is the Navigation Mapping project featured on my CV.

## Pipeline

- Track ORB features and estimate relative motion from image pairs.
- Select keyframes and triangulate sparse 3D map points.
- Use 2D–3D correspondences with PnP to estimate pose against the map.
- Refine camera pose with Gauss–Newton optimization and a Huber loss.
- Display feature matches, trajectory and map points, then export a TUM trajectory.

The implementation separates tracking, mapping, PnP relocalization, pose optimization and visualization into classes in `SLAM_VO.py`. Loop closure is a placeholder; the project does not perform loop closure or global bundle adjustment.

## Run

Use Python 3.10 or later. OpenCV display windows require a desktop session; the optional VisPy view also needs a working Qt/OpenGL environment.

```bash
python -m pip install -r requirements.txt
python SLAM_VO.py --data_dir "path/to/rgb"
```

Supply a folder of images sorted by filename. Numeric filenames become timestamps; other names use frame indices. The dataset is not included. Even when using a dataset that also contains depth, this script reads RGB images only.

Options available through `python SLAM_VO.py --help`:

| Option | Default | Purpose |
| --- | --- | --- |
| `--data_dir` | Required | RGB image directory |
| `--keyframe_stride` | 10 | Keyframe interval |
| `--pnp_stride` | 10 | PnP interval |
| `--gn_iters` | 8 | Pose-refinement iterations |
| `--show_every` | 1 | Visualization interval |
| `--traj_out` | `traj_est.txt` | Trajectory output path |

## Files and output

- `SLAM_VO.py`: implementation and command-line entry point.
- `requirements.txt`: runtime dependencies.
- `examples/traj_est.txt`: preserved output from an earlier run; not a ground-truth dataset.
- `README.txt`: concise plain-text project summary.

Trajectory rows use `timestamp tx ty tz qx qy qz qw`. Newly generated default output is ignored by Git.

## Limitations

Scale is unknown, camera intrinsics are approximated from image dimensions, and tracking can drift or fail on difficult sequences. This is an educational mapping prototype. No quantitative accuracy claim is made here.
