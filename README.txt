MONOCULAR VISUAL ODOMETRY AND SPARSE MAPPING

Navigation Mapping coursework using Python, OpenCV, NumPy and VisPy.
Estimates camera trajectory and a sparse 3D map using ORB tracking,
keyframes, triangulation, PnP and Gauss-Newton pose refinement.

Install: python -m pip install -r requirements.txt
Run: python SLAM_VO.py --data_dir "path/to/rgb"
Options: python SLAM_VO.py --help

Input images are not included. OpenCV visualization requires a desktop.
Default output: traj_est.txt, in TUM format.
Earlier sample output is preserved under examples/.
Unknown scale and drift remain; loop closure is a placeholder.
See README.md for architecture, options and limitations.
