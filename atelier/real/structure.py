"""Calibrate the 25 full exterior photos of the stationary production car."""

from pathlib import Path
import numpy as np, cv2, pycolmap as c, sys

area = Path("atelier/real/work")
imgs = area / "exterior"
imgs.mkdir(parents=True, exist_ok=True)
folder = area / (sys.argv[1] if len(sys.argv) > 1 else "sfm")
folder.mkdir(exist_ok=True)
for i in range(25):
    path = imgs / f"{i:02d}.png"
    if not path.exists():
        a = cv2.imread(str(Path("refs/stock") / f"{i:02d}.jpg"))
        cv2.imwrite(str(path), cv2.resize(a, (1440, 1080), interpolation=cv2.INTER_CUBIC))
database = folder / "camera.db"
if not database.exists():
    reader = c.ImageReaderOptions(camera_model="SIMPLE_RADIAL", camera_params="1082,720,540,0")
    ext = c.FeatureExtractionOptions(num_threads=6)
    ext.sift.max_num_features = 8500
    ext.sift.peak_threshold = 0.0035
    c.extract_features(
        database,
        imgs,
        camera_mode=c.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=ext,
        device=c.Device.cpu,
    )
    opts = c.FeatureMatchingOptions(num_threads=8, guided_matching=False)
    opts.sift.max_ratio = 0.82
    c.match_exhaustive(database, matching_options=opts, device=c.Device.cpu)
opts = c.IncrementalPipelineOptions(
    num_threads=7,
    random_seed=19,
    min_num_matches=18,
    min_model_size=4,
    ba_refine_focal_length=True,
    ba_refine_principal_point=False,
    ba_refine_extra_params=True,
)
opts.mapper.init_min_num_inliers = 40
opts.mapper.abs_pose_min_num_inliers = 22
opts.mapper.init_min_tri_angle = 8
opts.mapper.filter_max_reproj_error = 3
opts.mapper.abs_pose_min_inlier_ratio = 0.14
opts.mapper.abs_pose_max_error = 6
opts.mapper.init_max_forward_motion = 0.99
opts.triangulation.ignore_two_view_tracks = False
opts.ba_use_gpu = False
models = c.incremental_mapping(database, imgs, folder, opts)
for k, model in models.items():
    print("MODEL", k, model.summary())
    print([cam.params for cam in model.cameras.values()])
    for img in sorted(model.images.values(), key=lambda im: im.name):
        print(
            img.name,
            img.num_points3D,
            img.projection_center().round(3),
            img.cam_from_world().rotation.matrix()[2].round(3),
        )
    model.export_PLY(folder / f"{k}.ply")
