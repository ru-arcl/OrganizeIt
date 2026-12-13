"""Register reconstructed objects directly in the generated goal image."""

import sys
from pathlib import Path

import numpy as np
import trimesh

from organize_it import progress


def register(scene, object_ids, K, folder):
    third_party = Path(__file__).resolve().parents[3] / "third_party"
    sys.path[:0] = [str(third_party / name) for name in ("RGBTrack", "bop_toolkit")]
    from estimater import FoundationPose  # type: ignore
    from learning.training.predict_pose_refine import PoseRefinePredictor  # type: ignore
    from learning.training.predict_score import ScorePredictor  # type: ignore
    from tools import binary_search_scale  # type: ignore
    from Utils import dr, set_logging_format, set_seed  # type: ignore

    set_logging_format()
    set_seed(0)

    rgb = np.asarray(scene.goal_image, dtype=np.uint8)
    depth_m = np.asarray(scene.goal_estimate_depth, dtype=np.float32) / 1000
    scorer, refiner = ScorePredictor(), PoseRefinePredictor()
    context = dr.RasterizeCudaContext()
    poses = {}
    for name in progress.objects("rgbtrack", object_ids):
        obj = scene.objects[name]
        mesh = trimesh.Trimesh(**obj.any6d_scaled_mesh, process=False)
        mask = np.asarray(obj.goal_mask, dtype=bool)
        if mask.shape != rgb.shape[:2] or not mask.any():
            raise ValueError(f"{name}: invalid goal mask")
        estimator = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            glctx=context,
            debug=0,
            debug_dir=str(folder / "registration" / name),
        )
        poses[name], _ = binary_search_scale(
            estimator,
            mesh,
            rgb,
            depth_m,
            mask,
            np.asarray(K, dtype=np.float64),
            scale_min=0.2,
            scale_max=5.0,
            w=rgb.shape[1],
            h=rgb.shape[0],
            debug=False,
            register_iterations=5,
        )
    return poses
