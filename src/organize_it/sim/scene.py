# open a empty scene with a random/assigned color, and with a random/assigned background.
# also table size is configurable.
# the scene does not have a robot, but you can add it later on.

import numpy as np
import sapien.core as sapien

from organize_it.config import DATASET_ROOT

from .robotwin_migration import (
    TidyScene,
)  # Base_Task class from RoboTwin, include lots of scene initialization functions.
from .objects import AssetLibrary, spawn as spawn

LIBRARY = AssetLibrary()


# only configure the table and background. As the mininum layer.
def create_scene(
    headless=False,
    use_hdri=False,
    table_length=1.2,
    table_width=0.7,
    table_height=0.74,
    table_thickness=0.05,
    table_texture_id=None,
    wall_texture_id=None,
    random_background=False,
    random_light=False,
    scene_fps=100.0,
    render_freq=10,
):
    tidy_scene = TidyScene(random_background=random_background)

    tidy_scene.random_light = random_light
    if headless == True and render_freq != 0:
        tidy_scene.render_freq = 0
        print("[GUI] render freq is for GUI rendering, force to zero in headless mode.")
    else:
        tidy_scene.render_freq = render_freq

    no_wall = True  # walls removed by default; pass wall_texture_id has no effect while this holds
    if use_hdri == True:
        have_ground = False
        no_default_light = True
    else:
        have_ground = True
        no_default_light = False

    tidy_scene.setup_scene(
        have_ground=have_ground,
        no_default_light=no_default_light,
        timestep=1 / scene_fps,
        ground_height=0.0,
        static_friction=0.5,
        dynamic_friction=0.5,
        restitution=0,
        ambient_light=[0.5, 0.5, 0.5],
        shadow=True,
        direction_lights=[[[0, 0.5, -1], [0.5, 0.5, 0.5]]],
        point_lights=[[[1, 0, 1.8], [1, 1, 1]], [[-1, 0, 1.8], [1, 1, 1]]],
        camera_xyz_x=0.4,
        camera_xyz_y=0.22,
        camera_xyz_z=1.5,
        camera_rpy_r=0,
        camera_rpy_p=-0.8,
        camera_rpy_y=2.45,
    )

    # HDRI environment support
    if use_hdri:
        tidy_scene.scene.set_environment_map(
            str(DATASET_ROOT / "assets" / "hdri" / "sundowner_overlook_1k.exr")
        )

    # load table
    # after table loading we will have a self.tabletop_2D_area to use.
    tidy_scene.robotwin_create_table_and_wall(
        no_wall=no_wall,
        no_table=False,
        table_length=table_length,
        table_width=table_width,
        table_height=table_height,
        table_thickness=table_thickness,
        table_texture_id=table_texture_id,
        wall_texture_id=wall_texture_id,
    )
    tidy_scene.table = {
        "length": table_length,
        "width": table_width,
        "height": table_height,
        "thickness": table_thickness,
    }

    tidy_scene.objects = {}  # scene-unique id -> SceneObject

    return tidy_scene  # contains .scene (SAPIEN scene) and .viewer (SAPIEN viewer) and other settings


def look_at(eye, target, up=(0, 0, 1)) -> sapien.Pose:
    """Camera pose looking from `eye` to `target` (SAPIEN camera faces +x, +y left, +z up)."""
    eye, target = np.array(eye, float), np.array(target, float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    matrix = np.eye(4)
    matrix[:3, :3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
    matrix[:3, 3] = eye
    return sapien.Pose(matrix)


def add_camera(
    tidy_scene: TidyScene, width=1024, height=768, eye=(0.0, -0.85, 1.6), target=(0.0, 0.0, 0.74), fovy=0.85
):
    camera = tidy_scene.scene.add_camera("editor_cam", width, height, fovy=fovy, near=0.05, far=100)
    camera.set_local_pose(look_at(eye, target))
    tidy_scene.camera = camera
    return camera
