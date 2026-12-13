import hashlib
import pickle
from typing import Optional, Dict, List, Any, Tuple
import numpy as np


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Support loading pickles produced by newer NumPy module paths."""

    def find_class(self, module: str, name: str):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def _load_pickle_compat(path: str) -> Any:
    with open(path, "rb") as f:
        return _NumpyCompatUnpickler(f).load()


def load_depth_pkl(depth_pkl_path: str) -> np.ndarray:
    """
    Load depth from pkl and normalize to float32 HxW (mm).
    Accepts HxW or HxWx1 in file; returns HxW.
    """
    depth = _load_pickle_compat(depth_pkl_path)
    depth = np.asarray(depth).astype(np.float32)
    depth = np.squeeze(depth)
    if depth.ndim != 2:
        raise ValueError(f"Depth must be HxW or HxWx1, got shape={depth.shape}")
    return depth


class TA_Real_Object:
    def __init__(
        self,
        obj_id: str,
        mask: Optional[np.ndarray] = None,
        goal_mask: Optional[np.ndarray] = None,
        raw_goal_mask_id: Optional[int] = None,
        voxel_prior: Optional[np.ndarray] = None,
        real_voxels: Optional[np.ndarray] = None,
        meta_data: Optional[List[Dict[str, Any]]] = None,
        complete_voxels: Optional[np.ndarray] = None,
        pre_Transform: Optional[np.ndarray] = None,
        refined_transform: Optional[np.ndarray] = None,
        pose_after_render_fix: Optional[np.ndarray] = None,
        pose_after_layout: Optional[np.ndarray] = None,
        pose_after_physics: Optional[np.ndarray] = None,
        any6d_scaled_mesh: Optional[Dict[str, np.ndarray]] = None,
        any6d_original_pose: Optional[np.ndarray] = None,
        final_target_pose: Optional[np.ndarray] = None,
        real_pt_transform: Optional[np.ndarray] = None,
        goal_confine_box: Optional[Dict[str, Any]] = None,
        rotation_type: Optional[str] = None,
        special_pattern: Optional[str] = None,
        inside_of: Optional[str] = None,
        starts_off_table: bool = False,
        v2_rgb_track_pose: Optional[np.ndarray] = None,
        v2_position: Optional[np.ndarray] = None,
        v2_rotation: Optional[np.ndarray] = None,
        v2_real_pt_transform: Optional[np.ndarray] = None,
    ):
        self.obj_id = obj_id
        self.mask = mask  # 对原始RGB进行分割的结果（来自sam3）
        self.goal_mask = goal_mask  # 对goal图像进行分割的结果（来自sam3）
        self.raw_goal_mask_id = (
            raw_goal_mask_id  # 原始goal segmentation mask数字id，用于识别多个物体共享同一目标mask
        )
        self.voxel_prior = voxel_prior  # 各个物体的3D几何先验（来自sam3d）
        self.real_voxels = (
            real_voxels  # 使用RGBD图像搭建的，转换到table axis的点云。（来自point_cloud_scene_builder）
        )
        self.any6d_scaled_mesh = any6d_scaled_mesh  # 使用Any6D对物体进行缩放后的mesh（来自any6d）
        self.any6d_original_pose = any6d_original_pose  # 原始的位姿（世界坐标系，4x4）
        self.complete_voxels = complete_voxels  # 使用点云补全模型对场景做的补全。（来自completion）
        self.pre_Transform = pre_Transform  # 预估的世界系增量变换 delta（4x4），用于 old_world -> new_world
        self.refined_transform = refined_transform  # 稳定性微调后的位姿变换 delta（世界坐标系，4x4）
        self.pose_after_render_fix = (
            pose_after_render_fix  # render optimization 选出的目标绝对位姿（世界坐标系，4x4）
        )
        self.pose_after_layout = (
            pose_after_layout  # layout optimization 选出的目标绝对位姿（世界坐标系，4x4）
        )
        self.pose_after_physics = (
            pose_after_physics  # physics optimization 选出的目标绝对位姿（世界坐标系，4x4）
        )
        self.final_target_pose = (
            final_target_pose  # 最终目标绝对位姿：any6d_scaled_mesh(local) -> goal_world（4x4）
        )
        self.real_pt_transform = real_pt_transform  # 真正作用于真实点云 real_voxels 的 world 系增量变换 delta（4x4），current_world -> goal_world；由 goal_confine pose-fix 写入
        self.goal_confine_box = goal_confine_box  # 该物体在 goal 空间的 yaw-only OBB dict {center,yaw,half_extent,aspect_ratio,oriented}（world/table 系，同 real_voxels 帧）；由 goal_confine pose-fix 写入
        self.rotation_type = rotation_type  # VLM判断的旋转类型：XYZ-Yaw Only / Full SE(3)
        self.special_pattern = special_pattern  # VLM判断的特殊关系：inside / none
        self.inside_of = inside_of  # 当special_pattern为inside时，目标容器物体id/name
        self.starts_off_table = starts_off_table  # 初始(current)时是否不直接放在桌面上（叠在其它物体上），来自current_support_graph；render fix据此解除z-tilt限制
        self.v2_rgb_track_pose = (
            v2_rgb_track_pose  # (4,4) world-frame RGBTrack pose, T_world_from_local. Step H writes this.
        )
        self.v2_position = (
            v2_position  # (3,) final object center position in world frame. Step I writes this.
        )
        self.v2_rotation = v2_rotation  # (3,3) object rotation around its center. Step I writes this for now.
        self.v2_real_pt_transform = (
            v2_real_pt_transform  # (4,4) final world-frame transform applied to original real point cloud.
        )

        self.meta_data = (
            meta_data if meta_data is not None else []
        )  # 其他的辅助信息，比如SAM3D预测的pose和scale

    def add_meta(self, source: str, payload: Dict[str, Any]) -> None:
        self.meta_data.append({"source": source, "payload": payload})


class TA_Real_Scene:
    def __init__(
        self,
        rgb: Optional[np.ndarray] = None,
        depth: Optional[np.ndarray] = None,
        objects: Optional[Dict[str, TA_Real_Object]] = None,
        camera_info: Optional[Dict[str, Any]] = None,
    ):
        # current image
        self.camera_info = camera_info if camera_info is not None else {}
        self.rgb = rgb
        self.depth = depth
        self.current_table_mask = None

        # goal image
        self.goal_image = None  # goal RGB image resized to current resolution (HxWx3, uint8)
        self.goal_estimate_depth = None  # aligned goal depth in mm, same HxW as current depth
        self.goal_table_mask = None

        # items
        self.objects = objects if objects is not None else {}

        self.handling_flags = {
            "sam3": False,
            "sam3d": False,
            "point_cloud_scene_builder": False,
            "voxel_completion": False,
            "pre_pose": False,
            "pose_refine": False,
            "render_optimization": False,
            "goal_confine": False,
            "planner": False,
        }

    def add_object(self, obj: TA_Real_Object) -> None:
        self.objects[obj.obj_id] = obj

    def set_handling_flag(self, flag: str, value: bool) -> None:
        self.handling_flags[flag] = value


def save_ta_real_scene(scene: TA_Real_Scene, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(scene, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_ta_real_scene(path: str) -> TA_Real_Scene:
    scene = _load_pickle_compat(path)
    if not isinstance(scene, TA_Real_Scene):
        raise TypeError(f"Expected TA_Real_Scene in {path}, got {type(scene).__name__}")
    return scene


def id_to_color_rgb(obj_id: str) -> Tuple[int, int, int]:
    digest = hashlib.md5(obj_id.encode("utf-8")).digest()
    r, g, b = digest[0], digest[1], digest[2]
    r = 64 + (r % 160)
    g = 64 + (g % 160)
    b = 64 + (b % 160)
    return r, g, b
