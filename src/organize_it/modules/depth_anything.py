import os
from typing import Optional, Tuple

import numpy as np


DEPTH_ANYTHING_V3_MODEL = "depth-anything/DA3METRIC-LARGE"
DEPTH_ANYTHING_V3_PROCESS_RES = 504
DEPTH_ANYTHING_V3_PROCESS_RES_METHOD = "upper_bound_resize"


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8:
        if image.dtype in (np.float16, np.float32, np.float64) and image.max() <= 1.0 + 1e-6:
            image = (image * 255.0).clip(0, 255).astype(np.uint8)
        else:
            image = image.clip(0, 255).astype(np.uint8)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"RGB must be (H,W,3[+]), got {image.shape}")
    if image.shape[2] > 3:
        image = image[..., :3]
    return image


def _save_depth_raw(depth_mm: np.ndarray, output_path: str) -> None:
    import cv2

    depth_min = float(depth_mm.min())
    depth_max = float(depth_mm.max())
    depth_normalized = (depth_mm - depth_min) / (depth_max - depth_min + 1e-8) * 65535.0
    depth_uint16 = depth_normalized.astype(np.uint16)
    cv2.imwrite(output_path, depth_uint16)


def _scale_intrinsics(
    K: np.ndarray,
    src_hw: Tuple[int, int],
    dst_hw: Tuple[int, int],
) -> np.ndarray:
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    if (src_h, src_w) == (dst_h, dst_w):
        return K
    scale_x = dst_w / float(src_w)
    scale_y = dst_h / float(src_h)
    K_scaled = K.copy()
    K_scaled[0, 0] *= scale_x
    K_scaled[0, 2] *= scale_x
    K_scaled[1, 1] *= scale_y
    K_scaled[1, 2] *= scale_y
    return K_scaled


class DepthAnythingEstimator:
    """
    Depth Anything V3 metric depth estimator.

    Input:
      - image_rgb: RGB image array
    Output:
      - depth_mm: float32 array in mm (H, W)
    """

    def __init__(
        self,
        model_name: str = DEPTH_ANYTHING_V3_MODEL,
        process_res: int = DEPTH_ANYTHING_V3_PROCESS_RES,
        process_res_method: str = DEPTH_ANYTHING_V3_PROCESS_RES_METHOD,
    ):
        self.model_name = model_name
        self.process_res = int(process_res)
        self.process_res_method = process_res_method

    def __call__(
        self,
        image_rgb: np.ndarray,
        save_path: Optional[str] = None,
        save_name: str = "current",
        camera_intrinsics: Optional[np.ndarray] = None,
        intrinsics_image_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        import cv2

        image_rgb = _ensure_rgb_uint8(image_rgb)
        H, W = image_rgb.shape[:2]

        use_metric_scale = False
        focal_px = None
        if camera_intrinsics is not None:
            K = np.asarray(camera_intrinsics, dtype=np.float32)
            if intrinsics_image_size is not None:
                K = _scale_intrinsics(K, intrinsics_image_size, (H, W))
            focal_px = float((K[0, 0] + K[1, 1]) * 0.5)
            if "metric" in self.model_name.lower():
                use_metric_scale = True

        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained(self.model_name).to("cuda").eval()
        prediction = model.inference(
            image=[image_rgb],
            process_res=self.process_res,
            process_res_method=self.process_res_method,
        )
        depth_m = np.asarray(prediction.depth[0], dtype=np.float32)
        if use_metric_scale:
            depth_m = depth_m * focal_px / 300.0

        # Resize to original image size if needed
        if depth_m.shape != (H, W):
            depth_m = cv2.resize(depth_m, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        depth_mm = depth_m * 1000.0

        if save_path:
            os.makedirs(save_path, exist_ok=True)
            raw_path = os.path.join(save_path, f"{save_name}_depth_raw.png")
            _save_depth_raw(depth_mm, raw_path)

        return depth_mm
