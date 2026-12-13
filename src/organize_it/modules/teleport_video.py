from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from organize_it import progress
from .teleport_steps import STEPS_DIRNAME, StepRecorder

# --- tunables --------------------------------------------------------------
LIFT_Z = 0.00  # m -- drop height above the goal before release (low, so objects don't topple)
REFINE_DROP_LIFT = 0.005  # m -- Step-P1 refine: lift the object this much above its CURRENT
# rest pose, then let it drop back, so a small in-place rotation /
# nudge settles naturally (no collision-lift search -- it is already
# at a valid, gated-collision-free spot)
TILT_SNAP_DEG = 20.0  # deg -- snap small roll/pitch tilt back upright
COLLISION_LIFT_STEP = 0.005  # m -- raise by 0.5cm until initial penetration clears
COLLISION_LIFT_MAX_STEPS = 40
POST_COLLISION_CLEARANCE = 0.00  # m -- release at the first non-penetrating pose
COLLISION_PENETRATION_TOL = 1e-4
STATIC_PROBE_ERODE = 5e-4  # m -- hull erosion for the dynamics-free penetration probe
# (so a resting/touching contact is not counted as penetration)
# NOTE: the PhysX max-depenetration-velocity safety cap is applied globally at the
# spawn chokepoint (tidy_dataset simulations/objects.py: MAX_DEPENETRATION_VELOCITY),
# so it takes effect for both generation and teleport -- not set per body here.
SETTLE_MAX_STEPS = 250  # hard cap on physics steps per drop (safety)
SETTLE_MIN_STEPS = 20  # always step at least this many before early-stop
SETTLE_LIN_EPS = 0.01  # m/s -- below this (and ang) the object is "settled"
SETTLE_ANG_EPS = 0.10  # rad/s
HOLD_STEPS = 30  # short hold at scene start / end
RECORD_EVERY = 3  # capture one video frame every N physics steps
VIDEO_FPS = 30

DEFAULT_OUT_NAME = "teleport.mp4"


def _load_in_holder_relations(scene_dir: Path) -> dict[str, str]:
    path = Path(scene_dir) / "debug_real_pt_transform" / "final_dsl_filled.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    constraints = data.get("constraints")
    if not isinstance(constraints, list):
        raise ValueError(f"{path}: constraints must be a list")
    relations: dict[str, str] = {}
    for row in constraints:
        if not isinstance(row, dict) or row.get("type") != "in_holder":
            continue
        obj_id = str(row["object"])
        holder_id = str(row["holder"])
        if obj_id in relations and relations[obj_id] != holder_id:
            raise ValueError(f"{obj_id}: multiple in_holder targets")
        relations[obj_id] = holder_id
    return relations


def table_bounds(scene_dir: Path) -> tuple[float, float, float, float]:
    area_path = scene_dir / "tabletop_area.json"
    if area_path.exists():
        area = json.loads(area_path.read_text(encoding="utf-8"))
        return (
            float(area["min"][0]),
            float(area["max"][0]),
            float(area["min"][1]),
            float(area["max"][1]),
        )

    scene_json = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    table = scene_json["table"]
    return (
        -0.5 * float(table["length"]),
        0.5 * float(table["length"]),
        -0.5 * float(table["width"]),
        0.5 * float(table["width"]),
    )


def build_v0703_plan(scene_dir: Path) -> list[dict]:
    from organize_it.modules.mesh_dependency_solver_v0703 import (
        load_support_graphs_v0703,
        write_debug_dep_plan_v0703,
    )
    from organize_it.modules.mesh_group_stack_planner_v0703 import (
        solve_grouped_mesh_dependency_plan_v0703,
    )
    from organize_it.modules.dependency_teleport_planner_v2 import (
        DependencyGraphConfig,
        DynamicSolverConfig,
    )
    from organize_it.modules.utils import load_ta_real_scene

    scene_dir = Path(scene_dir)
    scene = load_ta_real_scene(str(scene_dir / "ta_real_scene.pkl"))
    # The plan only needs the in_holder topology (also on_top_of / align_axis). The
    # refined DSL is written by Step J (layout optimization) to
    # step_J_layout_optimization/; try it first, then the legacy locations for older
    # scenes / the ablation pipelines.
    dsl_candidates = [
        scene_dir / "step_J_layout_optimization" / "filled_layout_dsl.json",
        scene_dir / "debug_real_pt_transform" / "final_dsl_filled.json",
        scene_dir / "step_I_dof_filling" / "filled_layout_dsl.json",
    ]
    dsl_path = next((p for p in dsl_candidates if p.exists()), dsl_candidates[-1])
    filled = json.loads(dsl_path.read_text(encoding="utf-8"))
    constraints = filled["constraints"]
    if not isinstance(constraints, list):
        raise ValueError(f"{dsl_path.name} constraints must be a list")
    in_holder = [row for row in constraints if isinstance(row, dict) and row.get("type") == "in_holder"]
    contents: dict[str, set[str]] = {}
    for row in in_holder:
        contents.setdefault(str(row["holder"]), set()).add(str(row["object"]))
    # The exemption has to run both ways. Only the held objects used to get one, so
    # the holder itself was reported as blocked by the very things sitting inside it
    # -- a dependency nothing can discharge, since they arrive by being put in it.
    goal_occupancy_ignored: dict[str, set[str]] = {}
    for holder, held in contents.items():
        goal_occupancy_ignored.setdefault(holder, set()).update(held)
        for obj_id in held:
            goal_occupancy_ignored.setdefault(obj_id, set()).update((held - {obj_id}) | {holder})
    current_support, goal_support = load_support_graphs_v0703(scene_dir)
    # The executor inserts a held object into its holder, so the holder has to be
    # standing at its goal first. The planner only learns that ordering from the
    # goal support graph, which carries on_top_of edges but not in_holder ones --
    # so it was free to plan the pen before the pen holder, and the executor then
    # refused the step.
    goal_support = list(goal_support or [])
    known = {(str(upper), str(lower)) for upper, lower in goal_support}
    for row in in_holder:
        edge = (str(row["object"]), str(row["holder"]))
        if edge not in known:
            goal_support.append([edge[0], edge[1]])
            known.add(edge)
    bounds = table_bounds(scene_dir)
    # Each tier gets its own budget, and the ladder below has four of them, so a
    # generous budget is paid for on every scene that ends up at the last tier. A
    # scene that does not solve in 10s is very unlikely to solve at all -- measured
    # on 068, where the three strict tiers each burn their whole budget and the
    # legacy tier then solves in 0.6s. Spend the time on reaching that tier instead
    # (override with OI_TELEPORT_PLAN_BUDGET_S).
    budget_s = 10.0

    def _solve(
        point_cloud_only: bool,
        allow_forced: bool = False,
        legacy_goal_order: bool = False,
    ):
        graph_cfg = DependencyGraphConfig(point_cloud_only=point_cloud_only)
        solver_cfg = DynamicSolverConfig(
            time_budget_s=budget_s,
            allow_forced=allow_forced,
        )
        if legacy_goal_order:
            graph_cfg.goal_access_clearance = 0.0
            solver_cfg.buffer_cfg.min_clearance = 0.0
        return solve_grouped_mesh_dependency_plan_v0703(
            scene,
            table_bounds=bounds,
            current_support=current_support,
            goal_support=goal_support,
            goal_occupancy_ignored=goal_occupancy_ignored,
            graph_cfg=graph_cfg,
            solver_cfg=solver_cfg,
        )

    # Fallback ladder, each tier tried only if the previous did not solve:
    #   1. normal   -- RecGen mesh + observed point cloud
    #   2. cloud    -- observed point cloud only (a bad mesh injects false blockers)
    #   3. relaxed  -- break a mutual lift-block ring by releasing the spurious
    #                  lift-block a non-convex apex imposes on the object under it,
    #                  then let the solver re-plan normally (flag for manual review)
    result = _solve(point_cloud_only=False)
    if result["status"] != "solved":
        print(
            f"[planner-v0703] mesh+cloud solve did not finish ({result['status']}) "
            f"-> retrying point-cloud-only"
        )
        result = _solve(point_cloud_only=True)
        if result["status"] == "solved":
            print(
                "[planner-v0703] point-cloud-only solve succeeded (RecGen mesh was unreliable for this scene)"
            )
    if result["status"] != "solved":
        print(
            f"[planner-v0703] point-cloud-only did not finish ({result['status']}) "
            f"-> retrying with a relaxed lift-block ring"
        )
        forced = _solve(point_cloud_only=True, allow_forced=True)
        if forced["status"] == "solved":
            n_forced = sum(1 for s in forced["plan_steps"] if s.get("forced"))
            print(
                f"[planner-v0703] relaxed solve succeeded, released {n_forced} "
                f"spurious lift-block(s) -- flag for manual review"
            )
        result = forced

    if result["status"] != "solved":
        print("[planner-v0703] strict 40mm goal-access solve failed -> retrying the original clearance rules")
        result = _solve(
            point_cloud_only=True,
            allow_forced=True,
            legacy_goal_order=True,
        )
        if result["status"] == "solved":
            print("[planner-v0703] legacy goal-order fallback succeeded")

    debug_dir = scene_dir / "debug_dep_plan_v0703"
    debug_dir.mkdir(parents=True, exist_ok=True)
    (debug_dir / "dependency_graph.json").write_text(
        json.dumps(result.get("dependency_graph", {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if result["status"] != "solved":
        raise RuntimeError(f"v0703 dependency planner failed: {result['status']}")

    try:
        write_debug_dep_plan_v0703(
            scene,
            plan_steps=result["plan_steps"],
            out_dir=debug_dir,
            table_bounds=bounds,
            current_support=current_support,
            goal_support=goal_support,
        )
    except Exception as e:  # noqa: BLE001 -- debug frames must never fail the plan
        print(f"[planner-v0703] debug frame dump skipped ({type(e).__name__}: {e})")
    n_buf = sum(
        1
        for step in result["plan_steps"]
        if step.get("kind") == "buffer" or (step.get("kind") == "group" and step.get("sub_kind") == "buffer")
    )
    n_grp = sum(1 for step in result["plan_steps"] if step.get("kind") == "group")
    if result.get("grouped_fallback") is not None:
        print(
            f"[planner-v0703] grouped solve fell back to flat "
            f"({result['grouped_fallback'].get('stage')}/{result['grouped_fallback'].get('status')})"
        )
    print(
        f"[planner-v0703] solved: {len(result['plan_steps'])} steps "
        f"({n_grp} group moves, {n_buf} buffer detours)"
    )
    print(f"[planner-v0703] debug frames -> {debug_dir}")
    return result["plan_steps"]


def save_last_video_frame(video_path: Path, out_path: Path) -> None:
    import imageio.v2 as imageio

    last_frame = None
    reader = imageio.get_reader(str(video_path))
    try:
        for frame in reader:
            last_frame = frame
    finally:
        reader.close()
    if last_frame is None:
        raise RuntimeError(f"video has no frames: {video_path}")
    imageio.imwrite(str(out_path), last_frame)
    print(f"[teleport] final frame -> {out_path}")


def _save_executed_segmentation(camera, state, seg_out_path: Path) -> None:
    """Save the executed scene's per-object instance masks as ``{label: mask}``.

    Keyed by the layout object id (the pkl key, e.g. ``bowl_1``) so Step new_P2 can
    line each executed mask up with the optimized-DSL constraints. SAPIEN's
    Segmentation render target packs the actor-level id (== entity ``per_scene_id``)
    in channel 1. Best-effort: a failure here never breaks the teleport.
    """
    import pickle

    try:
        seg = np.asarray(camera.get_picture("Segmentation"))
        actor_seg = seg[..., 1].astype(np.int64)
        masks: dict[str, np.ndarray] = {}
        for st in state.values():
            entity = st.get("obj").entity if st.get("obj") is not None else None
            per_scene_id = getattr(entity, "per_scene_id", None)
            if per_scene_id is None:
                continue
            mask = actor_seg == int(per_scene_id)
            if bool(mask.any()):
                masks[str(st["pkl_key"])] = mask.astype(bool)
        seg_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(seg_out_path, "wb") as f:
            pickle.dump(masks, f)
        print(f"[teleport] executed segmentation ({len(masks)} objs) -> {seg_out_path}")
    except Exception as e:  # noqa: BLE001 -- segmentation is a debug aid, never fatal
        print(f"[teleport] executed segmentation skipped ({type(e).__name__}: {e})")


def _save_executed_depth(camera, out_dir: Path) -> None:
    """Save the executed frame's depth map (meters) next to the masks.

    Together with our_result.png (RGB) and executed_segmentation.pkl (masks) this
    gives Step new_P2 an RGB-D + mask capture -- exactly what a real sensor yields.
    new_P2 back-projects each object's masked depth with the scene's standard
    camera calibration (current_intrinsics.yaml / current_extrinsics.yaml, same as
    every other perception step) to recover the executed layout; it must NOT read
    ground-truth sim poses. SAPIEN's Position target is camera-space; linear
    depth = -z. Best-effort. (A constant camera z-offset is a pure translation, so
    relative footprints / alignments are unaffected by which extrinsics are used.)
    """
    try:
        pos = np.asarray(camera.get_picture("Position"))  # HxWx4, camera space
        depth = (-pos[..., 2]).astype(np.float32)  # meters, forward is -z
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "executed_depth.npy", depth)
        print(f"[teleport] executed depth -> {out_dir / 'executed_depth.npy'}")
    except Exception as e:  # noqa: BLE001 -- debug aid, never fatal
        print(f"[teleport] executed depth skipped ({type(e).__name__}: {e})")


def _save_dataset_camera_frame(
    ts, scene_dir: Path, out_path: Path, table_height: float, state=None, seg_out_path: Path | None = None
) -> None:
    import imageio.v2 as imageio
    import sapien.core as sapien

    intr_path = scene_dir / "current_intrinsics.yaml"
    ext_path = scene_dir / "current_extrinsics.yaml"
    if not intr_path.is_file():
        raise FileNotFoundError(intr_path)
    if not ext_path.is_file():
        raise FileNotFoundError(ext_path)

    intr = yaml.safe_load(intr_path.read_text(encoding="utf-8"))
    ext = yaml.safe_load(ext_path.read_text(encoding="utf-8"))
    width, height = int(intr["width"]), int(intr["height"])
    fovy = 2.0 * math.atan(0.5 * height / float(intr["fy"]))
    # Unique name per call: this may run twice (placement + refine snapshot).
    camera = ts.scene.add_camera(
        name=f"dataset_result_cam_{Path(out_path).stem}",
        width=width,
        height=height,
        fovy=float(fovy),
        near=0.05,
        far=100,
    )
    camera.set_focal_lengths(float(intr["fx"]), float(intr["fy"]))
    camera.set_principal_point(float(intr["cx"]), float(intr["cy"]))
    if hasattr(camera, "set_skew"):
        camera.set_skew(0.0)

    T_sim_from_cam = np.asarray(ext["T_world_from_cam"], dtype=np.float64).reshape(4, 4)
    T_sim_from_cam = T_sim_from_cam.copy()
    T_sim_from_cam[2, 3] += float(table_height)
    camera.entity.set_pose(sapien.Pose(T_sim_from_cam))

    ts.scene.update_render()
    camera.take_picture()
    rgba = camera.get_picture("Color")
    rgb = np.clip(rgba[..., :3] * 255, 0, 255).astype(np.uint8)
    imageio.imwrite(str(out_path), rgb)
    print(f"[teleport] dataset camera frame -> {out_path}")
    if state is not None and seg_out_path is not None:
        _save_executed_segmentation(camera, state, Path(seg_out_path))
        _save_executed_depth(camera, Path(seg_out_path).parent)


def _load_scene_module():
    from organize_it.sim import scene

    return scene


def _pose7_to_mat(pose7) -> np.ndarray:
    """[x,y,z, qw,qx,qy,qz] -> 4x4 (sapien wxyz quaternion convention)."""
    import sapien.core as sapien

    p = np.asarray(pose7, dtype=np.float64)
    return sapien.Pose(p[:3], p[3:7]).to_transformation_matrix()


def _shift_to_sim(mat_table: np.ndarray, table_height: float, lift: float = 0.0) -> np.ndarray:
    """table-centered (top z=0) 4x4 -> SAPIEN-world 4x4 (z += table_height + lift)."""
    m = np.asarray(mat_table, dtype=np.float64).copy()
    m[2, 3] += table_height + lift
    return m


def _snap_small_tilt_to_upright(
    target_table_pose: np.ndarray,
    reference_table_pose: np.ndarray,
    max_tilt_deg: float = TILT_SNAP_DEG,
) -> tuple[np.ndarray, bool, float]:
    target = np.asarray(target_table_pose, dtype=np.float64).reshape(4, 4).copy()
    ref = np.asarray(reference_table_pose, dtype=np.float64).reshape(4, 4)
    R = target[:3, :3]
    R_ref = ref[:3, :3]

    up_axis = int(np.argmax(np.abs(R_ref[2, :])))
    up_sign = 1.0 if R_ref[2, up_axis] >= 0.0 else -1.0
    desired_up = np.array([0.0, 0.0, up_sign], dtype=np.float64)
    actual_up = R[:, up_axis]
    actual_up = actual_up / max(float(np.linalg.norm(actual_up)), 1e-9)
    tilt_deg = float(np.degrees(np.arccos(np.clip(float(actual_up @ desired_up), -1.0, 1.0))))
    if tilt_deg >= max_tilt_deg:
        return target, False, tilt_deg

    heading_axes = [i for i in range(3) if i != up_axis]
    heading_axis = max(heading_axes, key=lambda i: float(np.linalg.norm(R[:2, i])))
    heading = R[:, heading_axis]
    heading = heading - desired_up * float(heading @ desired_up)
    norm = float(np.linalg.norm(heading))
    if norm < 1e-9:
        heading = R_ref[:, heading_axis]
        heading = heading - desired_up * float(heading @ desired_up)
        norm = float(np.linalg.norm(heading))
    if norm < 1e-9:
        heading = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(heading @ desired_up)) > 0.9:
            heading = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        heading = heading - desired_up * float(heading @ desired_up)
        norm = float(np.linalg.norm(heading))
    heading = heading / norm

    cols: list[Optional[np.ndarray]] = [None, None, None]
    cols[up_axis] = desired_up
    cols[heading_axis] = heading
    missing_axis = next(i for i, col in enumerate(cols) if col is None)
    if missing_axis == 0:
        cols[0] = np.cross(cols[1], cols[2])
    elif missing_axis == 1:
        cols[1] = np.cross(cols[2], cols[0])
    else:
        cols[2] = np.cross(cols[0], cols[1])
    target[:3, :3] = np.column_stack(cols)
    return target, tilt_deg > 1e-3, tilt_deg


def _match_pkl_to_scene(ta, scene_objs: list, scene_dir: Path) -> dict[str, str]:
    """Join the reconstructed objects to SAPIEN entities by GT instance ID."""
    instances = json.loads((scene_dir / "extract_meta.json").read_text())["segmentation"]["instances"]
    by_id = {item["item_id"]: item for item in scene_objs}
    entities = {}
    for key, obj in ta.objects.items():
        ids = [
            entry["payload"]["instance_id"]
            for entry in obj.meta_data
            if entry["source"] == "streamline_v2_gt_segmentation"
        ]
        if len(ids) != 1:
            raise ValueError(f"{key} requires one GT instance, got {ids}")
        instance = instances[str(ids[0])]
        item = by_id[instance["item_id"]]
        if item["asset_id"] != instance["asset_id"]:
            raise ValueError(f"GT asset mismatch for {key}")
        name = item["name"]
        if name in entities:
            raise ValueError(f"Duplicate GT entity {name}")
        entities[name] = key
    if len(entities) != len(scene_objs):
        raise ValueError("GT instances do not match scene.json")
    return entities


class VideoRecorder:
    """Writes an H.264 (libx264, yuv420p) mp4 via imageio-ffmpeg. cv2's
    VideoWriter is avoided here because this OpenCV build has no libx264 (its
    'avc1' falls back to a missing hardware encoder), producing files VSCode /
    browsers can't play. yuv420p + libx264 is the broadly-compatible combo."""

    def __init__(self, ts, camera, path: Path):
        import imageio.v2 as imageio

        self._imageio = imageio
        self.ts = ts
        self.camera = camera
        self.path = Path(path)
        # Multi-output: the same rendered frame can be teed to several mp4s, each
        # closed independently. Used to emit teleport.mp4 (placement only) as the
        # prefix of teleport_and_refine.mp4 (placement + Step-P1 fix) from one sim.
        self._writers: dict[Path, object] = {}
        self._active: list[Path] = [self.path]

    def _frame(self) -> np.ndarray:
        self.ts.scene.update_render()
        self.camera.take_picture()
        rgba = self.camera.get_picture("Color")  # HxWx4 float [0,1], RGB
        return np.clip(rgba[..., :3] * 255, 0, 255).astype(np.uint8)

    def add_output(self, path: Path) -> None:
        """Start also writing captured frames to ``path`` (from the next capture)."""
        path = Path(path)
        if path not in self._active:
            self._active.append(path)

    def stop_output(self, path: Path) -> None:
        """Finalize and stop writing to ``path`` while other outputs continue."""
        path = Path(path)
        if path in self._active:
            self._active.remove(path)
        writer = self._writers.pop(path, None)
        if writer is not None:
            writer.close()

    def capture(self):
        rgb = self._frame()
        for path in self._active:
            if path not in self._writers:
                self._writers[path] = self._imageio.get_writer(
                    str(path),
                    fps=VIDEO_FPS,
                    codec="libx264",
                    macro_block_size=1,
                    ffmpeg_params=["-pix_fmt", "yuv420p"],
                )
            self._writers[path].append_data(rgb)

    def close(self):
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        self._active.clear()


def _dynamic_component(entity):
    import sapien.physx as physx

    return entity.find_component_by_type(physx.PhysxRigidDynamicComponent)


def _settle(ts, recorder: VideoRecorder, max_steps: int, watch=None) -> int:
    """Step physics up to `max_steps`, recording every RECORD_EVERY steps. If
    `watch` (a SceneObject) is given, stop early once it has come to rest -- this
    is what keeps each move to roughly the real fall+settle time instead of a
    fixed multi-second hold. Returns the number of steps taken."""
    comp = _dynamic_component(watch.entity) if watch is not None else None
    for i in range(max_steps):
        ts.scene.step()
        if i % RECORD_EVERY == 0:
            recorder.capture()
        if comp is not None and i >= SETTLE_MIN_STEPS:
            lin = float(np.linalg.norm(comp.get_linear_velocity()))
            ang = float(np.linalg.norm(comp.get_angular_velocity()))
            if lin < SETTLE_LIN_EPS and ang < SETTLE_ANG_EPS:
                recorder.capture()  # one last frame at the resting pose
                return i + 1
    return max_steps


# ===========================================================================
# main entry
# ===========================================================================
def run(scene_dir: Path, *, plan_override, result_image_path: Path, refine_fn) -> Path:
    """Execute a planned layout in SAPIEN and verify the recorded object motions."""
    transform_field = "v2_real_pt_transform"
    out_path = scene_dir / DEFAULT_OUT_NAME
    headless = True
    import sapien.core as sapien

    scene_dir = Path(scene_dir)
    tidy_scene_mod = _load_scene_module()

    scene_json = json.loads((scene_dir / "scene.json").read_text())
    with open(scene_dir / "ta_real_scene.pkl", "rb") as f:
        ta = pickle.load(f)

    tbl = scene_json["table"]
    # Use the scene's own table/wall textures. random_background MUST stay off,
    # otherwise robotwin_create_table_and_wall ignores table_texture_id and
    # picks a random material (that's why the wood table rendered as marble).
    ts = tidy_scene_mod.create_scene(
        headless=headless,
        table_length=tbl["length"],
        table_width=tbl["width"],
        table_height=scene_json["generation"]["table_height_m"],
        table_thickness=tbl["thickness"],
        table_texture_id=tbl.get("texture"),
        wall_texture_id=scene_json["generation"].get("wall_texture"),
        random_background=False,
    )
    table_height = float(ts.table["height"])
    camera = tidy_scene_mod.add_camera(ts)
    recorder = VideoRecorder(ts, camera, out_path)
    # When a refine pass may follow, tee the placement frames into the combined
    # placement+refine clip too, so teleport.mp4 is exactly its prefix.
    if refine_fn is not None:
        recorder.add_output(scene_dir / "teleport_and_refine.mp4")

    scene_objs = scene_json["objects"]
    name_to_pkl = _match_pkl_to_scene(ta, scene_objs, scene_dir)

    # ----- spawn every REAL asset at its scene.json pose -------------------
    state: dict = {}
    for so in scene_objs:
        name = so["name"]
        pkl_key = name_to_pkl[name]
        ob = ta.objects[pkl_key]
        rpt = getattr(ob, transform_field, None)
        if rpt is None:
            raise ValueError(f"Missing target transform for {name}")
        rpt = np.asarray(rpt, dtype=np.float64)

        asset = tidy_scene_mod.LIBRARY[so["asset_id"]]
        scene_id = f"{name}#{len(state)}"
        obj = tidy_scene_mod.spawn(ts.scene, asset, scene_id)

        P_cur_table = _pose7_to_mat(so["pose7_table"])
        P_goal_table = rpt @ P_cur_table
        P_goal_table, snapped_tilt, tilt_deg = _snap_small_tilt_to_upright(P_goal_table, P_cur_table)
        if snapped_tilt:
            print(f"[tilt-snap] {name}: goal tilt {tilt_deg:.1f} deg -> upright")
        obj.entity.set_pose(sapien.Pose(_shift_to_sim(P_cur_table, table_height)))

        state[name] = {
            "obj": obj,
            "pkl_key": pkl_key,
            "asset_id": so.get("asset_id"),
            "label": so.get("label"),
            "cur_table_pose": P_cur_table.copy(),  # tracked asset pose (table frame)
            "goal_table_pose": P_goal_table.copy(),
            "goal_sim": _shift_to_sim(P_goal_table, table_height, lift=LIFT_Z),
        }
        print(f"[spawn] {name} ({so['asset_id']}) at xy=({P_cur_table[0, 3]:.3f},{P_cur_table[1, 3]:.3f})")

    if not state:
        recorder.close()
        raise ValueError("No objects matched the simulator scene")

    _settle(ts, recorder, HOLD_STEPS)  # brief hold on the loaded scene, recording from frame 0

    xmin, xmax, ymin, ymax = table_bounds(scene_dir)
    step_rec = StepRecorder(
        ts,
        scene_dir / STEPS_DIRNAME,
        scene_id=scene_dir.name,
        frame={
            "name": "sapien_sim_world",
            "table_height": float(table_height),
            "table_bounds_xyxy": [float(xmin), float(xmax), float(ymin), float(ymax)],
        },
    )
    for obj_name, st in state.items():
        asset = st["obj"].asset
        step_rec.register(
            st["pkl_key"],
            name=obj_name,
            label=st["label"],
            asset_id=st["asset_id"],
            scale=asset.scale,
            collision_mesh=asset.collision_mesh,
            visual_mesh=asset.visual_mesh,
            entity=st["obj"].entity,
        )
    step_rec.record_init()

    pkl_to_name = {st["pkl_key"]: name for name, st in state.items()}
    in_holder_by_pkl = _load_in_holder_relations(scene_dir)
    missing_in_holder_ids = sorted(
        {obj_id for pair in in_holder_by_pkl.items() for obj_id in pair} - set(pkl_to_name)
    )
    if missing_in_holder_ids:
        raise KeyError(f"in_holder objects missing from teleport scene: {missing_in_holder_ids}")
    in_holder_by_name = {
        pkl_to_name[obj_id]: pkl_to_name[holder_id] for obj_id, holder_id in in_holder_by_pkl.items()
    }
    arrived_goal: set[str] = set()
    # Downgrade: objects whose action was infeasible at execution time (the placement
    # penetrated and no lift/lower resolved it) are LEFT IN PLACE and skipped rather
    # than aborting the whole video. The solver reasons on the estimated geometry
    # (real-PT cloud + RecGen mesh); when the real (simulated) asset disagrees, we
    # still want a best-effort teleport out for comparison. Recorded for transparency.
    skipped_goal: set[str] = set()

    def _zero_velocity(name: str) -> None:
        comp = _dynamic_component(state[name]["obj"].entity)
        if comp is not None:
            comp.set_linear_velocity([0.0, 0.0, 0.0])
            comp.set_angular_velocity([0.0, 0.0, 0.0])

    def _snapshot_physics() -> dict[str, tuple[sapien.Pose, np.ndarray, np.ndarray]]:
        snap = {}
        for obj_name, st in state.items():
            entity = st["obj"].entity
            pose = entity.get_pose()
            comp = _dynamic_component(entity)
            lin = np.zeros(3, dtype=np.float64)
            ang = np.zeros(3, dtype=np.float64)
            if comp is not None:
                lin = np.asarray(comp.get_linear_velocity(), dtype=np.float64).reshape(3)
                ang = np.asarray(comp.get_angular_velocity(), dtype=np.float64).reshape(3)
            snap[obj_name] = (sapien.Pose(np.asarray(pose.p).copy(), np.asarray(pose.q).copy()), lin, ang)
        return snap

    def _restore_physics(snap: dict[str, tuple[sapien.Pose, np.ndarray, np.ndarray]]) -> None:
        for obj_name, (pose, lin, ang) in snap.items():
            entity = state[obj_name]["obj"].entity
            entity.set_pose(pose)
            comp = _dynamic_component(entity)
            if comp is not None:
                comp.set_linear_velocity(lin)
                comp.set_angular_velocity(ang)

    def _penetration_partners(name: str) -> dict[str, float]:
        """Who this object is penetrating, and how deeply."""
        entity = state[name]["obj"].entity
        partners: dict[str, float] = {}
        for contact in ts.scene.get_contacts():
            bodies = getattr(contact, "bodies", []) or []
            entities = [getattr(body, "entity", None) for body in bodies]
            if not any(item is entity for item in entities):
                continue
            deepest = min(
                (float(getattr(point, "separation", 0.0)) for point in getattr(contact, "points", []) or []),
                default=0.0,
            )
            if deepest >= -COLLISION_PENETRATION_TOL:
                continue
            other = next((item for item in entities if item is not entity and item is not None), None)
            label = getattr(other, "name", None) or "<unknown>"
            partners[label] = min(partners.get(label, 0.0), deepest)
        return partners

    def _has_initial_penetration(name: str) -> bool:
        return bool(_penetration_partners(name))

    # --- dynamics-free penetration probe -----------------------------------
    # A release-height search must NOT perturb the scene. The old probe teleported
    # the object, zeroed+stepped physics, then restored -- but set_pose/set_velocity
    # WAKE every body, so sleeping bystanders were kept awake and (for flat coacd
    # assets) crept into a degenerate contact and launched. Instead we answer "does
    # this pose overlap anything?" purely geometrically from the collision shapes,
    # touching (and waking) no body.
    import sapien.physx as _physx

    def _entity_frame_hulls(entity) -> list:
        """Collision hulls of `entity` in the ENTITY frame (per-shape local_pose and
        scale already applied). Read once, reused across probe poses."""
        comp = _dynamic_component(entity) or entity.find_component_by_type(_physx.PhysxRigidStaticComponent)
        if comp is None:
            return []
        out = []
        for sh in comp.get_collision_shapes():
            local = sh.get_local_pose().to_transformation_matrix()
            if isinstance(sh, _physx.PhysxCollisionShapeConvexMesh):
                verts = np.asarray(sh.get_vertices(), dtype=np.float64) * np.asarray(
                    sh.get_scale(), dtype=np.float64
                )
            elif isinstance(sh, _physx.PhysxCollisionShapeBox):
                h = np.asarray(sh.half_size, dtype=np.float64)
                verts = np.array(
                    [[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])],
                    dtype=np.float64,
                )
            else:
                continue  # sphere/capsule/plane/trimesh: rare here; skip (conservative)
            out.append((local @ np.c_[verts, np.ones(len(verts))].T).T[:, :3])
        return out

    def _world_hulls(entity_frame_hulls: list, world_mat) -> list:
        """Transform entity-frame hulls to world; return (verts, aabb_min, aabb_max)."""
        Tw = np.asarray(world_mat, dtype=np.float64).reshape(4, 4)
        res = []
        for ve in entity_frame_hulls:
            vw = (Tw @ np.c_[ve, np.ones(len(ve))].T).T[:, :3]
            res.append((vw, vw.min(0), vw.max(0)))
        return res

    def _convex_hulls_overlap(a: np.ndarray, b: np.ndarray) -> bool:
        """Do conv(a), conv(b) intersect after eroding each toward its centroid by
        STATIC_PROBE_ERODE (so a resting/touching contact is not counted)? LP
        feasibility -- pure geometry, no physics."""
        from scipy.optimize import linprog

        def erode(p):
            c = p.mean(0)
            r = float(np.linalg.norm(p - c, axis=1).max())
            return c + (p - c) * (1.0 - min(0.9, STATIC_PROBE_ERODE / max(r, 1e-9)))

        a2, b2 = erode(a), erode(b)
        na, nb = len(a2), len(b2)
        a_eq = np.zeros((5, na + nb))
        a_eq[0:3, :na] = a2.T
        a_eq[0:3, na:] = -b2.T
        a_eq[3, :na] = 1.0
        a_eq[4, na:] = 1.0
        b_eq = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
        res = linprog(np.zeros(na + nb), A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
        return bool(res.success)

    def _collidable_others(exclude_entities: list) -> list:
        """(entity, world_hulls) for every collidable body except `exclude_entities`
        (matched by identity), at their CURRENT poses -- includes the table/static
        geometry. Built once per placement: bystanders never move during a search."""
        out = []
        for e in ts.scene.entities:
            if any(e is x for x in exclude_entities):
                continue
            efh = _entity_frame_hulls(e)
            if efh:
                out.append((e, _world_hulls(efh, e.get_pose().to_transformation_matrix())))
        return out

    def _static_partners(name: str, pose_sim, others: list) -> dict[str, float]:
        """Dynamics-free probe: does `name` placed at `pose_sim` overlap any body in
        `others`? Reads geometry only -- wakes/moves nothing. Returns
        {partner_entity_name: -1.0} (sentinel; presence == penetrating)."""
        mover_hulls = _world_hulls(_entity_frame_hulls(state[name]["obj"].entity), pose_sim)
        partners: dict[str, float] = {}
        for e, other_hulls in others:
            hit = False
            for va, amin, amax in mover_hulls:
                for vb, bmin, bmax in other_hulls:
                    if np.any(amax < bmin) or np.any(bmax < amin):
                        continue  # AABB reject
                    if _convex_hulls_overlap(va, vb):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                partners[e.name] = -1.0
        return partners

    def _probe_partners(name: str, pose: np.ndarray, others: list | None = None) -> dict[str, float]:
        if others is None:
            others = _collidable_others([state[name]["obj"].entity])
        return _static_partners(name, pose, others)

    def _probe_penetration(name: str, pose: np.ndarray, others: list | None = None) -> bool:
        return bool(_probe_partners(name, pose, others=others))

    def _place_with_collision_lift(name: str, pose_sim: np.ndarray) -> np.ndarray | None:
        # Others don't move during the height search -> snapshot their hulls once.
        others = _collidable_others([state[name]["obj"].entity])
        base = np.asarray(pose_sim, dtype=np.float64).reshape(4, 4)
        if _probe_penetration(name, base, others):
            threshold = None
            for step in range(1, COLLISION_LIFT_MAX_STEPS + 1):
                pose = base.copy()
                pose[2, 3] += step * COLLISION_LIFT_STEP
                if not _probe_penetration(name, pose, others):
                    threshold = pose
                    print(f"           collision-search +{step * COLLISION_LIFT_STEP * 100:.1f}cm")
                    break
            if threshold is None:
                partners = _probe_partners(name, base, others)
                print(
                    f"           [downgrade] {name}: still penetrating after "
                    f"{COLLISION_LIFT_MAX_STEPS * COLLISION_LIFT_STEP * 100:.1f}cm upward search "
                    f"(overlaps {partners}) -- infeasible, left in place"
                )
                return None
        else:
            threshold = base.copy()
            for step in range(1, COLLISION_LIFT_MAX_STEPS + 1):
                pose = base.copy()
                pose[2, 3] -= step * COLLISION_LIFT_STEP
                if _probe_penetration(name, pose, others):
                    print(f"           collision-search -{(step - 1) * COLLISION_LIFT_STEP * 100:.1f}cm")
                    break
                threshold = pose
            else:
                print(
                    f"           [downgrade] {name}: no support found within "
                    f"{COLLISION_LIFT_MAX_STEPS * COLLISION_LIFT_STEP * 100:.1f}cm downward search "
                    f"-- infeasible, left in place"
                )
                return None

        release = threshold.copy()
        release[2, 3] += POST_COLLISION_CLEARANCE
        state[name]["obj"].entity.set_pose(sapien.Pose(release))
        _zero_velocity(name)
        print(f"           post-clearance +{POST_COLLISION_CLEARANCE * 100:.1f}cm")
        return release

    # ---- rigid group move (a preserved stack carried together) --------------
    def _group_entity_names(names: list[str]) -> set:
        return {state[n]["obj"].entity.name for n in names}

    def _probe_group_partners(
        names: list[str], poses_sim: list[np.ndarray], ignore_entities: set
    ) -> dict[str, dict[str, float]]:
        """Report each group member's penetrations, at `poses_sim`, against entities
        OUTSIDE the group (intra-stack contacts, e.g. a sushi resting on its plate,
        are legitimate and ignored). Dynamics-free: reads collision geometry only,
        perturbs nothing. `ignore_entities` is accepted for signature compatibility;
        excluding the whole group from `others` already ignores intra-group contacts."""
        group_entities = [state[n]["obj"].entity for n in names]
        others = _collidable_others(group_entities)
        out: dict[str, dict[str, float]] = {}
        for n, p in zip(names, poses_sim):
            partners = {k: v for k, v in _static_partners(n, p, others).items() if k not in ignore_entities}
            if partners:
                out[n] = partners
        return out

    def _place_group_with_collision_lift(
        names: list[str], targets_sim: list[np.ndarray]
    ) -> list[np.ndarray] | None:
        """Lower the rigid group (all objects shifted by one shared z) until it
        first rests -- any group object contacting a non-group entity (including
        the table) stops the descent. Returns per-object sim poses, or None if no
        clear resting height is found (downgrade: leave the whole group in place)."""
        ignore = _group_entity_names(names)
        bases = [np.asarray(p, dtype=np.float64).reshape(4, 4) for p in targets_sim]

        def shifted(dz: float) -> list[np.ndarray]:
            out = []
            for p in bases:
                q = p.copy()
                q[2, 3] += dz
                out.append(q)
            return out

        def penetrating(dz: float) -> bool:
            return bool(_probe_group_partners(names, shifted(dz), ignore))

        if penetrating(0.0):
            threshold = None
            for step in range(1, COLLISION_LIFT_MAX_STEPS + 1):
                if not penetrating(step * COLLISION_LIFT_STEP):
                    threshold = step * COLLISION_LIFT_STEP
                    print(f"           group collision-search +{threshold * 100:.1f}cm")
                    break
            if threshold is None:
                print(
                    f"           [downgrade] group still penetrating after "
                    f"{COLLISION_LIFT_MAX_STEPS * COLLISION_LIFT_STEP * 100:.1f}cm upward search "
                    f"-- infeasible, left in place"
                )
                return None
        else:
            threshold = 0.0
            for step in range(1, COLLISION_LIFT_MAX_STEPS + 1):
                if penetrating(-step * COLLISION_LIFT_STEP):
                    print(
                        f"           group collision-search -{(step - 1) * COLLISION_LIFT_STEP * 100:.1f}cm"
                    )
                    break
                threshold = -step * COLLISION_LIFT_STEP
            else:
                print(
                    f"           [downgrade] group no support within "
                    f"{COLLISION_LIFT_MAX_STEPS * COLLISION_LIFT_STEP * 100:.1f}cm downward search "
                    f"-- infeasible, left in place"
                )
                return None

        final = shifted(threshold + POST_COLLISION_CLEARANCE)
        for n, p in zip(names, final):
            state[n]["obj"].entity.set_pose(sapien.Pose(p))
            _zero_velocity(n)
        print(f"           group post-clearance +{POST_COLLISION_CLEARANCE * 100:.1f}cm")
        return final

    def _place_in_holder(name: str, holder_name: str) -> int:
        import trimesh

        mover = state[name]["obj"]
        holder = state[holder_name]["obj"]
        aabb = dict(mover.asset.handle.record.geometry.aabb_m)
        mn = np.asarray(aabb["min"], dtype=np.float64)
        mx = np.asarray(aabb["max"], dtype=np.float64)
        base_scale = np.asarray(mover.asset.handle.record.geometry.scale, dtype=np.float64)
        scale = np.asarray(mover.asset.scale, dtype=np.float64)
        factor = float(np.mean(scale / base_scale))
        mn *= factor
        mx *= factor
        dims = np.sort(mx - mn)
        if dims[-2] <= 0 or dims[-1] / dims[-2] <= 2:
            raise ValueError(f"{name} is not long and thin enough for in_holder")

        render_body = holder.entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if render_body is None:
            raise ValueError(f"{holder_name}: missing render body")
        holder_aabb = np.asarray(render_body.compute_global_aabb_tight(), dtype=np.float64)
        target = np.array(
            [
                float(holder_aabb[:, 0].mean()),
                float(holder_aabb[:, 1].mean()),
                float(holder_aabb[1, 2]),
            ]
        )

        try:
            loaded = trimesh.load(mover.asset.visual_mesh, force="mesh", process=False)
            if isinstance(loaded, trimesh.Scene):
                meshes = [mesh for mesh in loaded.geometry.values() if len(mesh.vertices)]
                if not meshes:
                    raise ValueError("empty mesh scene")
                loaded = trimesh.util.concatenate(meshes)
            vertices = np.asarray(loaded.vertices, dtype=np.float64)
            rotation = np.asarray(mover.asset.stable_rotation, dtype=np.float64)
            stable_vertices = (rotation @ (vertices * scale).T).T
            split = float((mn[1] + mx[1]) * 0.5)

            def xz_area(points: np.ndarray) -> float:
                if len(points) == 0:
                    return 0.0
                span = points[:, [0, 2]].max(axis=0) - points[:, [0, 2]].min(axis=0)
                return float(span[0] * span[1])

            positive_area = xz_area(stable_vertices[stable_vertices[:, 1] >= split])
            negative_area = xz_area(stable_vertices[stable_vertices[:, 1] <= split])
            x_sign = 1.0 if positive_area >= negative_area else -1.0
        except Exception:
            positive_y = max(float(mx[1]), 0.0)
            negative_y = max(float(-mn[1]), 0.0)
            x_sign = 1.0 if positive_y >= negative_y else -1.0

        q = [float(np.sqrt(0.5)), float(x_sign * np.sqrt(0.5)), 0.0, 0.0]
        rot = sapien.Pose(q=q).to_transformation_matrix()[:3, :3]
        corners = np.array(
            [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])],
            dtype=np.float64,
        )
        rotated_corners = (rot @ corners.T).T
        bottom = rotated_corners[np.isclose(rotated_corners[:, 2], rotated_corners[:, 2].min())].mean(axis=0)
        mover.set_pose(sapien.Pose(target - bottom, q))

        body = _dynamic_component(mover.entity)
        if body is None:
            raise ValueError(f"{name} is not a dynamic rigid object")
        body.set_kinematic(False)
        body.set_locked_motion_axes([False] * 6)
        body.set_linear_velocity([0.0, 0.0, 0.0])
        body.set_angular_velocity([0.0, 0.0, 0.0])
        settled_steps = _settle(ts, recorder, SETTLE_MAX_STEPS, watch=mover)
        body.set_linear_velocity([0.0, 0.0, 0.0])
        body.set_angular_velocity([0.0, 0.0, 0.0])
        body.set_kinematic(True)
        actual_pose = mover.entity.get_pose().to_transformation_matrix()
        actual_pose[2, 3] -= table_height
        state[name]["cur_table_pose"] = actual_pose
        return settled_steps

    def _exec_goal(name: str, step: int) -> bool:
        """Move `name` to its goal. Returns True if it moved, False if the action was
        infeasible and the object was left in place (downgrade)."""
        holder_name = in_holder_by_name.get(name)
        if holder_name is not None:
            if holder_name not in arrived_goal:
                # Holder never reached its goal (itself skipped/infeasible) -- we cannot
                # insert into it, so leave this object in place too.
                print(
                    f"[step {step}] [downgrade] {name}: in_holder target {holder_name} "
                    f"not at goal -- infeasible, left in place"
                )
                skipped_goal.add(name)
                return False
            print(f"[step {step}] insert {name} into {holder_name}")
            n = _place_in_holder(name, holder_name)
            arrived_goal.add(name)
            print(f"           settled in {n} steps")
            return True
        g = state[name]["goal_sim"]
        print(
            f"[step {step}] move {name} -> goal ({g[0, 3]:.3f},{g[1, 3]:.3f}) + {LIFT_Z * 100:.0f}cm, release"
        )
        if _place_with_collision_lift(name, g) is None:
            skipped_goal.add(name)
            return False
        state[name]["cur_table_pose"] = state[name]["goal_table_pose"].copy()
        n = _settle(ts, recorder, SETTLE_MAX_STEPS, watch=state[name]["obj"])
        arrived_goal.add(name)
        print(f"           settled in {n} steps")
        return True

    def _exec_buffer(name: str, planner_delta: np.ndarray, step: int) -> bool:
        """Move `name` to a buffer pose. Returns True if it moved, False if the action
        was infeasible and the object was left in place (downgrade)."""
        P = np.asarray(planner_delta, dtype=np.float64).reshape(4, 4) @ state[name]["cur_table_pose"]
        P, snapped_tilt, tilt_deg = _snap_small_tilt_to_upright(P, state[name]["cur_table_pose"])
        if snapped_tilt:
            print(f"[tilt-snap] {name}: buffer tilt {tilt_deg:.1f} deg -> upright")
        print(f"[step {step}] buffer {name} -> ({P[0, 3]:.3f},{P[1, 3]:.3f}) + {LIFT_Z * 100:.0f}cm, release")
        if _place_with_collision_lift(name, _shift_to_sim(P, table_height, lift=LIFT_Z)) is None:
            skipped_goal.add(name)
            return False
        state[name]["cur_table_pose"] = P
        n = _settle(ts, recorder, SETTLE_MAX_STEPS, watch=state[name]["obj"])
        print(f"           (buffer) settled in {n} steps")
        return True

    def _exec_group(s: dict, step: int) -> tuple[bool, list[str]]:
        """Rigidly carry a preserved stack (base + members) to the base's goal (or
        a buffer) in one move, then let the inner steps rearrange the members on
        top. Returns (moved, names) -- names is the group order used for recording.

        The base is landed at its own executor goal (real_pt), and the members ride
        the SAME rigid delta so their relative arrangement on the base is preserved;
        each member later travels from this carried pose to its own goal via an
        ordinary inner ``goal`` step."""
        base_name = pkl_to_name.get(str(s["obj_id"]))
        member_names = [pkl_to_name.get(str(m)) for m in s.get("members", [])]
        names = [n for n in ([base_name] + member_names) if n is not None and n in state]
        if base_name is None or base_name not in state or not names:
            print(f"[step {step}] [skip] group base {s['obj_id']} not spawnable")
            return False, []

        sub_kind = s.get("sub_kind", "goal")
        if sub_kind == "goal":
            # Land the base exactly at its executor goal; carry the group by that delta.
            delta = state[base_name]["goal_table_pose"] @ np.linalg.inv(state[base_name]["cur_table_pose"])
        else:
            # Buffer detour only exists in planner frame -> use the planner delta.
            delta = np.asarray(s["group_delta"], dtype=np.float64).reshape(4, 4)

        targets_table = {n: delta @ state[n]["cur_table_pose"] for n in names}
        targets_sim = [_shift_to_sim(targets_table[n], table_height, lift=LIFT_Z) for n in names]
        print(
            f"[step {step}] group[{sub_kind}] {base_name} + {len(names) - 1} member(s) "
            f"-> ({targets_table[base_name][0, 3]:.3f},{targets_table[base_name][1, 3]:.3f}), release"
        )

        final = _place_group_with_collision_lift(names, targets_sim)
        if final is None:
            skipped_goal.update(names)
            return False, []
        for n in names:
            state[n]["cur_table_pose"] = targets_table[n]
        n_settle = _settle(ts, recorder, SETTLE_MAX_STEPS, watch=state[base_name]["obj"])
        if sub_kind == "goal":
            arrived_goal.add(base_name)  # base is home; members reach goal in inner steps
        print(f"           group settled in {n_settle} steps")
        return True, names

    if not plan_override:
        raise ValueError("Teleport plan is empty")
    prev_plan_pose = {
        st["pkl_key"]: np.asarray(ta.objects[st["pkl_key"]].any6d_original_pose, dtype=np.float64)
        .reshape(4, 4)
        .copy()
        for st in state.values()
    }
    step = 0
    skipped = []
    for index, s in enumerate(plan_override):
        progress.update(moving=index, skipped=skipped)
        key = s.get("obj_id")
        if s.get("kind") == "group":
            step += 1
            moved, _gnames = _exec_group(s, step)
            if moved:
                step_rec.record_group_step(key, s.get("members", []), sub_kind=s.get("sub_kind", "goal"))
            else:
                skipped.append(index)
            # Advance the planner-frame bookkeeping for the base and every member
            # by the shared delta, so a later inner buffer for a member computes
            # its incremental delta from the correct carried pose.
            gdelta = np.asarray(s["group_delta"], dtype=np.float64).reshape(4, 4)
            for k in [key] + list(s.get("members", [])):
                if k in prev_plan_pose:
                    prev_plan_pose[k] = gdelta @ prev_plan_pose[k]
            continue
        name = pkl_to_name.get(key)
        if name is None or "target_world_pose" not in s:
            skipped.append(index)
            continue
        target_pose = np.asarray(s["target_world_pose"], dtype=np.float64).reshape(4, 4)
        step += 1
        if s.get("kind") == "buffer":
            planner_delta = target_pose @ np.linalg.inv(prev_plan_pose[key])
            moved = _exec_buffer(name, planner_delta, step)
            if moved:
                step_rec.record_step("buffer", key)
        else:
            moved = _exec_goal(name, step)
            if moved:
                step_rec.record_step("goal", key, in_holder=in_holder_by_name.get(name))
        if not moved:
            skipped.append(index)
        prev_plan_pose[key] = target_pose.copy()
    progress.update(moving=len(plan_override), skipped=skipped, stage="Rendering video")
    moved_n = len(arrived_goal)
    _settle(ts, recorder, HOLD_STEPS)  # settle the placement
    step_rec.record_final()

    # ----- placement (P1) snapshot ---------------------------------------------
    # Finalize teleport.mp4 (placement clip) and capture the RGB-D + per-object
    # masks of the placed scene.
    seg_out_path = scene_dir / "debug_p1" / "executed_segmentation.pkl"
    recorder.stop_output(out_path)
    if result_image_path is not None:
        _save_dataset_camera_frame(
            ts,
            scene_dir,
            Path(result_image_path),
            table_height,
            state=state,
            seg_out_path=seg_out_path,
        )

    # ----- Step P1 fix / refine (best-effort, same simulation) -----------------
    # ``refine_fn(scene_dir)`` re-perceives the placement (via the capture just
    # saved) and returns ``{pkl_key: [dx, dy, dyaw_deg]}`` alignment corrections for
    # the flagged objects: an XY nudge (line alignment) and/or an in-place yaw
    # (align_axis). Re-placing them continues into teleport_and_refine.mp4, so one run
    # yields both the placement clip and the placement+fix clip.
    refine_video = scene_dir / "teleport_and_refine.mp4"
    refine_image = scene_dir / "our_result_after_fix.png"
    progress.update(stage="Refining placement", ready="video")
    nudges = refine_fn(scene_dir)
    if nudges:
        for pkl_key, nudge in nudges.items():
            name = pkl_to_name.get(str(pkl_key))
            if name is None or name not in state:
                continue
            dx, dy = float(nudge[0]), float(nudge[1])
            dyaw_deg = float(nudge[2]) if len(nudge) > 2 else 0.0
            # Refine from the object's CURRENT, already-stable pose: rotate it in place
            # about world +z and apply the xy nudge, lift REFINE_DROP_LIFT and drop. No
            # collision-lift search and no goal-pose replay -- the object is already at a
            # valid rest spot and the correction was gated collision-free (perceived).
            entity = state[name]["obj"].entity
            corrected = np.asarray(entity.get_pose().to_transformation_matrix(), dtype=np.float64)
            if dyaw_deg != 0.0:
                th = math.radians(dyaw_deg)
                c, s = math.cos(th), math.sin(th)
                rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                corrected[:3, :3] = rz @ corrected[:3, :3]  # rotate in place about +z
            corrected[0, 3] += dx
            corrected[1, 3] += dy
            corrected[2, 3] += REFINE_DROP_LIFT  # small lift -> gentle drop to rest
            step += 1
            print(
                f"[fix {step}] refine {name} in place by ({dx * 100:+.1f},{dy * 100:+.1f})cm "
                f"yaw {dyaw_deg:+.1f}deg (+{REFINE_DROP_LIFT * 100:.1f}cm drop)"
            )
            entity.set_pose(sapien.Pose(corrected))
            _zero_velocity(name)
            n = _settle(ts, recorder, SETTLE_MAX_STEPS, watch=state[name]["obj"])
            print(f"           settled in {n} steps")
        _settle(ts, recorder, HOLD_STEPS)  # settle the fix
        recorder.stop_output(refine_video)
        if result_image_path is not None:
            _save_dataset_camera_frame(
                ts,
                scene_dir,
                refine_image,
                table_height,
                state=state,
                seg_out_path=seg_out_path,
            )
        print(f"[fix] refine video -> {refine_video}")
    elif refine_fn is not None:
        # Nothing to fix -- drop the (identical) refine outputs.
        recorder.stop_output(refine_video)
        refine_video.unlink(missing_ok=True)

    recorder.close()
    if skipped_goal:
        print(f"[downgrade] {len(skipped_goal)} object(s) left in place (infeasible): {sorted(skipped_goal)}")
    print(f"[done] placed {moved_n}/{len(state)} objects. video -> {out_path}")
    progress.update(stage="Verifying moves")
    _self_verify_steps(scene_dir)
    return out_path


def _self_verify_steps(scene_dir: Path) -> None:
    from .verification import verify_scene, _write_outputs

    report = verify_scene(scene_dir)
    _write_outputs(scene_dir, report, write_marker=True)
    if not report["ok"]:
        raise RuntimeError(f"Teleport verification failed: {scene_dir / 'teleport_verification.json'}")
