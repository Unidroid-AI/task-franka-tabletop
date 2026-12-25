# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environment configuration for the tabletop benchmark."""

from __future__ import annotations

from pathlib import Path

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.cloner import CloneCfg, InclusionSet, UsdReplicateContext
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .core.clips import TILE_HW, video_directory
from .core.contact import SURFACE_PRIM, contact_partners, pair_sensor_name
from .core.newton import newton_mjwarp_cfg
from .core.observation_spec import (
    OBSERVATION_CAMERAS,
    render_hw,
    requested_cameras,
    requested_image_hw,
    unused_cameras,
)
from .core.observations import camera_rgb, eef_pose, gripper_pos, joint_pos
from .core.profile import DEFAULT, ENGINE, PhysicsProfile, read_profile
from .core.robot import ARM_JOINTS, FINGER_JOINT, contact_props, franka_2f85
from .core.sensors import (
    exterior_left_camera,
    exterior_right_camera,
    finger_contact,
    front_camera,
    pair_contact,
    wrist_camera,
)
from .core.terminations import task_success
from .geometry import SURFACE_SLOT
from .paths import packaged_asset
from .scenes.bundle import (
    read_stage,
    resolve_background,
    resolve_bundle_path,
    resolve_surface,
    xyzw_from_wxyz,
)
from .scenes.composer import scene_spec
from .scenes.layout import read_scene
from .scenes.mixed import SURFACE_ENTITY, MixedPlan, ObjectVariant, plan_mixed
from .success import SUCCESS_RULES

# The brain is commanded at this rate whatever physics rate the benchmark declares.
CONTROL_HZ = 15


@configclass
class TabletopSceneCfg(InteractiveSceneCfg):
    """Robot, table, and cameras. Object bodies are added from the scene file."""

    robot = franka_2f85()
    # Mount under the arm. The benchmark replaces the mesh and the pose.
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/table_fixture",
        spawn=sim_utils.UsdFileCfg(usd_path="assets/fixtures/franka_table.usd", make_uninstanceable=True),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(-0.087, 0.0, 0.0),
            # 180 degrees about +Z. The benchmark stores that turn as wxyz.
            rot=(0.0, 0.0, 1.0, 0.0),
        ),
    )
    # Work surface the objects rest on. The benchmark chooses which table mesh.
    # Those payloads are dynamic rigid bodies. Hold the surface kinematic so the collider
    # stays on the visual top and placed objects do not fall through it.
    surface = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + SURFACE_PRIM,
        spawn=sim_utils.UsdFileCfg(
            usd_path="assets/fixtures/pending.usd",
            make_uninstanceable=True,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            activate_contact_sensors=True,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    cam_exterior_left = exterior_left_camera()
    cam_exterior_right = exterior_right_camera()
    cam_wrist = wrist_camera()
    cam_front = front_camera()
    gripper_left = finger_contact("left_inner_finger")
    gripper_right = finger_contact("right_inner_finger")
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(usd_path=packaged_asset("fixtures", "ground_plane.usda"), visible=False),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.697)),
    )
    light = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/sphere",
        spawn=sim_utils.SphereLightCfg(intensity=5000.0),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, -0.6, 0.7)),
    )
    background = AssetBaseCfg(
        prim_path="/World/background",
        spawn=sim_utils.DomeLightCfg(
            texture_file="assets/backgrounds/home_office.exr",
            intensity=500.0,
            visible_in_primary_ray=True,
            texture_format="latlong",
        ),
    )


@configclass
class ActionsCfg:
    """8-D absolute joint targets [rad]: seven arm joints and the finger joint."""

    arm = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[*ARM_JOINTS, FINGER_JOINT], scale=1.0, use_default_offset=False
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=joint_pos)
        gripper_pos = ObsTerm(func=gripper_pos)
        eef_pose = ObsTerm(func=eef_pose)
        cam_exterior_left = ObsTerm(func=camera_rgb, params={"sensor_name": "cam_exterior_left"})
        cam_exterior_right = ObsTerm(func=camera_rgb, params={"sensor_name": "cam_exterior_right"})
        cam_wrist = ObsTerm(func=camera_rgb, params={"sensor_name": "cam_wrist"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """No training reward. Episode success is scored by the evaluator."""


@configclass
class TerminationsCfg:
    """Success held for 0.5 s ends the episode. The time limit is the only failure."""

    success = DoneTerm(func=task_success)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class TabletopBenchmarkEnvCfg(ManagerBasedRLEnvCfg):
    """Benchmark environment. Use :func:`build_cfg` to fill a phase job."""

    scene: TabletopSceneCfg = TabletopSceneCfg(num_envs=1, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    task_id: str = "place_in_container"
    scene_id: str = "kitchen_counter-0"
    variant: str = "nominal"
    composer: str = "kitchen_counter"
    pose_jitter_m: float = 0.0
    env_id: str | None = None
    bundle_path: str = ""
    object_slots: tuple[str, ...] = ()
    mixed_scenes: tuple[tuple[str, str], ...] = ()
    """(task, scene) of each env."""
    mixed_plan: object | None = None
    """:class:`~franka_tabletop.scenes.mixed.MixedPlan` of the stage. :func:`build_cfg` fills it."""
    physics_profile: PhysicsProfile = DEFAULT
    run_info: dict = {}
    """Physics profile and success rules, which an evaluator writes next to a score."""
    exact_repeats: bool = False
    """Whether an evaluator may ask Newton for exact repeats. With this many objects per env the solver would have to
    sort millions of entries per iteration: a test was stopped after 7 times the normal run time. Scores have a
    measured tolerance instead."""
    pair_partners: dict | None = None
    """Per object entity, the bodies whose contact force on it the success reads. :func:`build_cfg` fills it."""
    observation_cameras: tuple[str, ...] = OBSERVATION_CAMERAS
    """Cameras sent to the brain. :func:`build_cfg` narrows this to what the brain declares."""
    observation_image_hw: tuple[int, int] | None = None
    """Image size [pixels] sent to the brain as (height, width). ``None`` keeps the rendered size."""
    observation_frames: int = 2
    """Frames the renderer spends on each observation. See :func:`~.core.observations.render_cameras`."""

    def __post_init__(self) -> None:
        # 120 Hz physics, command every 8 steps: 15 Hz. One step is 1/15 s.
        self.episode_length_s = 40.0
        apply_physics(self, DEFAULT)


def set_physics_rate(cfg: TabletopBenchmarkEnvCfg, rate_hz: int) -> None:
    """Step physics at ``rate_hz`` [Hz] and keep the brain at :data:`CONTROL_HZ`.

    Raises:
        ValueError: ``rate_hz`` is not a positive multiple of the control rate.
    """
    if rate_hz < CONTROL_HZ or rate_hz % CONTROL_HZ:
        raise ValueError(f"physics rate_hz must be a multiple of {CONTROL_HZ}, got {rate_hz}")
    cfg.decimation = rate_hz // CONTROL_HZ
    cfg.sim.dt = 1.0 / rate_hz
    cfg.sim.render_interval = cfg.decimation


def apply_physics(cfg: TabletopBenchmarkEnvCfg, profile: PhysicsProfile) -> None:
    """Newton physics and the robot that goes with it."""
    set_physics_rate(cfg, profile.rate_hz)
    cfg.sim.physics = newton_mjwarp_cfg(profile)
    cfg.scene.robot = franka_2f85(profile)
    cfg.physics_profile = profile
    cfg.run_info = {"physics": ENGINE, "physics_profile": profile.digest, "success_rules": SUCCESS_RULES, "exact_repeats": False}


def stage_profile(stage: dict) -> PhysicsProfile:
    """Physics of a benchmark, from the ``physics`` block of its ``assets/stage.json``.

    Raises:
        ValueError: The benchmark was made for PhysX. Its scenes were settled there and its scores belong to it.
    """
    block = stage.get("physics") or {}
    if "engine" not in block:
        raise ValueError(
            f"this benchmark was made for PhysX. This version of the task simulates with {ENGINE} and needs a benchmark"
            f" whose assets/stage.json names it as physics.engine"
        )
    return read_profile(block)


def _choice(payload: dict, key: str) -> str | None:
    """Scene override for a stage list. Absent means the stage default."""
    value = payload.get(key)
    return value if isinstance(value, str) else None


def _bundle_file(bundle: Path, relative: str) -> str:
    """Absolute path of one file inside a downloaded benchmark."""
    path = bundle / relative
    if not path.is_file():
        raise FileNotFoundError(f"benchmark is missing {relative} under {bundle}")
    return str(path)


def _apply_benchmark_assets(cfg: TabletopBenchmarkEnvCfg) -> None:
    """Point the office, table, and objects at whatever the benchmark declares."""
    if not cfg.bundle_path:
        return
    bundle = Path(cfg.bundle_path)
    stage = read_stage(bundle)
    payloads = [_scene_payload(bundle, *pair) for pair in cfg.mixed_scenes]
    apply_physics(cfg, stage_profile(stage))
    background = resolve_background(stage, _choice(payloads[0], "background"))
    cfg.scene.background.spawn = cfg.scene.background.spawn.replace(
        texture_file=_bundle_file(bundle, background["texture"]),
        intensity=float(background.get("intensity", 500.0)),
        visible_in_primary_ray=bool(background.get("visible_in_primary_ray", True)),
        texture_format=str(background.get("texture_format", "latlong")),
    )
    fixture = stage["fixture"]
    cfg.scene.table.spawn = cfg.scene.table.spawn.replace(usd_path=_bundle_file(bundle, fixture["usd"]))
    cfg.scene.table.init_state = cfg.scene.table.init_state.replace(
        pos=tuple(fixture.get("pos", (0.0, 0.0, 0.0))),
        rot=xyzw_from_wxyz(tuple(fixture.get("rot", (1.0, 0.0, 0.0, 0.0)))),
    )
    if "light" in stage:
        light = stage["light"]
        cfg.scene.light.spawn = cfg.scene.light.spawn.replace(intensity=float(light["intensity"]))
        cfg.scene.light.init_state = cfg.scene.light.init_state.replace(pos=tuple(light["pos"]))
    if "ground" in stage:
        ground = stage["ground"]
        cfg.scene.plane.spawn = cfg.scene.plane.spawn.replace(visible=bool(ground.get("visible", False)))
        cfg.scene.plane.init_state = cfg.scene.plane.init_state.replace(pos=tuple(ground["pos"]))
    plan = mount_stage(cfg.scene, bundle, stage, payloads, cfg.physics_profile)
    cfg.object_slots = plan.entities
    cfg.mixed_plan = plan
    envs = [
        (scene_spec(task, item), _anchors(item), plan.slot_entities[env])
        for env, ((task, _scene), item) in enumerate(zip(cfg.mixed_scenes, payloads))
    ]
    _mount_pair_sensors(cfg, envs)


def _scene_payload(bundle: Path, task_id: str, scene_id: str) -> dict:
    payload = read_scene(bundle, task_id, scene_id)
    if payload is None:
        raise FileNotFoundError(f"benchmark has no scene {task_id}-{scene_id} under {bundle}")
    return payload


def _anchors(payload: dict) -> set[str]:
    return {str(item["slot"]) for item in payload["placements"] if str(item.get("kind")) == "anchor"}


def _mount_pair_sensors(cfg: TabletopBenchmarkEnvCfg, envs: list) -> None:
    """Add a contact sensor to each object that some env reads a pair force on.

    ``envs`` holds one ``(spec, anchor slots, slot to entity)`` per env. The work surface is a partner
    by its own prim path.
    """
    partners = contact_partners(envs)
    for entity, others in partners.items():
        paths = [
            cfg.scene.surface.prim_path if other == SURFACE_SLOT else "{ENV_REGEX_NS}/" + other for other in others
        ]
        setattr(cfg.scene, pair_sensor_name(entity), pair_contact(entity, paths))
    cfg.pair_partners = partners


def _variant_spawn(bundle: Path, variant: ObjectVariant | None, collision: list):
    """Spawner of one object mesh, or of a small kinematic cube that is parked out of the way."""
    fixed = sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)
    if variant is None:
        return sim_utils.CuboidCfg(
            size=(0.02, 0.02, 0.02),
            rigid_props=fixed,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
        )
    return sim_utils.UsdFileCfg(
        usd_path=_bundle_file(bundle, variant.usd),
        # An instance scale shrinks an asset that is larger than the table. size_m is already
        # that scaled extent, so the score box matches the mesh that is spawned.
        scale=tuple(float(value) for value in variant.scale) if variant.scale else None,
        # A shelf is a fixed collider in the source scene. A dynamic copy falls into the table.
        rigid_props=fixed if variant.kinematic else None,
        activate_contact_sensors=True,
        make_uninstanceable=True,
        collision_props=collision,
    )


def _body(prim_path: str, position, quat_wxyz, assets: list) -> RigidObjectCfg:
    """One rigid body with a mesh per env. It must not spawn at identity, because reset settles from this pose."""
    return RigidObjectCfg(
        prim_path=prim_path,
        # The wrapper replaces each variant's contact-sensor flag, so it is set here.
        spawn=sim_utils.MultiAssetSpawnerCfg(assets_cfg=assets, activate_contact_sensors=True),
        init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=xyzw_from_wxyz(quat_wxyz)),
    )


def mount_stage(
    scene: TabletopSceneCfg, bundle: Path, stage: dict, payloads: list[dict], profile: PhysicsProfile
) -> MixedPlan:
    """Mount one body per object position and one for the work surface, each with a mesh per env.

    The finger filters name the positions, so every env has the same filter count. Create the scene inside
    :class:`~franka_tabletop.core.clone.planned_worlds` of the returned plan, which gives the cloner one world per env.
    The benchmark generator checks its scenes with this too, so they are certified as the brain will meet them.
    """
    from isaaclab_newton.cloner import NewtonReplicateContext

    plan = plan_mixed(payloads, stage)
    collision = contact_props(profile)
    for name, variants, (position, quat) in zip(plan.entities, plan.variants, plan.start_poses, strict=True):
        spawns = [_variant_spawn(bundle, variant, collision) for variant in variants]
        setattr(scene, name, _body("{ENV_REGEX_NS}/" + name, position, quat, spawns))
    records = [resolve_surface(stage, name) for name in plan.surfaces]
    # The surface is a kinematic body, so each env can move it to its own scene's pose.
    spawns = [
        scene.surface.spawn.replace(usd_path=_bundle_file(bundle, str(record["usd"])), collision_props=collision)
        for record in records
    ]
    scene.surface = _body(scene.surface.prim_path, *plan.surface_poses[0], spawns)
    filters = ["{ENV_REGEX_NS}/" + name for name in plan.entities]
    for sensor in (scene.gripper_left, scene.gripper_right):
        if sensor is not None:
            sensor.filter_prim_paths_expr = filters
    # Every env owns its meshes, so physics cannot copy env 0. The claim only keeps the cloner on
    # its heterogeneous path; planned_worlds supplies the actual worlds.
    scene.replicate_physics = False
    scene.clone_cfg = CloneCfg(clone_combinations=[InclusionSet(assets=[*plan.entities, SURFACE_ENTITY])])
    # Newton otherwise copies envs inside the physics engine only. The success checks read the object geometry on the
    # USD prims of each env.
    contexts = (NewtonReplicateContext, UsdReplicateContext)
    for name, asset in list(vars(scene).items()):
        if isinstance(asset, AssetBaseCfg) and "{ENV_REGEX_NS}" in asset.prim_path:
            setattr(scene, name, asset.replace(cloning_contexts=contexts))
    return plan


def _drop_unused_cameras(cfg: TabletopBenchmarkEnvCfg, observation: dict | None) -> None:
    """Do not spawn, render, or observe a camera that nothing reads.

    A recording run keeps the front, left exterior, and wrist cameras. The front camera
    renders one cell of the shard grid. The others render larger than the brain reads,
    see :func:`~.core.observation_spec.render_hw`.
    """
    if observation is not None:
        # A brain reads images through pack_numpy on capture steps only. The observation
        # manager would otherwise fetch every camera after every control step.
        for name in OBSERVATION_CAMERAS:
            setattr(cfg.observations.policy, name, None)
    recording = video_directory() is not None
    if not recording:
        cfg.scene.cam_front = None
    for name in unused_cameras(observation):
        if recording and name in ("cam_exterior_left", "cam_wrist"):
            continue
        setattr(cfg.scene, name, None)
    size = requested_image_hw(observation)
    if size is not None:
        for name in OBSERVATION_CAMERAS:
            camera = getattr(cfg.scene, name)
            if camera is not None:
                camera.height, camera.width = render_hw(size)
    if recording:
        cfg.scene.cam_front.height, cfg.scene.cam_front.width = TILE_HW


def build_cfg(
    task_id: str = "place_in_container",
    scene: str = "kitchen_counter-0",
    variant: str = "nominal",
    env_id: str | None = None,
    num_envs: int = 1,
    composer: str = "kitchen_counter",
    pose_jitter_m: float = 0.0,
    observation: dict | None = None,
    scenes: list[tuple[str, str]] | None = None,
    bundle_path: str | Path | None = None,
) -> TabletopBenchmarkEnvCfg:
    """Build a cfg for one group of episodes that share a stage.

    The envs may hold different tasks, objects and work surfaces. Only the background must match.

    Args:
        scenes: (task, scene) of each env, in env order. It must list ``num_envs`` pairs, and ``task_id``
            and ``scene`` must name the first. ``None`` builds ``num_envs`` copies of that one scene.
        observation: The brain's ``observation`` block: ``cameras`` and ``image_hw``.
            ``None`` renders and sends every observation camera at full size and keeps
            the images in the ``policy`` observation group for an in-process policy.
        bundle_path: Extracted bundle directory. Without it, the bundle is ``$ISAAC_EVAL_BUNDLE_DIR`` or
            ``env_id`` in the ``udcli`` cache.
    """
    cfg = TabletopBenchmarkEnvCfg()
    cfg.observation_cameras = requested_cameras(observation)
    cfg.observation_image_hw = requested_image_hw(observation)
    _drop_unused_cameras(cfg, observation)
    cfg.task_id = task_id
    cfg.scene_id = scene
    cfg.variant = variant
    cfg.env_id = env_id
    cfg.composer = composer
    cfg.pose_jitter_m = 0.10 if variant == "jitter10" else pose_jitter_m
    cfg.scene.num_envs = num_envs
    pairs = tuple((str(task), str(name)) for task, name in scenes) if scenes else ((task_id, scene),) * num_envs
    if len(pairs) != num_envs or pairs[0] != (task_id, scene):
        raise ValueError("scenes must list one (task, scene) per env, starting with task_id and scene")
    cfg.mixed_scenes = pairs
    cfg.bundle_path = resolve_bundle_path(env_id, bundle_path)
    _apply_benchmark_assets(cfg)
    return cfg
