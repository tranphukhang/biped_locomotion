"""Terrain configuration for blind V8 locomotion.

Flat ground keeps the verified baseline scene unchanged. Non-flat
heightfields only affect simulation physics; no terrain observations
are passed to the actor or the nominal footstep planner.
"""

import math

import torch
import warp as wp
import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen

from .config import RLConfig
from ..newton_backend.environment import make_env_cfg, GROUND_PATH


TERRAIN_PATH = "/World/Terrain"


def ground_shape_id(model, mode):
    """Resolve the actual ground collider in the imported Newton model."""
    if mode == "flat":
        matches = [
            i for i, label in enumerate(model.shape_label)
            if label.endswith("/GroundPlane/CollisionPlane")
            and label.startswith(GROUND_PATH + "/")
        ]
    else:
        matches = [
            i for i, label in enumerate(model.shape_label)
            if label.startswith(TERRAIN_PATH + "/")
        ]

    if len(matches) != 1:
        raise RuntimeError(f"Expected one ground collider, found {len(matches)}")
    return matches[0]


def make_terrain_cfg(
    cfg: RLConfig, *,
    seed=None,
    tile_size=(2.0, 2.0),
    num_rows=2,
    num_cols=2,
    horizontal_scale=0.02,
    vertical_scale=0.0005,
    platform_width=0.30,
):
    """Create an optional generated terrain configuration.

    Slope angles and roughness heights must be explicitly selected in
    RLConfig. Grid settings describe only the geometry resolution.
    """
    terrain = cfg.terrain

    if terrain.mode == "flat":
        return None  # Preserve the stock V8 plane.

    if terrain.mode == "slope":
        lo, hi = terrain.slope_range_deg
        if not 0 <= lo <= hi < 90:
            raise ValueError("Slope range must be nonnegative and below 90 deg")

        slope_range = (math.tan(math.radians(lo)), math.tan(math.radians(hi)))

        # Pyramid and inverted pyramid provide downhill/uphill sections,
        # with a small level start platform at the center.
        sub_terrains = {
            "downhill": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.5,
                slope_range=slope_range,
                platform_width=platform_width,
                horizontal_scale=horizontal_scale,
                vertical_scale=vertical_scale,
                convert_to_heightfield=True,
            ),
            "uphill": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.5,
                slope_range=slope_range,
                platform_width=platform_width,
                horizontal_scale=horizontal_scale,
                vertical_scale=vertical_scale,
                convert_to_heightfield=True,
            ),
        }

    elif terrain.mode == "rough":
        lo, hi = terrain.rough_height_range_m
        if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
            raise ValueError("Invalid roughness height range")

        sub_terrains = {
            "rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=1.0,
                noise_range=(lo, hi),
                noise_step=vertical_scale,
                horizontal_scale=horizontal_scale,
                vertical_scale=vertical_scale,
                downsampled_scale=2.0 * horizontal_scale,
                convert_to_heightfield=True,
            ),
        }
    else:
        raise ValueError(f"Unknown terrain mode: {terrain.mode}")

    generator = terrain_gen.TerrainGeneratorCfg(
        seed=seed,
        curriculum=False,
        size=tile_size,
        num_rows=num_rows,
        num_cols=num_cols,
        border_width=0.0,
        horizontal_scale=horizontal_scale,
        vertical_scale=vertical_scale,
        slope_threshold=None,
        sub_terrains=sub_terrains,
    )

    return terrain_gen.TerrainImporterCfg(
        prim_path=TERRAIN_PATH,
        terrain_type="generator",
        terrain_generator=generator,
        use_terrain_origins=True,
        collision_group=-1,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.8, 0.9, 1.0)
        ),
        physics_material=sim_utils.RigidBodyMaterialBaseCfg(
            static_friction=0.8,
            dynamic_friction=0.8,
            restitution=0.0,
        ),
        debug_vis=False,
    )


def make_rl_env_cfg(cfg: RLConfig, device="cuda:0", num_envs=1, **terrain_kwargs):
    """Build the normal V8 scene or replace only its ground."""
    env_cfg = make_env_cfg(cfg.baseline, device=device, num_envs=num_envs)
    terrain_cfg = make_terrain_cfg(cfg, **terrain_kwargs)

    if terrain_cfg is not None:
        env_cfg.scene.ground = None
        env_cfg.scene.terrain = terrain_cfg

    return env_cfg


def configure_terrain_physics(cfg: RLConfig, sim):
    """Bind nominal V8 contact parameters after heightfield conversion.

    Isaac Lab 3.1 creates the replacement Newton heightfield using default
    shape properties, so the USD material alone is insufficient. Call once
    after the scene/solver is initialized, before domain randomization.
    The verified flat-ground path is left completely untouched.
    """
    if cfg.terrain.mode == "flat":
        return

    backend = sim.backend_manager.backend
    ground = ground_shape_id(backend.model, cfg.terrain.mode)
    solver = backend.solver

    mapping = wp.to_torch(solver.mjc_geom_to_newton_shape)
    mask = mapping == ground
    if not torch.all(mask.sum(dim=1) == 1):
        raise RuntimeError("Expected one heightfield geom per world")
    geom = mask.long().argmax(dim=1)
    rows = torch.arange(mapping.shape[0], device=mapping.device)
    unique_geom = geom.unique()

    # Model-side material and the actual MJWarp per-world friction table.
    wp.to_torch(backend.model.shape_material_mu)[ground] = 0.8
    mdl = solver.mjw_model
    friction = wp.to_torch(mdl.geom_friction)
    friction[rows, geom, :] = friction.new_tensor([0.8, 0.005, 0.0001])

    # Match the verified contact parameters of the flat-ground baseline.
    wp.to_torch(mdl.geom_priority)[unique_geom] = 1
    wp.to_torch(mdl.geom_condim)[unique_geom] = 3

    solref = wp.to_torch(mdl.geom_solref)
    solimp = wp.to_torch(mdl.geom_solimp)
    solref[:, unique_geom, :] = solref.new_tensor([0.02, 1.0])
    solimp[:, unique_geom, :] = solimp.new_tensor([0.9, 0.95, 0.001, 0.5, 2.0])