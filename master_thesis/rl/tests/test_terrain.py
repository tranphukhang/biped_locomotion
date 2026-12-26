# Config test: python -m master_thesis.rl.tests.test_terrain
# Physics test:
# python -m master_thesis.rl.tests.test_terrain --physics --mode slope --device cpu
# python -m master_thesis.rl.tests.test_terrain --physics --mode rough --device cpu

import argparse
from dataclasses import replace
import math

import newton
import torch
import warp as wp

from master_thesis.rl.config import RLConfig, TerrainConfig
from master_thesis.rl.terrain import (
    make_rl_env_cfg, make_terrain_cfg, ground_shape_id,
    configure_terrain_physics,
)
from master_thesis.newton_backend.environment import V8Environment


def example_configs():
    cfg = RLConfig()
    return {
        "flat": cfg,
        # Geometry smoke-test ranges only, NOT training limits.
        "slope": replace(cfg, terrain=TerrainConfig(
            mode="slope", slope_range_deg=(2.0, 4.0))),
        "rough": replace(cfg, terrain=TerrainConfig(
            mode="rough", rough_height_range_m=(-0.003, 0.003))),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physics", action="store_true")
    p.add_argument("--mode", choices=("flat", "slope", "rough"), default="flat")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    configs = example_configs()
    assert make_terrain_cfg(configs["flat"]) is None

    flat = make_rl_env_cfg(configs["flat"], device=args.device, num_envs=2)
    assert flat.scene.ground is not None
    assert getattr(flat.scene, "terrain", None) is None

    slope = make_terrain_cfg(configs["slope"], seed=42)
    rough = make_terrain_cfg(configs["rough"], seed=42)

    for sub in slope.terrain_generator.sub_terrains.values():
        assert sub.convert_to_heightfield
        assert math.isclose(sub.slope_range[1], math.tan(math.radians(4)))

    for sub in rough.terrain_generator.sub_terrains.values():
        assert sub.convert_to_heightfield
        assert sub.noise_range == (-0.003, 0.003)

    print("PASS: stock flat scene and native slope/rough configurations")

    if args.physics:
        cfg = configs[args.mode]
        env = V8Environment(
            cfg.baseline,
            make_rl_env_cfg(cfg, device=args.device, num_envs=2, seed=42),
        )
        backend = env.sim.backend_manager.backend
        gid = ground_shape_id(backend.model, cfg.terrain.mode)

        if cfg.terrain.mode == "flat":
            assert int(backend.model.shape_type.numpy()[gid]) == int(newton.GeoType.PLANE)
        else:
            assert int(backend.model.shape_type.numpy()[gid]) == int(newton.GeoType.HFIELD)

        configure_terrain_physics(cfg, env.sim)

        # Allow the robot to settle before judging whether contacts exist.
        seen = torch.zeros(2, device=args.device, dtype=torch.bool)
        for _ in range(cfg.baseline.stand_ticks):
            env.step(env.home)
            data = backend.solver.mjw_data
            count = int(wp.to_torch(data.nacon)[0].item())
            if not count:
                continue

            worlds = wp.to_torch(data.contact.worldid)[:count].long()
            mu = wp.to_torch(data.contact.friction)[:count, 0]
            torch.testing.assert_close(mu, torch.full_like(mu, 0.8))
            seen[worlds] = True

        assert seen.all(), "Expected ground contacts in each world"
        print(f"PASS: {args.mode} native collider and effective friction 0.8")

    print("ALL TERRAIN TESTS PASSED")


if __name__ == "__main__":
    main()