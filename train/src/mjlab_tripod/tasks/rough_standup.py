"""r92 [3 -> 2 legs]: stand up on uneven ground.

Sub-terrains sized to this robot (SPIDER footprint about 15 cm, two-leg trunk height about 10 cm),
one column per type, ten difficulty rows (curriculum):
  - bumps: a 3 cm grid of blocks up to +-0.75 cm;
  - steps: a 6 cm grid of blocks up to +-1 cm, so the two front feet land at different heights;
  - slope: one tilted plane up to 10 deg, random direction (uphill, downhill, sideways);
  - waves: up to 1 cm amplitude, 20 cm wavelength, along x or y.
All built from boxes and convex prisms: height fields gave bad foot contacts on the GPU (r83 fell
66-84 % on nearly flat height-field patches, 0 % on flat boxes).
A robot that ends the episode standing on two legs moves one row harder, else one row easier.
Heights in the rewards are measured from the patch origin (the ground under the start point),
not from z = 0. The body stays upright along gravity, not along the slope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

_ROBOT = SceneEntityCfg("robot")


@dataclass(kw_only=True)
class TiltedPlaneTerrainCfg(SubTerrainCfg):
  """One flat plane tilted by up to max_deg (scaled by difficulty) in a random direction.
  The patch origin is the plane height at its centre."""
  max_deg: float = 10.0
  depth: float = 0.3

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    s = math.tan(math.radians(self.max_deg * difficulty))
    a = rng.uniform(0.0, 2.0 * math.pi)
    gx, gy = s * math.cos(a), s * math.sin(a)
    cx, cy = self.size[0] / 2, self.size[1] / 2
    verts = []
    for vx in (0.0, self.size[0]):
      for vy in (0.0, self.size[1]):
        verts.append([vx, vy, -self.depth])
    for vx in (0.0, self.size[0]):
      for vy in (0.0, self.size[1]):
        verts.append([vx, vy, gx * (vx - cx) + gy * (vy - cy)])
    faces = [4, 6, 7, 4, 7, 5, 0, 1, 3, 0, 3, 2, 0, 2, 6, 0, 6, 4,
             1, 5, 7, 1, 7, 3, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6]
    mesh = spec.add_mesh(name=f"tilt_{rng.integers(int(1e9))}",
                         uservert=np.array(verts, dtype=float).flatten().tolist(), userface=faces)
    geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, pos=(0, 0, 0))
    return TerrainOutput(origin=np.array([cx, cy, 0.0]),
                         geometries=[TerrainGeometry(geom=geom, color=(0.45, 0.55, 0.45, 1.0))])


@dataclass(kw_only=True)
class WaveStripsTerrainCfg(SubTerrainCfg):
  """A wave along x or y (random), amplitude scaled by difficulty, built from strips: each strip a
  convex prism whose top follows the sine linearly (the GPU collider has no good height-field or
  non-convex mesh contact with the box feet). Origin: the surface at the patch centre."""
  amplitude: float = 0.01
  wavelength: float = 0.2
  strip: float = 0.02
  depth: float = 0.3

  def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
    body = spec.body("terrain")
    A = self.amplitude * difficulty
    ph = rng.uniform(0.0, 2.0 * math.pi)
    along_x = rng.random() < 0.5
    L, W = (self.size[0], self.size[1]) if along_x else (self.size[1], self.size[0])
    h = lambda u: A * math.sin(2.0 * math.pi * u / self.wavelength + ph)
    n = int(round(L / self.strip))
    geoms = []
    for i in range(n):
      u0, u1 = i * L / n, (i + 1) * L / n
      verts = []
      for u, top in ((u0, False), (u1, False), (u0, True), (u1, True)):
        for w in (0.0, W):
          z = h(u) if top else -self.depth
          verts.append([u, w, z] if along_x else [w, u, z])
      # verts: 0 (u0,0,b) 1 (u0,W,b) 2 (u1,0,b) 3 (u1,W,b) 4-7 same on top
      faces = [4, 6, 7, 4, 7, 5, 0, 1, 3, 0, 3, 2, 0, 2, 6, 0, 6, 4,
               1, 5, 7, 1, 7, 3, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6]
      mesh = spec.add_mesh(name=f"wave_{rng.integers(int(1e9))}",
                           uservert=np.array(verts, dtype=float).flatten().tolist(), userface=faces)
      g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, pos=(0, 0, 0))
      shade = 0.45 + 0.2 * math.sin(2.0 * math.pi * (u0 + u1) / 2 / self.wavelength + ph)
      geoms.append(TerrainGeometry(geom=g, color=(shade, 0.55, 0.45, 1.0)))
    c = self.size[0] / 2 if along_x else self.size[1] / 2
    return TerrainOutput(origin=np.array([self.size[0] / 2, self.size[1] / 2, h(c)]), geometries=geoms)


def rough_terrain_generator():
  from mjlab.terrains.config import box_random_grid
  from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
  return TerrainGeneratorCfg(
    size=(0.5, 0.5), border_width=1.0, num_rows=10, num_cols=4, curriculum=True,
    sub_terrains={
      "bumps": box_random_grid(proportion=1.0, grid_width=0.03, grid_height_range=(0.0, 0.0075),
                               platform_width=0.03, border_width=0.04, merge_similar_heights=True,
                               height_merge_threshold=0.001),
      "steps": box_random_grid(proportion=1.0, grid_width=0.06, grid_height_range=(0.0, 0.01),
                               platform_width=0.06, border_width=0.04, merge_similar_heights=True,
                               height_merge_threshold=0.002),
      "slope": TiltedPlaneTerrainCfg(proportion=1.0, max_deg=10.0),
      "waves": WaveStripsTerrainCfg(proportion=1.0, amplitude=0.01),
    },
    add_lights=True)


def _patch_ground(env: ManagerBasedRlEnv) -> torch.Tensor:
  """[rows, cols] ground height at each patch centre (a ray down on the CPU model, once). The patch
  origin z is not always the ground (Perlin bumps: the top of the noise range)."""
  g = getattr(env, "_patch_ground", None)
  if g is None:
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    T = env.scene.terrain.terrain_origins.cpu().numpy()
    gid = np.zeros(1, np.int32)
    out = np.zeros(T.shape[:2])
    for r in range(T.shape[0]):
      for c in range(T.shape[1]):
        o = T[r, c]
        dist = mujoco.mj_ray(m, d, np.array([o[0], o[1], o[2] + 0.5]), np.array([0.0, 0.0, -1.0]),
                             None, 1, -1, gid)
        out[r, c] = o[2] + 0.5 - dist if dist >= 0 else o[2]
    g = torch.tensor(out, dtype=torch.float32, device=env.device)
    env._patch_ground = g
  return g


def ground_z(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Height of the ground under the start point (the patch centre)."""
  t = env.scene.terrain
  return _patch_ground(env)[t.terrain_levels, t.terrain_types]


def base_height_rel(env: ManagerBasedRlEnv, target: float, std: float,
                    asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """exp(-(h - target)^2 / std^2), h = trunk height above the patch origin."""
  z = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2] - ground_z(env)
  return torch.exp(-torch.square(z - target) / std**2)


def standing_two_legs(env: ManagerBasedRlEnv, sensor_name: str, max_tilt_deg: float = 20.0,
                      asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """Both main feet down, tail up, trunk within max_tilt_deg of vertical (bool)."""
  f = env.scene[sensor_name].data.found > 0
  g = env.scene[asset_cfg.name].data.projected_gravity_b
  tilt_ok = -g[:, 2] > math.cos(math.radians(max_tilt_deg))
  return f[:, 0] & f[:, 1] & ~f[:, 2] & tilt_ok


def terrain_levels_standup(env: ManagerBasedRlEnv, env_ids: torch.Tensor, sensor_name: str) -> dict:
  """Standing on two legs at the end of the episode: one row harder; otherwise one row easier."""
  terrain = env.scene.terrain
  if env_ids is None or len(env_ids) == 0 or env.common_step_counter == 0:
    lv = terrain.terrain_levels.float()
    return {"mean": lv.mean(), "max": lv.max()}
  ok = standing_two_legs(env, sensor_name)[env_ids]
  terrain.update_env_origins(env_ids, ok, ~ok)
  lv = terrain.terrain_levels.float()
  out = {"mean": lv.mean(), "max": lv.max()}
  for i, n in enumerate(("bumps", "steps", "slope", "waves")):
    m = terrain.terrain_types == i
    if m.any():
      out[n] = lv[m].mean()
  return out
