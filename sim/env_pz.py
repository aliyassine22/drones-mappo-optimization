"""PettingZoo ParallelEnv wrapper around one mission (API compliance, not training)."""
from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from eval.splits import sample_train_ids
from sim.constants import DRONES, GRID, HORIZON, SIZE, SPEED
from sim.env_core import VecSearch


class SearchParallelEnv(ParallelEnv):
    """One three-drone mission. Observations are flat vectors of decentralized quantities."""

    metadata = {"name": "drone_search_v0", "render_modes": []}

    def __init__(self, radio: str = "reliable", physics: str = "fast") -> None:
        self.radio = radio
        self.physics = physics
        self.possible_agents = [f"drone_{i}" for i in range(DRONES)]
        self.agents: list = []
        self._core = None
        self._rng = np.random.default_rng()
        # pos (2), vel (2), report (2), drift estimate (2), t (1), own and remote scan maps.
        size = 9 + 2 * GRID * GRID
        self._observation_space = spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self._action_space = spaces.Discrete(9)

    def observation_space(self, agent):
        return self._observation_space

    def action_space(self, agent):
        return self._action_space

    def _observations(self, obs) -> dict:
        out = {}
        for i, agent in enumerate(self.possible_agents):
            vector = np.concatenate([
                obs["pos"][0, i] / SIZE, obs["vel"][0, i] / SPEED, obs["report"][0, i] / SIZE,
                obs["estimated_drift"][0, i], [obs["t"][0, i] / HORIZON],
                obs["own"][0, i] / HORIZON, obs["remote"][0, i] / HORIZON])
            out[agent] = vector.astype(np.float32)
        return out

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        mission = int(sample_train_ids(self._rng, 1)[0])
        if self._core is not None:
            self._core.close()
        self._core = VecSearch([mission], [self.radio], physics=self.physics)
        self.agents = self.possible_agents[:]
        return self._observations(self._core.observe()), {a: {} for a in self.agents}

    def step(self, actions):
        acts = np.array([[actions[a] for a in self.possible_agents]])
        obs, reward, done, info = self._core.step(acts)
        terminated = bool(info["detected"][0] or info["crash"][0])
        # Step 100 without detection or crash ends the mission as a time limit.
        truncated = bool(done[0] and not terminated)
        agents = self.agents
        result = (self._observations(obs), {a: float(reward[0]) for a in agents},
                  {a: terminated for a in agents}, {a: truncated for a in agents},
                  {a: {} for a in agents})
        if done[0]:
            self.agents = []
        return result

    def close(self):
        if self._core is not None:
            self._core.close()
