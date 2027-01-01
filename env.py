import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class CrowdNavEnv(gym.Env):
    """
    Otonom robotun hareketli yayalardan kaçınarak ilerlemeyi öğrendiği
    Hibrit (APF + Residual RL) Gymnasium ortamı (v10 - canlı simülasyonla eşitlenmiş).
    """
    def __init__(self, road_width=12.0, n_people=28, max_steps=300):
        super().__init__()
        self.road_width = road_width
        self.half_width = road_width / 2.0
        self.n_people = n_people
        self.max_steps = max_steps
        self.dt = 0.1
        self.max_speed = 3.0
        self.residual_scale = 1.0  # Canlı server.py ile birebir aynı
        self.collision_dist = 0.50  # index.html'deki gerçek temas yarıçapı
        self.k_nearest = 8

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        obs_dim = 5 + self.k_nearest * 4
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.rx = float(self.np_random.uniform(-2.0, 2.0))
        self.rz = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.rvx, self.rvz = 0.0, 0.0

        self.people = []
        for _ in range(self.n_people):
            self.people.append(self._spawn_person(z_min=-35.0, z_max=-4.0))

        return self._get_obs(), {}

    def _spawn_person(self, z_min=-38.0, z_max=-22.0):
        x = float(self.np_random.uniform(-self.half_width + 1.0, self.half_width - 1.0))
        z = float(self.np_random.uniform(z_min, z_max))
        vx = float(self.np_random.uniform(-0.7, 0.7))
        dir_z = 1.0 if self.np_random.random() < 0.75 else -1.0
        vz = float(dir_z * self.np_random.uniform(0.9, 2.3))
        return [x, z, vx, vz]

    def _compute_apf(self):
        """Canlı server.py ile birebir eşitlenmiş dengeli APF güvenlik katmanı."""
        fx = -self.rx * 0.40
        fz = -self.max_speed

        for px, pz, _, _ in self.people:
            dx = self.rx - px
            dz = self.rz - pz
            dist = math.hypot(dx, dz)

            if 0.01 < dist < 4.0:
                strength = ((4.0 - dist) / 4.0) ** 2 * 20.0
                if dist < 1.35:
                    strength += (1.35 - dist) * 32.0
                fx += (dx / dist) * strength * 1.15
                fz += (dz / dist) * strength * 0.35

        wall_margin = self.half_width - 2.2
        if self.rx > wall_margin:
            pen = self.rx - wall_margin
            fx -= pen * 22.0 + pen * pen * 10.0
        if self.rx < -wall_margin:
            pen = -wall_margin - self.rx
            fx += pen * 22.0 + pen * pen * 10.0

        if fz > -0.4:
            fz = -0.4

        return fx, fz

    def _get_obs(self):
        obs = [
            self.rx / self.half_width,
            (self.rx + self.half_width) / self.road_width,
            (self.half_width - self.rx) / self.road_width,
            self.rvx / self.max_speed,
            self.rvz / self.max_speed,
        ]

        rels = []
        for px, pz, pvx, pvz in self.people:
            dx = px - self.rx
            dz = pz - self.rz
            dist = math.hypot(dx, dz)
            rels.append((dist, dx, dz, pvx, pvz))

        rels.sort(key=lambda item: item[0])

        for i in range(self.k_nearest):
            if i < len(rels):
                _, dx, dz, pvx, pvz = rels[i]
                obs.extend([dx / 10.0, dz / 10.0, pvx / 3.0, pvz / 3.0])
            else:
                obs.extend([0.0, -1.0, 0.0, 0.0])

        return np.array(obs, dtype=np.float32)

    def step(self, action):
        self.steps += 1

        apf_x, apf_z = self._compute_apf()
        target_vx = apf_x + float(action[0]) * self.residual_scale
        target_vz = apf_z + float(action[1]) * self.residual_scale

        speed = math.hypot(target_vx, target_vz)
        if speed > self.max_speed:
            scale = self.max_speed / speed
            target_vx *= scale
            target_vz *= scale

        alpha = 0.35
        self.rvx += (target_vx - self.rvx) * alpha
        self.rvz += (target_vz - self.rvz) * alpha

        self.rx += self.rvx * self.dt
        self.rz += self.rvz * self.dt

        for p in self.people:
            p[0] += p[2] * self.dt
            p[1] += p[3] * self.dt
            if p[0] > self.half_width - 0.8 or p[0] < -self.half_width + 0.8:
                p[2] *= -1
            if p[1] > self.rz + 4.0:
                new_p = self._spawn_person(z_min=self.rz - 38.0, z_max=self.rz - 22.0)
                p[:] = new_p

        # --- ÖDÜL VE CEZA SİSTEMİ (v10) ---
        reward = 0.15 + (-self.rvz * 0.5)

        action_diff = float(np.linalg.norm(action - self.prev_action))
        reward -= action_diff * 0.12
        self.prev_action = np.array(action, dtype=np.float32)

        if -self.rvz < 0.8:
            reward -= 0.4

        reward -= abs(self.rx) * 0.05
        # Duvara erken yaklaşma cezası (köşeye sıkışmayı engeller)
        wall_dist = self.half_width - abs(self.rx)
        if wall_dist < 2.2:
            reward -= (2.2 - wall_dist) ** 2 * 1.5

        terminated = False

        if abs(self.rx) >= self.half_width - 0.7:
            reward -= 100.0
            terminated = True

        if not terminated:
            for px, pz, _, _ in self.people:
                dist = math.hypot(self.rx - px, self.rz - pz)
                if dist < self.collision_dist:
                    reward -= 100.0
                    terminated = True
                    break
                elif dist < 1.8:
                    reward -= (1.8 - dist) * 2.5

        truncated = self.steps >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, {}