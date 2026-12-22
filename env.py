import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class CrowdNavEnv(gym.Env):
    """
    Otonom robotun hareketli yayalardan kaçınarak ilerlemeyi öğrendiği
    özel Gymnasium (RL) ortamı.
    """
    def __init__(self, road_width=12.0, n_people=28, max_steps=300):
        super().__init__()
        self.road_width = road_width
        self.half_width = road_width / 2.0
        self.n_people = n_people
        self.max_steps = max_steps
        self.dt = 0.1  # Her adım 0.1 saniye
        self.max_speed = 3.0
        self.k_nearest = 8  # Robotun "gözü" en yakın 5 yayayı görür

        # Eylem uzayı: [vx, vz] -> -1 ile +1 arası (sonra max_speed ile çarpılır)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Gözlem uzayı (Robotun sensörleri):
        # [robot_x_norm, left_wall_dist, right_wall_dist] (3 değer)
        # + en yakın 5 yayanın [dx, dz, vx, vz] bilgileri (5 * 4 = 20 değer) = toplam 23
        obs_dim = 3 + self.k_nearest * 4
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.rx = float(self.np_random.uniform(-2.0, 2.0))
        self.rz = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)

        # Yayaları rastgele konum ve hızlarla oluştur
        self.people = []
        for _ in range(self.n_people):
            self.people.append(self._spawn_person(z_min=-35.0, z_max=-4.0))

        return self._get_obs(), {}

    def _spawn_person(self, z_min=-38.0, z_max=-28.0):
        x = float(self.np_random.uniform(-self.half_width + 1.0, self.half_width - 1.0))
        z = float(self.np_random.uniform(z_min, z_max))
        vx = float(self.np_random.uniform(-0.7, 0.7))
        dir_z = 1.0 if self.np_random.random() < 0.75 else -1.0
        vz = float(dir_z * self.np_random.uniform(0.9, 2.5))
        return [x, z, vx, vz]

    def _get_obs(self):
        # Robotun yola göre konumu ve duvarlara mesafesi
        obs = [
            self.rx / self.half_width,
            (self.rx + self.half_width) / self.road_width,
            (self.half_width - self.rx) / self.road_width,
        ]

        # En yakın K yayayı mesafeye göre sırala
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
        vx = float(action[0]) * self.max_speed
        vz = float(action[1]) * self.max_speed

        # Robotu hareket ettir
        self.rx += vx * self.dt
        self.rz += vz * self.dt

        # Yayaları hareket ettir
        for p in self.people:
            p[0] += p[2] * self.dt
            p[1] += p[3] * self.dt
            if p[0] > self.half_width - 0.8 or p[0] < -self.half_width + 0.8:
                p[2] *= -1
            # Robotun arkasına düşen yayayı ileride yeniden doğur
            if p[1] > self.rz + 4.0:
                new_p = self._spawn_person(z_min=self.rz - 38.0, z_max=self.rz - 22.0)
                p[:] = new_p

# --- ÖDÜL VE CEZA SİSTEMİ (Dengeli v3) ---
        # 1. İleri (-z yönüne) gitmek için güçlü ve net ödül
        reward = -vz * 1.2

        # 2. Sert direksiyon/hız değişimini cezalandır (smoothness penalty)
        action_diff = float(np.linalg.norm(action - self.prev_action))
        reward -= action_diff * 0.6
        self.prev_action = np.array(action, dtype=np.float32)

        # 3. Hareketsiz kalma / aşırı yavaşlama cezası (duvarda donmasını engeller!)
        if -vz < 0.8:
            reward -= 0.5

        # 4. Yolun ortasına yakın durma eğilimi (duvara yapışmasını önler)
        reward -= abs(self.rx) * 0.08

        terminated = False

        # 5. Duvara çarpma cezası
        if abs(self.rx) >= self.half_width - 0.7:
            reward -= 20.0
            terminated = True

        # 6. Yayalara mesafe kontrolü
        for px, pz, _, _ in self.people:
            dist = math.hypot(self.rx - px, self.rz - pz)
            if dist < 1.1:
                reward -= 25.0  # Çarpışma cezası (dengeli)
                terminated = True
                break
            elif dist < 2.2:
                reward -= (2.2 - dist) * 1.8  # Sadece gerçekten yaklaşınca uyar

        truncated = self.steps >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, {}