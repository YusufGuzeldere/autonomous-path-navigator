import math
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from stable_baselines3 import PPO

app = FastAPI()
model = PPO.load("ppo_navigator.zip", device="cpu")

MAX_SPEED = 3.0
RESIDUAL_SCALE = 1.0
K_NEAREST = 8


def compute_apf(rx, rz, people, road_width, tram=None):
    half_width = road_width / 2.0
    fx = -rx * 0.40
    fz = -MAX_SPEED
    near_count = 0
    danger = False

    # 1. Yayalardan kaçınma (Öngörülü TTC + Acil Kalkan + Acil Fren)
    closest_dist = 999.0
    for p in people:
        # Şu anki mesafe
        dx_now = rx - p["x"]
        dz_now = rz - p["z"]
        dist_now = math.hypot(dx_now, dz_now)
        if dist_now < closest_dist:
            closest_dist = dist_now
        if dist_now < 6.0:
            near_count += 1

        # 0.45 saniye sonraki tahmini yaya konumu (daha erken kaçış için)
        px_future = p["x"] + p.get("vx", 0.0) * 0.45
        pz_future = p["z"] + p.get("vz", 0.0) * 0.45
        dx_f = rx - px_future
        dz_f = rz - pz_future
        dist_f = math.hypot(dx_f, dz_f)

        # Hangisi daha yakınsa ona göre itme uygula
        if dist_f < dist_now:
            dx, dz, dist = dx_f, dz_f, dist_f
        else:
            dx, dz, dist = dx_now, dz_now, dist_now

        if 0.01 < dist < 4.2:
            strength = ((4.2 - dist) / 4.2) ** 2 * 22.0
            if dist < 1.50:
                strength += (1.50 - dist) * 38.0
            fx += (dx / dist) * strength * 1.05
            fz += (dz / dist) * strength * 0.45
            if dist < 1.9:
                danger = True

    # Çok yakında (0.95 m içinde) yaya varsa ileri hızı kesip çarpışmayı önle
    if closest_dist < 0.95:
        fz = max(fz, -0.15)
        danger = True

    # 2. Ortadan gelen tramvaydan kaçınma (Akıllı taraf seçimi + mesafeye göre öncelik)
    if tram and tram.get("active"):
        tram_z = tram["z"]
        tram_len = tram.get("length", 9.0)
        dist_z = abs(rz - tram_z)
        z_range = tram_len / 2.0 + 18.0
        safe_x = 1.90
        outer_x = 2.65

        if dist_z < z_range and abs(rx) < outer_x:
            # Sağda ve solda tramvay hizasındaki yaya yoğunluğunu ölç
            left_cost = 0.0
            right_cost = 0.0
            for p in people:
                if abs(p["z"] - rz) < 10.0:
                    if p["x"] < 0:
                        left_cost += 1.0 / (abs(p["x"] - rx) + 1.0)
                    else:
                        right_cost += 1.0 / (abs(p["x"] - rx) + 1.0)

            # Robot tam merkeze yakınsa boş olan tarafa karar ver; zaten kenardaysa oradan devam et
            if abs(rx) < 0.7:
                escape_dir = -1.0 if left_cost < right_cost else 1.0
            else:
                escape_dir = 1.0 if rx >= 0.0 else -1.0

            if abs(rx) < safe_x:
                # Tramvay çok yaklaştıysa (fren + sert kaçış), uzaktaysa yaya itmesini ezmeden yumuşak çıkış
                if dist_z < tram_len / 2.0 + 8.0:
                    fx = escape_dir * max(abs(fx), 30.0)
                    fz = max(fz, -0.30)
                else:
                    fx += escape_dir * 24.0
                danger = True
            else:
                fade = (outer_x - abs(rx)) / (outer_x - safe_x)
                fx += escape_dir * (20.0 * fade)

    # 3. Duvar itmesi (env.py ve index.html ile eşitlenmiş)
    wall_margin = half_width - 2.2
    if rx > wall_margin:
        pen = rx - wall_margin
        fx -= pen * 22.0 + pen * pen * 10.0
    if rx < -wall_margin:
        pen = -wall_margin - rx
        fx += pen * 22.0 + pen * pen * 10.0

    # Çok sıkışırsa yavaşlasın ama geri gitmesin
    if fz > -0.4:
        fz = -0.4

    return fx, fz, near_count, danger


@app.websocket("/ws/navigate")
async def navigate(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            robot = data["robot"]
            people = data["people"]
            road_width = data.get("road_width", 12.0)
            tram = data.get("tram", None)
            half_width = road_width / 2.0

            rx = robot["x"]
            rz = robot["z"]
            rvx = robot.get("vx", 0.0)
            rvz = robot.get("vz", 0.0)

            obs = [
                rx / half_width,
                (rx + half_width) / road_width,
                (half_width - rx) / road_width,
                rvx / MAX_SPEED,
                rvz / MAX_SPEED,
            ]

            rels = []
            for p in people:
                dx = p["x"] - rx
                dz = p["z"] - rz
                dist = math.hypot(dx, dz)
                rels.append((dist, dx, dz, p["vx"], p["vz"]))

            rels.sort(key=lambda item: item[0])

            for i in range(K_NEAREST):
                if i < len(rels):
                    _, dx, dz, pvx, pvz = rels[i]
                    obs.extend([dx / 10.0, dz / 10.0, pvx / 3.0, pvz / 3.0])
                else:
                    obs.extend([0.0, -1.0, 0.0, 0.0])

            action, _ = model.predict(np.array(obs, dtype=np.float32), deterministic=True)

            apf_x, apf_z, near_count, danger = compute_apf(rx, rz, people, road_width, tram)
            vx = apf_x + float(action[0]) * RESIDUAL_SCALE
            vz = apf_z + float(action[1]) * RESIDUAL_SCALE

            speed = math.hypot(vx, vz)
            if speed > MAX_SPEED:
                scale = MAX_SPEED / speed
                vx *= scale
                vz *= scale

            await websocket.send_json({
                "vx": vx,
                "vz": vz,
                "near_count": near_count,
                "danger": danger
            })
    except WebSocketDisconnect:
        pass