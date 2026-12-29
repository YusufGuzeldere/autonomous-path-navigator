import math
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from stable_baselines3 import PPO

app = FastAPI()
model = PPO.load("ppo_navigator.zip", device="cpu")

MAX_SPEED = 3.0
RESIDUAL_SCALE = 0.8
K_NEAREST = 8


def compute_apf(rx, rz, people, road_width, tram=None):
    half_width = road_width / 2.0
    fx = -rx * 0.40
    fz = -MAX_SPEED
    near_count = 0
    danger = False

    # 1. Yayalardan kaçınma (v10 dengeli ayar)
    for p in people:
        dx = rx - p["x"]
        dz = rz - p["z"]
        dist = math.hypot(dx, dz)
        if dist < 6.0:
            near_count += 1
        if 0.01 < dist < 4.0:
            strength = ((4.0 - dist) / 4.0) ** 2 * 20.0
            if dist < 1.35:
                strength += (1.35 - dist) * 32.0
            fx += (dx / dist) * strength * 1.15
            fz += (dz / dist) * strength * 0.35
            if dist < 1.9:
                danger = True

    # 2. Ortadan gelen tramvaydan kaçınma (APF güvenlik katmanı)
    if tram and tram.get("active"):
        tram_z = tram["z"]
        tram_len = tram.get("length", 9.0)
        dist_z = abs(rz - tram_z)
        z_range = tram_len / 2.0 + 13.0
        safe_x = 1.9    # Tramvay gövdesi + güvenlik payı
        outer_x = 3.4   # Yumuşak sönümleme sınırı

        if dist_z < z_range and abs(rx) < outer_x:
            escape_dir = 1.0 if rx >= 0.0 else -1.0
            if abs(rx) < safe_x:
                # Tehlike bölgesindeyse tereddütsüz güçlü itme
                fx += escape_dir * 22.0
                danger = True
            else:
                # Güvenli alana çıktıysa sıfıra doğru yumuşak iniş (salınım yapmaz)
                fade = (outer_x - abs(rx)) / (outer_x - safe_x)
                fx += escape_dir * (22.0 * fade)

    # 3. Duvar itmesi
    wall_margin = half_width - 1.8
    if rx > wall_margin:
        fx -= (rx - wall_margin) * 12.0
    if rx < -wall_margin:
        fx += (-wall_margin - rx) * 12.0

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