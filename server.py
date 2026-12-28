import math
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from stable_baselines3 import PPO

app = FastAPI(title="Autonomous Path Navigator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Eğittiğimiz RL (PPO) modelini yükle
model = PPO.load("ppo_navigator")
K_NEAREST = 8
MAX_SPEED = 3.0


def build_obs(robot: dict, people: list[dict], road_width: float = 12.0):
    rx, rz = robot["x"], robot["z"]
    half_width = road_width / 2.0

    obs = [
        rx / half_width,
        (rx + half_width) / road_width,
        (half_width - rx) / road_width,
        robot.get("vx", 0.0) / 3.0,
        robot.get("vz", 0.0) / 3.0,
    ]

    rels = []
    near_count = 0
    danger = False
    for p in people:
        dx = p["x"] - rx
        dz = p["z"] - rz
        dist = math.hypot(dx, dz)
        if dist < 6.0:
            near_count += 1
        if dist < 2.0:
            danger = True
        rels.append((dist, dx, dz, p.get("vx", 0.0), p.get("vz", 0.0)))

    rels.sort(key=lambda item: item[0])

    for i in range(K_NEAREST):
        if i < len(rels):
            _, dx, dz, pvx, pvz = rels[i]
            obs.extend([dx / 10.0, dz / 10.0, pvx / 3.0, pvz / 3.0])
        else:
            obs.extend([0.0, -1.0, 0.0, 0.0])

    return np.array(obs, dtype=np.float32), near_count, danger


@app.get("/")
def health_check():
    return {"status": "ok", "service": "autonomous-path-navigator", "mode": "RL-PPO"}


@app.websocket("/ws/navigate")
async def websocket_navigate(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            robot = data["robot"]
            people = data["people"]
            road_width = data.get("road_width", 12.0)

            obs, near_count, danger = build_obs(robot, people, road_width)
            action, _ = model.predict(obs, deterministic=True)

            vx = float(action[0]) * MAX_SPEED
            vz = float(action[1]) * MAX_SPEED

            await websocket.send_json({
                "vx": round(vx, 3),
                "vz": round(vz, 3),
                "near_count": near_count,
                "danger": danger,
            })
    except WebSocketDisconnect:
        print("Tarayıcı bağlantısı kapandı.")