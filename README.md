# Autonomous Path Navigator — Hybrid Residual RL (PPO) + APF

A real-time, 3D autonomous navigation simulation combining a **Proximal Policy Optimization (PPO)** residual reinforcement learning agent with an **Artificial Potential Field (APF)** safety layer. Designed to navigate through dynamic pedestrian crowds and an oncoming tram on a 12.0m wide corridor.

## 🚀 Features
- **Hybrid Control Architecture:** APF acts as a deterministic safety/reflex shield (handling baseline repulsion, emergency braking, and locked tram-escape steering), while the trained PPO model (`ppo_navigator.zip`) applies continuous residual refinements to prevent oscillations and smooth trajectories.
- **Curriculum Learning:** The PPO agent was trained progressively across stages with increasing pedestrian density.
- **Smart Tram Avoidance:** Implements directional hysteresis (`last_tram_dir` lock) to pick the less crowded side once and commit cleanly, eliminating frame-by-frame oscillation in front of oncoming trams.
- **Real-Time 3D Visualization:** WebSocket-driven FastAPI backend streaming steering decisions directly to a Three.js frontend with predictive trajectory rendering.

## 📊 Performance Benchmarks
Evaluated on continuous random pedestrian + tram traffic:

| Test Type | Distance | Duration | Avg. Speed | Collisions / 100m |
| :--- | :--- | :--- | :--- | :--- |
| Short Stress Test | 982 m | ~9.3 min | 1.76 m/s | 1.12 |
| Long Endurance Test | 9,727 m (~9.7 km) | ~92.2 min | 1.76 m/s | 1.08 |
| Peak Tuned Run | 460 m | ~4.2 min | 1.83 m/s | 0.43 |

## 🛠️ Tech Stack
- **Backend & RL:** Python, FastAPI, WebSockets, Gymnasium, Stable-Baselines3 (PPO), NumPy
- **Frontend & 3D:** Three.js, HTML5, CSS3, JavaScript
- **Deployment:** Hugging Face Spaces (Docker backend) & Vercel (frontend)

## 💻 Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YusufGuzeldere/autonomous-path-navigator.git
   cd autonomous-path-navigator


2. **Install dependencies:**
    pip install -r requirements.txt


3. **Start the FastAPI backend:**
    uvicorn server:app --reload --port 8001


4. **Serve the frontend (in a second terminal):**
    ```bash
   python -m http.server 8000


5. **Open the simulation**
    Open http://localhost:8000/ in your browser (or serve it with a local static server).
