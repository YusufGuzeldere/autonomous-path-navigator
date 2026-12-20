from stable_baselines3 import PPO
from env import CrowdNavEnv

if __name__ == "__main__":
    env = CrowdNavEnv()

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
    )

    print("RL (PPO) eğitimi başlıyor...")
    model.learn(total_timesteps=400_000)

    model.save("ppo_navigator")
    print("Eğitim tamamlandı! Model 'ppo_navigator.zip' olarak kaydedildi.")