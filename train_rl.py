from stable_baselines3 import PPO
from env import CrowdNavEnv


def train_curriculum():
    stages = [
        (12, 200_000),  # Aşama 1: Düz gitmeyi, duvardan ve tekil yayalardan kaçmayı öğren
        (20, 250_000),  # Aşama 2: Orta kalabalıkta manevra geliştir
        (28, 300_000),  # Aşama 3: Hedef yoğunlukta ustalaş
    ]

    model = None
    for idx, (n_people, steps) in enumerate(stages, start=1):
        print(f"\n=== Aşama {idx}: {n_people} yaya | {steps:,} adım ===")
        env = CrowdNavEnv(n_people=n_people)

        if model is None:
            model = PPO(
                "MlpPolicy",
                env,
                verbose=1,
                device="cpu",
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                gamma=0.99,
            )
        else:
            model.set_env(env)

        model.learn(total_timesteps=steps, reset_num_timesteps=False)
        model.save("ppo_navigator")
        print(f"Aşama {idx} tamamlandı, 'ppo_navigator.zip' güncellendi.")

    print("\nTüm kademeli eğitim tamamlandı!")


if __name__ == "__main__":
    train_curriculum()