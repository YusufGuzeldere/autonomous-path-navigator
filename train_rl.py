import os
from stable_baselines3 import PPO
from env import CrowdNavEnv


def linear_schedule(initial_value: float):
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def train_curriculum():
    # (yaya sayısı, adım sayısı, başlangıç öğrenme oranı, entropy katsayısı)
    stages = [
        (12, 200_000, 3e-4, 0.01),   # Aşama 1: Temel kaçınma ve keşif
        (20, 250_000, 1.5e-4, 0.005), # Aşama 2: Orta kalabalıkta manevra
        (28, 300_000, 5e-5, 0.001),  # Aşama 3: Yoğun trafikte ince ayar
    ]

    model = None
    for idx, (n_people, steps, lr, ent) in enumerate(stages, start=1):
        print(f"\n=== Aşama {idx}: {n_people} yaya | {steps:,} adım | lr={lr} ===")
        env = CrowdNavEnv(n_people=n_people)

        if model is None:
            if os.path.exists("ppo_navigator.zip"):
                print("Mevcut 'ppo_navigator.zip' yükleniyor, üzerine fine-tune edilecek...")
                model = PPO.load(
                    "ppo_navigator",
                    env=env,
                    device="cpu",
                    custom_objects={"learning_rate": linear_schedule(lr), "ent_coef": ent},
                )
            else:
                model = PPO(
                    "MlpPolicy",
                    env,
                    verbose=1,
                    device="cpu",
                    learning_rate=linear_schedule(lr),
                    n_steps=2048,
                    batch_size=64,
                    gamma=0.99,
                    ent_coef=ent,
                )
        else:
            model.set_env(env)
            model.learning_rate = linear_schedule(lr)
            model.ent_coef = ent

        model.learn(total_timesteps=steps, reset_num_timesteps=False)
        model.save("ppo_navigator")
        model.save(f"ppo_navigator_stage{idx}")  # Yedek checkpoint
        print(f"Aşama {idx} tamamlandı, 'ppo_navigator.zip' güncellendi.")

    print("\nTüm kademeli eğitim tamamlandı!")


if __name__ == "__main__":
    train_curriculum()