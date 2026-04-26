import sys
import os
import torch
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.abspath("src"))

from src.model import LOBTransformer
from src.data_loader import LOBDataModule

sns.set_theme(style="darkgrid", palette="muted")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используемое устройство: {DEVICE}")


def plot_regime_dynamics(dm: LOBDataModule):
    print("Отрисовка динамики режимов...")
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    mid_price = (dm.df["bid_price_0"] + dm.df["ask_price_0"]) / 2.0
    spread = dm.df["ask_price_0"] - dm.df["bid_price_0"]
    regime = dm.df["regime"]

    regime_colors = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c", 3: "#8e44ad"}
    regime_labels = {0: "Calm", 1: "Elevated", 2: "Stressed", 3: "Crisis"}

    axes[0].plot(mid_price.values[:2000], color="#3498db", lw=0.8, label="Mid Price")
    axes[0].set_ylabel("Mid Price ($)")
    axes[0].legend(loc="upper right")

    axes[1].plot(spread.values[:2000], color="#e67e22", lw=0.6, alpha=0.8)
    axes[1].set_ylabel("Bid-Ask Spread")

    for reg_id, color in regime_colors.items():
        mask = regime.values[:2000] == reg_id
        idx = np.where(mask)[0]
        axes[2].scatter(idx, np.ones(len(idx)) * reg_id,
                        c=color, s=2, label=regime_labels[reg_id])

    axes[2].set_ylabel("Regime")
    axes[2].set_xlabel("Time Step")
    axes[2].legend(loc="upper right", ncol=4, markerscale=4)

    plt.suptitle("Synthesized LOB Data — Regime-Conditioned Dynamics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("lob_regime_dynamics.png", dpi=150, bbox_inches="tight")
    print("Сохранено: lob_regime_dynamics.png")
    plt.close()


def plot_attention_manifold(model: LOBTransformer, dm: LOBDataModule):
    print("Выполнение forward pass и извлечение матриц внимания...")
    model.eval()

    lob_batch, ts_batch, label_batch = dm.get_dummy_batch(batch_size=1)
    lob_batch = lob_batch.to(DEVICE)
    ts_batch = ts_batch.to(DEVICE)

    with torch.no_grad():
        logits, last_attn, all_attn = model(lob_batch, ts_batch, return_all_attn=True)

    probs = torch.softmax(logits, dim=-1)
    print(f"Вероятности режимов для сэмпла: {probs[0].cpu().numpy().round(4)}")

    attn_matrix = all_attn[-1][0, 0].cpu().numpy()
    T_plus1 = attn_matrix.shape[0]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(attn_matrix, cmap="viridis", aspect="auto", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="Attention Weight")

    ax.set_title("Attention Heatmap — Final Layer | Head 1\nCross-Asset Attention Manifold", fontsize=13)
    ax.set_xlabel("Key Position (Market State Retrieved)", fontsize=11)
    ax.set_ylabel("Query Position (Current Observation)", fontsize=11)

    ax.set_xticks([0] + list(range(10, T_plus1, 10)))
    ax.set_xticklabels(["CLS"] + [str(i) for i in range(10, T_plus1, 10)])
    ax.set_yticks([0] + list(range(10, T_plus1, 10)))
    ax.set_yticklabels(["CLS"] + [str(i) for i in range(10, T_plus1, 10)])

    plt.tight_layout()
    plt.savefig("attention_heatmap.png", dpi=150, bbox_inches="tight")
    print("Сохранено: attention_heatmap.png")
    plt.close()


def main():
    print("Инициализация DataModule...")
    dm = LOBDataModule(num_steps=5000, seq_len=64, lob_depth=10, batch_size=32)

    print("Инициализация LOBTransformer...")
    model = LOBTransformer(
        lob_depth=10,
        d_model=128,
        num_heads=4,
        num_layers=4,
    ).to(DEVICE)

    print(f"Параметров в модели: {model.count_parameters():,}")

    plot_regime_dynamics(dm)
    plot_attention_manifold(model, dm)
    print("\nИсследование успешно завершено. Картинки сохранены в директории.")


if __name__ == "__main__":
    main()