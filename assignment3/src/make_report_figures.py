import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]  # repository root
RESULTS = ROOT / "assignment3" / "results"
OUT = RESULTS / "curves"
OUT.mkdir(parents=True, exist_ok=True)

m2 = json.loads((RESULTS / "m2_results.json").read_text(encoding="utf-8"))
m3 = json.loads((RESULTS / "m3_results.json").read_text(encoding="utf-8"))
ft = json.loads((RESULTS / "m3_finetune_gmu.json").read_text(encoding="utf-8"))
genres = m3["genres"]

# ---------------------------------------------------------------- figure 1
fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9))

ax = axes[0]
curves = {
    "Image-only ResNet-50": m3["history"]["image"]["val_macro_f1"],
    "Text-only BERT": m3["history"]["text"]["val_macro_f1"],
    "Simple fusion": m3["history"]["simple_fusion"]["val_macro_f1"],
    "GMU (no dropout)": m3["history"]["gmu_no_dropout"]["val_macro_f1"],
    "GMU + modality dropout": m3["history"]["gmu_dropout"]["val_macro_f1"],
}
for label, values in curves.items():
    ax.plot(range(1, len(values) + 1), values, marker="o", markersize=2.6, linewidth=1.4, label=label)
for label, key in (("Text-only BERT", "text"), ("GMU (no dropout)", "gmu_no_dropout"),
                   ("GMU + modality dropout", "gmu_dropout"), ("Simple fusion", "simple_fusion"),
                   ("Image-only ResNet-50", "image")):
    best = m3["history"][key]["best_epoch"]
    ax.plot([best], [m3["history"][key]["val_macro_f1"][best - 1]], marker="*", markersize=10,
            color="black", zorder=5)
ax.set_xlabel("Epoch")
ax.set_ylabel("Dev macro-$F_1$")
ax.set_title("(a) Dev macro-$F_1$ per epoch (stars = selected checkpoint)")
ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)
ax.grid(alpha=0.3)

ax = axes[1]
# solid = train, dashed = dev; one colour per model
loss_series = [
    ("Image-only", m3["history"]["image"], "#1f77b4"),
    ("Text-only", m3["history"]["text"], "#ff7f0e"),
    ("GMU", m3["history"]["gmu_no_dropout"], "#2ca02c"),
]
loss_handles, loss_labels = [], []
for name, hist, color in loss_series:
    epochs = np.arange(1, len(hist["train_loss"]) + 1)
    ax.plot(epochs, hist["train_loss"], color=color, linestyle="-", linewidth=1.7,
            marker="o", markersize=2.5, markeredgewidth=0, zorder=3)
    ax.plot(epochs, hist["val_loss"], color=color, linestyle="--", linewidth=1.7,
            marker="s", markersize=2.3, markeredgewidth=0, zorder=3)
    loss_handles += [
        Line2D([], [], color=color, linestyle="-", linewidth=2.0, marker="o", markersize=3.2),
        Line2D([], [], color=color, linestyle="--", linewidth=2.0, marker="s", markersize=3.0),
    ]
    loss_labels += [f"{name} train", f"{name} dev"]

ax.set_xlabel("Epoch")
ax.set_ylabel("BCE loss")
ax.set_title("(b) Loss trajectories (solid: train, dashed: dev)")
ax.set_xlim(0.4, 30.6)
ax.set_ylim(0.05, 0.42)
ax.grid(alpha=0.3)
ax.legend(loss_handles, loss_labels, loc="upper right", ncol=2, fontsize=7,
          framealpha=0.95, handlelength=1.6, columnspacing=0.9, labelspacing=0.25)
fig.tight_layout()
fig.savefig(OUT / "a3_training_curves.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- figure 2
targets = np.load(RESULTS / "m3_predictions.npz")["targets"]
support = targets.sum(axis=0).astype(int)
order = np.argsort(-support)
text_f1 = np.array(m3["per_class_f1"]["text_only"])
gmu_f1 = np.array(m3["per_class_f1"]["gmu_no_dropout"])
img_f1 = np.array(m3["per_class_f1"]["image_only"])

fig, ax = plt.subplots(figsize=(11.4, 4.0))
x = np.arange(len(genres))
w = 0.27
ax.bar(x - w, img_f1[order], w, label="Image-only ResNet-50")
ax.bar(x, text_f1[order], w, label="Text-only BERT")
ax.bar(x + w, gmu_f1[order], w, label="GMU (no dropout)")
ax.set_xticks(x)
ax.set_xticklabels([f"{genres[i]}\n({support[i]})" for i in order], rotation=90, fontsize=7)
ax.set_ylabel("Test $F_1$")
ax.set_title("Per-class test $F_1$ per model, sorted by test support (class counts below names)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "a3_per_class_f1.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- figure 3
configs = ["gmu_no_dropout", "gmu_dropout"]
labels = ["GMU\n(no dropout)", "GMU +\nmodality dropout"]
metrics = ["macro_f1", "micro_f1", "exact_match"]
metric_labels = ["macro-$F_1$", "micro-$F_1$", "exact match"]

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
for ax, metric, metric_label in zip(axes, metrics, metric_labels):
    full = [m3["results"][3 + i][f"test_{metric}"] for i in range(2)]
    drop_img = [m3["gmu_missing_metrics"][c]["image"][metric] for c in configs]
    drop_txt = [m3["gmu_missing_metrics"][c]["text"][metric] for c in configs]
    x = np.arange(len(configs))
    w = 0.26
    ax.bar(x - w, full, w, label="Both modalities")
    ax.bar(x, drop_img, w, label="Image dropped")
    ax.bar(x + w, drop_txt, w, label="Text dropped")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(metric_label)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=7.5)
fig.suptitle("Missing-modality robustness of the two frozen-encoder GMU variants (test split)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "a3_missing_modality.png", dpi=200)
plt.close(fig)

print("wrote:")
for name in ("a3_training_curves.png", "a3_per_class_f1.png", "a3_missing_modality.png"):
    print("  ", OUT / name)

# ------------------------------------------------- figure 4: loss trajectories
C_IMAGE, C_TEXT, C_GMU = "#1f77b4", "#ff7f0e", "#2ca02c"
series = [
    ("Image-only ResNet-50", m3["history"]["image"], C_IMAGE, "10 epochs"),
    ("Text-only BERT", m3["history"]["text"], C_TEXT, "5 epochs"),
    ("GMU (no dropout)", m3["history"]["gmu_no_dropout"], C_GMU, "30 epochs"),
]

fig, ax = plt.subplots(figsize=(10.6, 4.1))

for label, hist, color, budget in series:
    epochs = np.arange(1, len(hist["train_loss"]) + 1)
    ax.plot(epochs, hist["train_loss"], color=color, linestyle="-", linewidth=1.8,
            marker="o", markersize=3.2, markeredgewidth=0, zorder=3)
    ax.plot(epochs, hist["val_loss"], color=color, linestyle="--", linewidth=1.8,
            marker="s", markersize=3.0, markeredgewidth=0, zorder=3)

ax.set_xlabel("Epoch")
ax.set_ylabel("BCE loss")
ax.set_xlim(0.4, 30.6)
ax.set_ylim(0.09, 0.44)
ax.grid(alpha=0.25)

model_handles = [Line2D([], [], color=c, linewidth=2.2) for c in (C_IMAGE, C_TEXT, C_GMU)]
leg_models = ax.legend(model_handles, [s[0] for s in series], loc="upper right",
                       fontsize=8.5, framealpha=0.95, title="Model", title_fontsize=8.5,
                       handlelength=1.6, borderpad=0.5)
ax.add_artist(leg_models)

style_handles = [
    Line2D([], [], color="0.25", linestyle="-", linewidth=2.0, marker="o", markersize=3.5),
    Line2D([], [], color="0.25", linestyle="--", linewidth=2.0, marker="s", markersize=3.5),
]
ax.legend(style_handles, ["train", "dev"], loc="upper center", fontsize=8.5,
          framealpha=0.95, title="Line", title_fontsize=8.5,
          handlelength=1.6, borderpad=0.5, ncol=2,
          bbox_to_anchor=(0.42, 1.0))

fig.tight_layout()
fig.savefig(OUT / "a3_loss_curves.png", dpi=200)
plt.close(fig)

print("  ", OUT / "a3_loss_curves.png")
print()
print("loss values plotted (from results/m3_results.json):")
for label, hist, _, budget in series:
    print(f"  {label}  ({len(hist['train_loss'])} epochs, budget {budget})")
    print(f"    train: {[round(v, 4) for v in hist['train_loss']]}")
    print(f"    dev  : {[round(v, 4) for v in hist['val_loss']]}")
    dev = np.array(hist["val_loss"])
    print(f"    dev-loss minimum at epoch {int(dev.argmin()) + 1} "
          f"({dev.min():.4f});  selected checkpoint = epoch {hist['best_epoch']}")
