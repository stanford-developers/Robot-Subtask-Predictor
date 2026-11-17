import textwrap

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASS_NAMES


def preview_window(dataset, episode_id, end_frame, window_frames, class_names=CLASS_NAMES):
    episode = dataset.episodes[episode_id]
    if not 0 <= episode.labels[end_frame] < len(class_names):
        raise ValueError("Choose a preview endpoint labeled with an active subtask")
    frames = np.maximum(end_frame + np.array([-(window_frames - 1), -(window_frames // 2), 0]), 0)
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    for camera, path in enumerate(episode.video_paths):
        capture = cv2.VideoCapture(str(path))
        try:
            for column, frame in enumerate(frames):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, bgr = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot read frame {frame} from {path}")
                axes[camera, column].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                axes[camera, column].set_title(f"{('Left', 'Right', 'Wrist')[camera]} | {frame / dataset.fps:.2f}s")
                axes[camera, column].axis("off")
        finally:
            capture.release()
    fig.suptitle(f"Episode {episode_id}: final-frame target = {class_names[episode.labels[end_frame]]}")
    fig.tight_layout()
    return fig


def plot_learning_curves(history, best_epoch):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, metric, title in zip(axes, ("loss", "accuracy", "macro_f1"),
                                   ("Weighted cross-entropy", "Accuracy", "Macro F1")):
        for split, label in (("train", "Train"), ("val", "Validation")):
            axis.plot(history["epoch"], history[f"{split}_{metric}"], label=label)
        axis.axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
        axis.set(xlabel="Epoch", ylabel=title)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    return fig


def plot_confusion(confusion, title, class_names=CLASS_NAMES):
    support = confusion.sum(axis=1)
    normalized = np.divide(confusion, support[:, None], out=np.zeros_like(confusion, dtype=float),
                           where=support[:, None] > 0)
    size = max(9, len(class_names) * 0.65)
    fig, axis = plt.subplots(figsize=(size, max(7, size * 0.8)))
    image = axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    labels = [textwrap.fill(name, 30) for name in class_names]
    axis.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
             xlabel="Predicted subtask", ylabel="Actual subtask", title=title)
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
    for actual in range(len(labels)) if len(labels) <= 20 else ():
        for predicted in range(len(labels)):
            axis.text(predicted, actual, f"{confusion[actual, predicted]}\n{normalized[actual, predicted]:.0%}",
                      ha="center", va="center", color="white" if normalized[actual, predicted] > 0.5 else "black")
    fig.colorbar(image, ax=axis, label="Fraction of each actual class")
    fig.tight_layout()
    return fig
