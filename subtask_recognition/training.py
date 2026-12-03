import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from .data import CLASS_NAMES
from .model import TemporalSubtaskClassifier


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    hidden_size: int = 128
    gru_layers: int = 1
    dropout: float = 0.20
    gradient_clip_norm: float = 1.0
    patience: int = 5
    min_f1_improvement: float = 1e-4
    seed: int = 42

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.hidden_size, self.gru_layers, self.patience) < 1:
            raise ValueError("Epochs, batch size, model dimensions, and patience must be positive")
        if (self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip_norm <= 0
                or not 0 <= self.dropout < 1 or self.min_f1_improvement < 0):
            raise ValueError("Invalid optimizer, dropout, or early-stopping settings")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics_from_confusion(confusion):
    confusion = np.asarray(confusion, dtype=np.int64)
    tp = np.diag(confusion).astype(float)
    actual, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros_like(tp), where=(actual + predicted) > 0)
    return dict(accuracy=float(tp.sum() / max(1, confusion.sum())), macro_f1=float(f1.mean()),
                precision=precision, recall=recall, per_class_f1=f1, support=actual)


def run_epoch(model, loader, weights, device, optimizer=None, gradient_clip_norm=1.0, description="Validation"):
    training = optimizer is not None
    model.train(training)
    weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="sum")
    n_classes = len(weights)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    total_loss, total_weight = 0.0, 0.0
    rows = []
    for batch in tqdm(loader, desc=description, leave=False):
        features, labels = batch["features"].to(device), batch["label"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(features)
            loss_sum = criterion(logits, labels)
            weight_sum = weights[labels].sum()
            loss = loss_sum / weight_sum
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training or evaluation loss")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
        total_loss += loss_sum.detach().item()
        total_weight += weight_sum.detach().item()
        actual = labels.detach().cpu().numpy()
        predictions = logits.detach().argmax(dim=1).cpu().numpy()
        confusion += np.bincount(actual * n_classes + predictions,
                                 minlength=n_classes * n_classes).reshape(n_classes, n_classes)
        if not training:
            probabilities = logits.detach().softmax(dim=1).cpu().numpy()
            for index in range(len(actual)):
                rows.append(dict(episode_id=int(batch["episode_id"][index]),
                                 end_frame=int(batch["end_frame"][index]),
                                 actual=int(actual[index]), predicted=int(predictions[index]),
                                 **{f"probability_{c}": float(probabilities[index, c]) for c in range(n_classes)}))
    if total_weight == 0:
        raise ValueError("Cannot evaluate an empty loader")
    return dict(loss=total_loss / total_weight, confusion_matrix=confusion,
                predictions=pd.DataFrame(rows), **metrics_from_confusion(confusion))


def load_temporal_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TemporalSubtaskClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def load_matching_checkpoint(path, experiment, device="cpu", model_config=None):
    model, checkpoint = load_temporal_checkpoint(path, device)
    saved = checkpoint["run_config"]
    keys = ("frames_per_window", "effective_stride_seconds", "fps", "camera_keys", "class_names", "smoke_test")
    for key in keys:
        if saved.get(key) != experiment.get(key):
            raise ValueError(f"Checkpoint {key} does not match this experiment; restore its settings or train a fresh model")
    if (("label_policy" in saved or "label_policy" in experiment)
            and saved.get("label_policy") != experiment.get("label_policy")):
        raise ValueError("Checkpoint label normalization policy does not match this experiment")
    saved_labels = {int(k): int(v) for k, v in saved["raw_to_class"].items()}
    expected_labels = {int(k): int(v) for k, v in experiment["raw_to_class"].items()}
    if saved_labels != expected_labels:
        raise ValueError("Checkpoint labels do not match this dataset")
    for name, ids in experiment["episode_ids"].items():
        saved_ids = saved["episode_ids"].get(name, saved["episode_ids"].get("reserved_test") if name == "test" else None)
        if saved_ids is None or sorted(saved_ids) != sorted(ids):
            raise ValueError(f"Checkpoint {name} episodes do not match this split")
    for key in ("dataset_id", "dataset_fingerprint", "selected_tasks", "task_raw_to_class", "feature_cache_keys"):
        if key in saved and saved[key] != experiment.get(key):
            raise ValueError(f"Checkpoint {key} does not match this dataset")
    if model_config is not None and checkpoint["model_config"] != model_config:
        raise ValueError("Checkpoint model dimensions do not match the current training settings")
    return model, checkpoint


def fit_temporal_model(train_loader, val_loader, weights, config, experiment, runs_dir, device):
    class_names = experiment.get("class_names", CLASS_NAMES)
    if len(weights) != len(class_names) or not torch.all(torch.isfinite(weights) & (weights > 0)):
        raise ValueError("Provide positive training-derived weights for every class")
    seed_everything(config.seed)
    if train_loader.generator is not None:
        train_loader.generator.manual_seed(config.seed)
    model_config = dict(input_size=1536, hidden_size=config.hidden_size, num_layers=config.gru_layers,
                        num_classes=len(class_names), dropout=config.dropout)
    model = TemporalSubtaskClassifier(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    dataset_id = experiment["dataset_id"]
    if not dataset_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in dataset_id):
        raise ValueError("Use a simple dataset identifier")
    mode = "_smoke" if experiment.get("smoke_test") else ""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path(runs_dir).expanduser().resolve() / f"{dataset_id}{mode}_{run_id}"
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint_path = directory / "best_model.pt"
    run_config = dict(experiment, training=asdict(config), model=model_config,
                      class_weights=weights.tolist(), device=str(device))
    (directory / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    history, best_f1, stale = [], -1.0, 0
    print("Run directory:", directory)
    for epoch in range(1, config.epochs + 1):
        start = perf_counter()
        train = run_epoch(model, train_loader, weights, device, optimizer, config.gradient_clip_norm,
                          description=f"Epoch {epoch}: train")
        val = run_epoch(model, val_loader, weights, device, description=f"Epoch {epoch}: validation")
        record = dict(epoch=epoch, seconds=perf_counter() - start)
        for prefix, metrics in (("train", train), ("val", val)):
            record.update({f"{prefix}_{key}": metrics[key] for key in ("loss", "accuracy", "macro_f1")})
        history.append(record)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        improved = val["macro_f1"] > best_f1 + config.min_f1_improvement
        if improved:
            best_f1, stale = val["macro_f1"], 0
            checkpoint = dict(format_version=1, model_config=model_config, run_config=run_config, epoch=epoch,
                              model_state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                              validation_metrics={k: val[k] for k in ("loss", "accuracy", "macro_f1")},
                              validation_confusion=torch.from_numpy(val["confusion_matrix"]))
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
        else:
            stale += 1
        print(f"Epoch {epoch:02d} | loss {train['loss']:.4f}/{val['loss']:.4f} | "
              f"accuracy {train['accuracy']:.3f}/{val['accuracy']:.3f} | "
              f"macro F1 {train['macro_f1']:.3f}/{val['macro_f1']:.3f}"
              + (" | saved best" if improved else ""))
        if stale >= config.patience:
            print(f"Early stopping after {config.patience} epochs without validation F1 improvement")
            break
    best_model, checkpoint = load_temporal_checkpoint(checkpoint_path, device)
    print(f"Selected epoch {checkpoint['epoch']}; test data has not been evaluated")
    return best_model, pd.DataFrame(history), checkpoint_path


def save_evaluation(metrics, directory, split, class_names=CLASS_NAMES):
    if split not in ("val", "test"):
        raise ValueError("Evaluation split must be val or test")
    directory = Path(directory)
    report = pd.DataFrame(dict(subtask=class_names, precision=metrics["precision"], recall=metrics["recall"],
                               f1=metrics["per_class_f1"], support=metrics["support"]))
    summary = {key: metrics[key] for key in ("loss", "accuracy", "macro_f1")}
    summary["windows"] = int(metrics["support"].sum())
    summary["confusion_matrix"] = metrics["confusion_matrix"].tolist()
    (directory / f"{split}_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    report.to_csv(directory / f"{split}_per_class.csv", index=False)
    metrics["predictions"].to_csv(directory / f"{split}_predictions.csv", index=False)
    return report
