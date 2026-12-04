"""Score both replays at shared labeled timestamps with all 14 saved AWS GRUs."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from PIL import Image

from download_preparecoffee import CAMERAS
from subtask_recognition.model import choose_device, load_image_encoder
from subtask_recognition.training import load_temporal_checkpoint

from .settings import CHECKPOINTS, ROOT


CONDITIONS = ("clean", "bowl")
FPS = 20


def load_models():
    meta = json.loads(CHECKPOINTS.read_text())
    models, specs = [], []
    for item in meta:
        path = ROOT / "checkpoints" / item["run"] / "best_model.pt"
        model, checkpoint = load_temporal_checkpoint(path, "cpu")
        config = checkpoint["run_config"]
        assert checkpoint["epoch"] == item["selected_epoch"], path
        assert config["fps"] == FPS and tuple(config["camera_keys"]) == tuple(CAMERAS), path
        assert config["stride_frames"] == item["stride"] * FPS, path
        assert config["frames_per_window"] == item["window"] * FPS, path
        specs.append(config)
        models.append(model.eval())
    assert len(models) == 14 and len({tuple(c["class_names"]) for c in specs}) == 1
    return models, specs


@torch.inference_mode()
def encode_video(path, size, encoder, mean, std, device):
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened(), path
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == size, path
        values = np.empty((size, 512), np.float16)
        for start in range(0, size, 32):
            stop = min(start + 32, size)
            batch = np.empty((stop - start, 224, 224, 3), np.uint8)
            for index in range(stop - start):
                ok, bgr = capture.read()
                assert ok and bgr.shape == (256, 256, 3), path
                batch[index] = bgr[16:240, 16:240, ::-1]
            tensor = torch.from_numpy(batch).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
            normalized = (tensor.div_(255) - mean) / std
            values[start:stop] = encoder(normalized).cpu().numpy().astype(np.float16)
        assert np.isfinite(values).all(), path
    finally:
        capture.release()
    return values


@torch.inference_mode()
def predict(model, frames, features, length):
    device = next(model.parameters()).device
    output = []
    for start in range(0, len(frames), 24):
        ends = frames[start:start + 24]
        indices = np.maximum(0, ends[:, None] - np.arange(length - 1, -1, -1))
        batch = torch.from_numpy(features[indices].astype(np.float32)).to(device)
        output.append(model(batch).softmax(dim=1).cpu().numpy())
    return np.concatenate(output)


def score(episode, replays, result, models, specs, encoder, mean, std, device):
    info = json.loads((replays / "complete.json").read_text())
    labels = json.loads((episode / "labels.json").read_text())[:info["frames"]]
    class_ids = {name: index for index, name in enumerate(specs[0]["class_names"])}
    frame_grid = np.unique(np.r_[np.arange(0, len(labels), 10), len(labels) - 1])
    frames = np.array([i for i in frame_grid if labels[i] != "task complete"])
    target = np.array([class_ids[f"PrepareCoffee: {labels[i]}"] for i in frames])
    visibility = np.array([max(info["crop_pixels"][str(i)]) for i in frames])
    if not len(frames) or np.mean(visibility >= 4) < .25:
        raise ValueError("Bowl visible at fewer than one-quarter of labeled endpoints")
    results, probabilities = [], []
    for condition in CONDITIONS:
        encoded = [encode_video(replays / condition / (camera.split(".")[-1] + ".mp4"),
                                len(labels), encoder, mean, std, device) for camera in CAMERAS]
        features = np.concatenate(encoded, axis=1)
        output = [predict(model, frames, features, spec["frames_per_window"]) for model, spec in zip(models, specs)]
        results.append(np.array([p.argmax(axis=1) for p in output]))
        probabilities.append(np.array([p[np.arange(len(target)), target] for p in output]))
    result.parent.mkdir(exist_ok=True, parents=True)
    temporary = result.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, frames=frames, target=target, visibility=visibility,
                        predicted=np.array(results), true_probability=np.array(probabilities))
    temporary.replace(result)
    print(f"{episode.parent.name}/{episode.name}: scored {len(frames)} paired endpoints", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", nargs=3, type=Path, metavar=("EPISODE", "VIDEOS", "RESULT"))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    device = choose_device()
    models, specs = load_models()
    encoder, transform, name = load_image_encoder(device)
    for config in specs:
        expected = config["encoder"]["PrepareCoffee"]
        assert expected["encoder"] == name and expected["preprocessing"] == str(transform), expected
    reference = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    mean = torch.tensor(transform.mean, device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(transform.std, device=device).reshape(1, 3, 1, 1)
    actual = (torch.from_numpy(reference[16:240, 16:240].copy()).to(device=device, dtype=torch.float32)
              .permute(2, 0, 1).div_(255) - mean[0]) / std[0]
    torch.testing.assert_close(actual.cpu(), transform(Image.fromarray(reference)))
    arguments = (models, specs, encoder, mean, std, device)
    if args.smoke:
        score(*args.smoke, *arguments)
        return
    class_names = specs[0]["class_names"]
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "class-names.json").write_text(json.dumps(class_names) + "\n")
    failed = set()
    while True:
        for marker in sorted((ROOT / "videos").glob("*/*/complete.json")):
            group, name = marker.parent.parent.name, marker.parent.name
            dest = ROOT / "predictions" / group / f"{name}.npz"
            if dest.exists() or dest in failed:
                continue
            try:
                score(ROOT / "episodes" / group / name, marker.parent, dest, *arguments)
            except Exception as error:
                failed.add(dest)
                print(f"{group}/{name}: {error}", flush=True)
        if not args.watch or (ROOT / "rendering-done").exists():
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
