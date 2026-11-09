import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from download_preparecoffee import CAMERAS


class FeatureCache:
    def __init__(self, dataset, dataset_id, directory, encoder, transform, weights_name, device,
                 batch_size=16, legacy_directory=None):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", dataset_id) or batch_size < 1:
            raise ValueError("Use a simple dataset identifier and a positive image batch size")
        self.dataset = dataset
        self.encoder = encoder
        self.transform = transform
        self.device = device
        self.batch_size = batch_size
        metadata = b"".join((dataset.root / "meta" / name).read_bytes()
                            for name in ("info.json", "tasks.jsonl", "episodes.jsonl"))
        self.spec = dict(format_version=1, dataset_id=dataset_id,
                         dataset_fingerprint=hashlib.sha256(metadata).hexdigest(),
                         encoder=weights_name, preprocessing=str(transform), camera_keys=list(CAMERAS),
                         features_per_camera=512, dtype="float16", torch_version=str(torch.__version__),
                         torchvision_version=importlib.metadata.version("torchvision"))
        self.key = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode()).hexdigest()[:16]
        self.directory = Path(directory).expanduser().resolve() / dataset_id / self.key
        self.legacy_spec = {key: value for key, value in self.spec.items()
                            if key not in ("dataset_id", "dataset_fingerprint")}
        self.legacy_directory = None
        if legacy_directory is not None:
            if dataset_id != "preparecoffee_pretrain":
                raise ValueError("Legacy caches are supported only for the original pretraining dataset")
            legacy_key = hashlib.sha256(json.dumps(self.legacy_spec, sort_keys=True).encode()).hexdigest()[:16]
            self.legacy_directory = Path(legacy_directory).expanduser().resolve() / legacy_key

    def paths(self, episode_id):
        stem = self.directory / f"episode_{episode_id:06d}"
        return stem.with_suffix(".npy"), stem.with_suffix(".json")

    def metadata(self, episode_id):
        episode = self.dataset.episodes[episode_id]
        return dict(spec=self.spec, episode_id=int(episode_id), frame_count=len(episode.labels),
                    videos=[dict(path=path.relative_to(self.dataset.root).as_posix(),
                                 bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
                            for path in episode.video_paths])

    def is_valid(self, episode_id):
        data_path, metadata_path = self.paths(episode_id)
        try:
            if json.loads(metadata_path.read_text()) != self.metadata(episode_id):
                return False
            return self.valid_array(data_path, episode_id)
        except (OSError, ValueError, EOFError):
            return False

    def valid_array(self, path, episode_id):
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        return (values.shape == (len(self.dataset.episodes[episode_id].labels), 512 * len(CAMERAS))
                and values.dtype == np.float16 and bool(np.isfinite(values).all()))

    def legacy_path(self, episode_id):
        if self.legacy_directory is None:
            return None
        data_path = self.legacy_directory / f"episode_{episode_id:06d}.npy"
        metadata_path = data_path.with_suffix(".json")
        expected = self.metadata(episode_id)
        expected["encoder"] = self.legacy_spec
        expected["fps"] = self.dataset.fps
        del expected["spec"]
        try:
            if (json.loads(metadata_path.read_text()) == expected
                    and self.valid_array(data_path, episode_id)):
                return data_path
        except (OSError, ValueError, EOFError):
            pass
        return None

    @torch.inference_mode()
    def extract(self, episode_id, progress):
        episode = self.dataset.episodes[episode_id]
        n_frames = len(episode.labels)
        data_path, metadata_path = self.paths(episode_id)
        partial = data_path.with_suffix(".partial.npy")
        values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float16,
                                         shape=(n_frames, 512 * len(CAMERAS)))
        self.encoder.eval()
        try:
            for camera_index, path in enumerate(episode.video_paths):
                capture = cv2.VideoCapture(str(path))
                try:
                    if not capture.isOpened():
                        raise RuntimeError(f"Cannot open {path}")
                    for start in range(0, n_frames, self.batch_size):
                        stop = min(start + self.batch_size, n_frames)
                        images = []
                        for frame_id in range(start, stop):
                            ok, bgr = capture.read()
                            if not ok:
                                raise RuntimeError(f"Cannot decode frame {frame_id} in {path}")
                            images.append(self.transform(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
                        encoded = self.encoder(torch.stack(images).to(self.device)).cpu().numpy().astype(np.float16)
                        if not np.isfinite(encoded).all():
                            raise RuntimeError("Encoder produced non-finite features")
                        values[start:stop, camera_index * 512:(camera_index + 1) * 512] = encoded
                        progress.update(stop - start)
                finally:
                    capture.release()
            values.flush()
        finally:
            del values
        partial.replace(data_path)
        temporary = metadata_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.metadata(episode_id), indent=2) + "\n")
        temporary.replace(metadata_path)

    def prepare(self, episode_ids):
        if any(parameter.requires_grad for parameter in self.encoder.parameters()):
            raise ValueError("Freeze the image encoder before extracting features")
        ids = sorted(set(int(value) for value in episode_ids))
        self.directory.mkdir(parents=True, exist_ok=True)
        total_frames = sum(len(self.dataset.episodes[eid].labels) for eid in ids)
        print(f"Cache: {self.directory}\nEpisodes: {len(ids)} | Features: {total_frames * 1536 * 2 / 1_000_000:.1f} MB")
        reused, legacy_reused, paths = 0, 0, {}
        with tqdm(total=total_frames * len(CAMERAS), desc="Frozen feature extraction", unit="image") as progress:
            for episode_id in ids:
                progress.set_postfix(episode=episode_id, refresh=False)
                if self.is_valid(episode_id):
                    reused += 1
                    paths[episode_id] = self.paths(episode_id)[0]
                    progress.update(len(self.dataset.episodes[episode_id].labels) * len(CAMERAS))
                elif (legacy_path := self.legacy_path(episode_id)) is not None:
                    reused += 1
                    legacy_reused += 1
                    paths[episode_id] = legacy_path
                    progress.update(len(self.dataset.episodes[episode_id].labels) * len(CAMERAS))
                else:
                    self.extract(episode_id, progress)
                    paths[episode_id] = self.paths(episode_id)[0]
        print(f"Ready: {reused} reused, {len(ids) - reused} newly extracted episodes")
        if legacy_reused:
            print(f"Reused {legacy_reused} original pretraining cache files in place")
        return paths
