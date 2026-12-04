"""Render matched clean and bowl views from an archived PrepareCoffee trajectory."""

import argparse
from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import mujoco
import numpy as np
import robocasa
from robosuite.models.grippers.panda_gripper import PandaGripper
from robosuite.utils.binding_utils import MjSim
from robosuite.utils.sim_utils import check_contact

from .insert_bowl import COUNTER_POSITION, PROP_PREFIX, add_prop
from .settings import BOWL_MODEL, find_asset


CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
CROP_MARGIN = 16
FPS = 20
RESOLUTION = 256


def load_xml(episode):
    metadata = json.loads((episode / "ep_meta.json").read_text())
    with gzip.open(episode / "model.xml.gz", "rt") as source:
        xml = source.read()
    kitchen = robocasa.PrepareCoffee.__new__(robocasa.PrepareCoffee)
    kitchen._cam_configs = metadata["cam_configs"]
    kitchen.generative_textures = False
    scene = ET.fromstring(kitchen.edit_model_xml(xml))
    package_assets = Path(robocasa.__file__).parent / "models" / "assets"
    missing = []
    for asset in scene.find("asset"):
        if not asset.get("file"):
            continue
        path = Path(os.path.normpath(asset.get("file")))
        if path.is_relative_to(package_assets):
            relative = path.relative_to(package_assets)
            path = find_asset(relative)
            asset.set("file", str(path))
        if not path.is_file():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} assets: {missing[0]}")
    return scene, metadata


def state_at(sim, state):
    sim.set_state_from_flattened(state)
    sim.forward()


def projected_in_crop(point, origins, rotations, fovy):
    local = np.einsum("...ji,...j->...i", rotations, point - origins)
    depth = -local[..., 2]
    focal = (RESOLUTION / 2) / np.tan(np.deg2rad(fovy / 2))
    image = np.divide(focal[..., None] * local[..., :2], depth[..., None],
                      out=np.full_like(local[..., :2], np.inf), where=depth[..., None] > 0.18)
    return (np.abs(image) <= RESOLUTION / 2 - CROP_MARGIN - 8).all(axis=-1)


def place_on_counter(sim, states, coffee, layout):
    model, data = sim.model._model, sim.data._data
    state_at(sim, states[0])
    machine = data.xpos[model.body(f"{coffee}_main").id].copy()
    surface_candidates = []
    for i in range(model.ngeom):
        geom = model.geom(i)
        if "counter" not in geom.name or "_top" not in geom.name or not geom.name.endswith("_visual"):
            continue
        if int(geom.type[0]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            continue
        rotation = data.geom_xmat[i].reshape(3, 3)
        if rotation[2, 2] < 0.99:
            continue
        x_extent, y_extent, z_extent = geom.size
        for dx in np.arange(-x_extent + .10, x_extent - .085, .13):
            for dy in np.arange(-y_extent + .10, y_extent - .085, .13):
                point = data.geom_xpos[i] + rotation @ [dx, dy, z_extent]
                distance = np.linalg.norm(point[:2] - machine[:2])
                if .30 <= distance <= 2.25:
                    surface_candidates.append((point, distance))
    visible_groups = np.array([0, 1, 1, 1, 1, 0], dtype=np.uint8)
    ray_id = np.zeros(1, dtype=np.int32)
    down = np.array([0., 0., -1.])

    def clear_surface(point):
        for ox, oy in ((0, 0), (.075, 0), (-.075, 0), (0, .075), (0, -.075)):
            start = point + [ox, oy, .14]
            depth = mujoco.mj_ray(model, data, start, down, visible_groups, True, -1, ray_id)
            if not .128 <= depth <= .152:
                return False
        return True

    if layout == 9:
        pilot = np.array(COUNTER_POSITION)
        if clear_surface(pilot):
            return pilot

    candidates = [(p, d) for p, d in surface_candidates if clear_surface(p)]
    if not candidates:
        raise ValueError("No clear archived countertop could be found near the coffee machine")

    cids = [model.camera(name).id for name in CAMERAS]
    check_frames = np.unique(np.linspace(0, len(states) - 1, 18, dtype=int))
    origins, rotations, gripper_path = [], [], []
    for frame in check_frames:
        state_at(sim, states[frame])
        origins.append(data.cam_xpos[cids].copy())
        rotations.append(data.cam_xmat[cids].reshape(len(cids), 3, 3).copy())
        gripper_path.append(data.site_xpos[model.site("gripper0_right_grip_site").id].copy())
    origins, rotations = np.array(origins), np.array(rotations)
    gripper_path = np.array(gripper_path)
    ranked = []
    for point, distance in candidates:
        center = point + [0, 0, .05]
        if np.min(np.linalg.norm(gripper_path - center, axis=1)) < .20:
            continue
        projected = projected_in_crop(center, origins, rotations, model.cam_fovy[cids])
        score = 2 * projected.any(axis=1).sum() + .25 * projected[:, 0].sum() - abs(distance - .55)
        if projected.any():
            ranked.append((float(score), point, projected))

    best = None
    for _, point, projected in sorted(ranked, key=lambda row: row[0], reverse=True)[:14]:
        visible = np.zeros_like(projected)
        center = point + [0, 0, .055]
        for index, frame in enumerate(check_frames):
            if not projected[index].any():
                continue
            state_at(sim, states[frame])
            for camera, origin in enumerate(origins[index]):
                if not projected[index, camera]:
                    continue
                ray = center - origin
                distance = np.linalg.norm(ray)
                hit = mujoco.mj_ray(model, data, origin, ray / distance, visible_groups, True, -1, ray_id)
                visible[index, camera] = hit < 0 or hit > distance - .015
        count = int(visible.any(axis=1).sum())
        if best is None or count > best[0]:
            best = count, point
        if count == len(check_frames):
            break
    if best is None or best[0] < len(check_frames) * .25:
        raise ValueError("No clear bowl placement was visible in at least 25% of sampled frames")
    return best[1]


def render_pair(episode, output, limit=None):
    scene, metadata = load_xml(episode)
    with np.load(episode / "states.npz") as source:
        states = source["states"]
    labels = json.loads((episode / "labels.json").read_text())
    if len(states) != len(labels):
        raise ValueError(f"{len(states)} recorded states for {len(labels)} annotation rows")
    coffee = metadata["fixture_refs"]["coffee_machine"]
    clean = MjSim.from_xml_string(ET.tostring(scene, encoding="unicode"))
    anchor = place_on_counter(clean, states, coffee, int(metadata["layout_id"]))
    clean_model = clean.model._model
    add_prop(scene, find_asset(BOWL_MODEL))
    for geom in scene.findall("./worldbody/geom"):
        if geom.get("name", "").startswith(PROP_PREFIX):
            position = np.fromstring(geom.get("pos"), sep=" ") + (anchor - np.array(COUNTER_POSITION))
            geom.set("pos", " ".join(f"{v:.9g}" for v in position))
            geom.set("group", "5")
    sim = MjSim.from_xml_string(ET.tostring(scene, encoding="unicode"))
    model, data = sim.model._model, sim.data._data
    if (model.nq, model.nv) != (clean_model.nq, clean_model.nv):
        raise ValueError("The bowl changed the archived simulator state dimensions")
    prop_ids = [i for i in range(model.ngeom) if model.geom(i).name.startswith(PROP_PREFIX)]
    assert prop_ids and not model.geom_contype[prop_ids].any() and not model.geom_conaffinity[prop_ids].any()
    states = states[:limit]
    for name in CAMERAS:
        cam = model.camera(name)
        orig = clean_model.camera(name)
        np.testing.assert_array_equal(cam.pos, orig.pos)
        np.testing.assert_array_equal(cam.quat, orig.quat)
        np.testing.assert_array_equal(cam.fovy, orig.fovy)
    for name in ("gripper0_right_grip_site", "gripper0_right_grip_site_cylinder"):
        model.site(name).rgba[3] = 0
    liquid = [model.site(i) for i in range(model.nsite) if model.site(i).name.startswith(f"{coffee}_coffee_liquid")]
    buttons = [model.geom(i).name for i in range(model.ngeom) if model.geom(i).name.startswith(f"{coffee}_start_button")]
    gripper, running = PandaGripper(idn="0_right"), False
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    crop = slice(CROP_MARGIN, RESOLUTION - CROP_MARGIN)
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    visible = {}

    output.mkdir(parents=True, exist_ok=True)
    print(f"{episode.name}: {len(states)} states, bowl anchor {anchor}", flush=True)
    with ExitStack() as stack:
        renderer = stack.enter_context(mujoco.Renderer(model, height=RESOLUTION, width=RESOLUTION, max_geom=10000))
        writers = {}
        for condition in ("clean", "bowl"):
            folder = output / condition
            folder.mkdir(exist_ok=True)
            for camera in CAMERAS:
                writers[condition, camera] = stack.enter_context(imageio.get_writer(
                    folder / f"{camera}.mp4", fps=FPS, codec="libx264", quality=9, macro_block_size=1,
                    ffmpeg_log_level="error", output_params=["-threads", "1"],
                ))
        for index, state in enumerate(states):
            state_at(sim, state)
            running = running or check_contact(sim, gripper, buttons)
            for site in liquid:
                site.rgba[3] = float(running)
            if index % 10 == 0 or index == len(states) - 1:
                visible[index] = []
            for camera in CAMERAS:
                for condition in ("clean", "bowl"):
                    options.geomgroup[5] = condition == "bowl"
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    writers[condition, camera].append_data(renderer.render())
                if index in visible:
                    renderer.enable_segmentation_rendering()
                    segment = renderer.render()[crop, crop]
                    renderer.disable_segmentation_rendering()
                    pixels = np.isin(segment[..., 0], prop_ids) & (segment[..., 1] == geom_type)
                    visible[index].append(int(pixels.sum()))
            if index % 100 == 0 or index == len(states) - 1:
                print(f"{episode.name}: {index + 1}/{len(states)} states rendered", flush=True)
    completed = dict(frames=len(states), anchor=anchor.tolist(), crop_pixels=visible)
    tmp = output / "complete.json.tmp"
    tmp.write_text(json.dumps(completed))
    tmp.replace(output / "complete.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    render_pair(args.episode, args.output, args.limit)
