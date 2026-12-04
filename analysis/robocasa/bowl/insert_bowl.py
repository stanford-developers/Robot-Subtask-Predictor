"""Insert the archived bowl as stationary, non-colliding visual geometry."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

PROP_PREFIX = "experiment_prop_"
COUNTER_POSITION = (1.03, -0.52, 0.920)


def _text(values):
    return " ".join(f"{value:.9g}" for value in values)


def _mesh_vertices(path, mesh):
    with path.open() as stream:
        points = np.array([line.split()[1:4] for line in stream if line.startswith("v ")], dtype=float)
    scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
    assert np.allclose(scale, scale[0])
    if "refquat" in mesh.attrib:
        quat = np.fromstring(mesh.get("refquat"), sep=" ")
        points = Rotation.from_quat(np.roll(quat, -1)).inv().apply(points)
    return points * scale


def add_prop(scene, model_file, angle_degrees=0):
    source = ET.parse(model_file).getroot()
    object_body = source.find("./worldbody/body/body[@name='object']")
    if set(object_body.attrib) != {"name"} or source.find("./worldbody/body").attrib:
        raise ValueError(f"Unexpected local transform in {model_file}")

    assets = scene.find("asset")
    worldbody = scene.find("worldbody")
    bottom = float("inf")
    names_by_tag = {}
    geom_meshes = []

    def copy_asset(tag, name):
        source_asset = source.find(f"./asset/{tag}[@name='{name}']")
        if source_asset is None:
            raise ValueError(f"Missing {tag} {name} in {model_file}")
        if (tag, name) not in names_by_tag:
            names_by_tag[tag, name] = PROP_PREFIX + name
            attrs = dict(source_asset.attrib, name=names_by_tag[tag, name])
            if (filename := attrs.get("file")) is not None:
                attrs["file"] = str((model_file.parent / filename).resolve(strict=True))
            if (texture_name := attrs.get("texture")) is not None:
                attrs["texture"] = copy_asset("texture", texture_name)
            ET.SubElement(assets, tag, attrs)
        return names_by_tag[tag, name]

    for geom in object_body.findall("geom"):
        source_mesh = source.find(f"./asset/mesh[@name='{geom.get('mesh')}']")
        if source_mesh is None or not source_mesh.get("file", "").startswith("visual/"):
            continue
        if {"pos", "quat", "axisangle", "euler", "xyaxes", "zaxis"} & geom.attrib.keys():
            raise ValueError(f"Unexpected mesh transform in {model_file}")
        mesh_path = model_file.parent / source_mesh.get("file")
        bottom = min(bottom, float(_mesh_vertices(mesh_path, source_mesh)[:, 2].min()))
        geom_meshes.append((copy_asset("mesh", geom.get("mesh")), copy_asset("material", geom.get("material"))))

    if not geom_meshes:
        raise ValueError(f"No visual mesh in {model_file}")
    position = (COUNTER_POSITION[0], COUNTER_POSITION[1], COUNTER_POSITION[2] - bottom + 0.0005)
    half_angle = np.deg2rad(angle_degrees) / 2
    for index, (mesh, material) in enumerate(geom_meshes):
        ET.SubElement(
            worldbody, "geom", name=f"{PROP_PREFIX}geom_{index}", type="mesh",
            mesh=mesh, material=material, pos=_text(position),
            quat=_text([np.cos(half_angle), 0, 0, np.sin(half_angle)]),
            group="1", contype="0", conaffinity="0",
        )
