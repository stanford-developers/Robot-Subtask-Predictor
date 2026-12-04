"""Retrieve only the assets referenced by the archived study scenes."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import posixpath
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from .asset_archive import extract_subset, shared_archive
from .settings import ASSET_CACHE, BOWL_MODEL, PACKAGE_ASSETS, ROOT, find_asset


FOLDERS = {
    "fixtures_lightwheel": ("fixtures", "fixtures"),
    "textures": ("textures", "textures"),
    "generative_textures": ("generative_textures", "generative_textures"),
    "objects_lightwheel": ("lightwheel", "objects/lightwheel"),
    "objaverse": ("objaverse", "objects/objaverse"),
    "aigen_objs": ("aigen_objs", "objects/aigen_objs"),
}


def needed_by(episode):
    with gzip.open(episode / "model.xml.gz") as scene:
        tree = ET.parse(scene)
    return {
        posixpath.normpath(name.split("/robocasa/models/assets/", 1)[1])
        for element in tree.iter()
        if (name := element.get("file")) and "/robocasa/models/assets/" in name
    }


def fetch_bowl(link):
    prefix = "objaverse/bowl/bowl_0/"
    with ZipFile(shared_archive(link)) as archive:
        for info in sorted(archive.infolist(), key=lambda item: item.header_offset):
            name = info.filename.removeprefix("./")
            if info.is_dir() or not name.startswith(prefix) or ".." in Path(name).parts:
                continue
            dest = ASSET_CACHE / "objects" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(info))
    if not find_asset(BOWL_MODEL).is_file():
        raise FileNotFoundError(BOWL_MODEL)


def fetch(episodes, registry):
    if not episodes:
        raise ValueError("No archived episodes found. Run prepare_inputs first.")
    names = set().union(*(needed_by(episode) for episode in episodes))
    needed = {name for name in names if not find_asset(name).is_file()}
    if needed or not find_asset(BOWL_MODEL).is_file():
        if registry is None:
            raise ValueError("Install RoboCasa or pass its published asset manifest with --registry.")
        links = json.loads(registry.read_text())
        if not find_asset(BOWL_MODEL).is_file():
            fetch_bowl(links["objaverse"])
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {}
            for key, (source, folder) in FOLDERS.items():
                selected = {name for name in needed if name.startswith(folder + "/")}
                if selected:
                    jobs[key] = pool.submit(extract_subset, ASSET_CACHE, links[key], selected, source, folder)
            for key, job in jobs.items():
                missing = job.result()
                if key == "fixtures_lightwheel" and missing and "fixtures" in links:
                    extract_subset(ASSET_CACHE, links["fixtures"], missing, "fixtures", "fixtures")
    missing = sorted(name for name in names if not find_asset(name).is_file())
    if missing:
        raise FileNotFoundError(f"{len(missing)} scene assets are unavailable. First: {missing[0]}")
    print(f"{len(names)} scene assets and the bowl are available.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="*")
    parser.add_argument("--registry", type=Path, default=PACKAGE_ASSETS / "box_links/box_links_assets.json" if PACKAGE_ASSETS else None)
    args = parser.parse_args()
    episodes = args.episodes or sorted(path.parent for path in (ROOT / "episodes").glob("*/*/model.xml.gz"))
    fetch(episodes, args.registry)
