"""Bake the bundled OBJ into the Taichi scene's indexed, vertex-colored render mesh."""

from collections import defaultdict
from pathlib import Path

import fast_simplification
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


def read_materials(path):
    materials = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "newmtl":
            material = materials[parts[1]] = {}
        elif parts[0] == "Kd":
            material["color"] = np.array(parts[1:4], dtype=float)
        elif parts[0] == "map_Kd":
            material["texture"] = path.parent / parts[1]
    return materials


def bake(path):
    points, normals, uvs = [], [], []
    by_material = defaultdict(list)
    for line in path.open():
        parts = line.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "mtllib":
            materials = read_materials(path.parent / parts[1])
        elif tag == "usemtl":
            material = parts[1]
        elif tag in ("v", "vt", "vn"):
            dest = {"v": points, "vt": uvs, "vn": normals}[tag]
            dest.append(tuple(map(float, parts[1:])))
        elif tag == "f":
            poly = [
                tuple(int(v) - 1 for v in corner.split("/")) for corner in parts[1:]
            ]
            by_material[material].extend(
                (poly[0], a, b) for a, b in zip(poly[1:], poly[2:])
            )
    points, normals, uvs = map(np.asarray, (points, normals, uvs))
    output = defaultdict(list)
    total = sum(map(len, by_material.values()))
    offset = 0
    for name, faces in by_material.items():
        corners = np.asarray(faces)
        # Weld UV and shading seams for geometric decimation, separately per material.
        used, indices = np.unique(corners[:, :, 0], return_inverse=True)
        pts, remap = np.unique(points[used].round(6), axis=0, return_inverse=True)
        tris = remap[indices.reshape(-1, 3)].astype(np.int32)
        count = min(len(tris), max(28, round(32000 * len(tris) / total)))
        verts, faces = fast_simplification.simplify(pts, tris, target_count=count)
        if not len(faces):
            continue
        # Transfer OBJ corner normals and diffuse textures at the retained vertices.
        source = corners.reshape(-1, 3)
        near = cKDTree(points[source[:, 0]]).query(verts)[1]
        attrs = source[near]
        mat = materials[name]
        colors = np.tile(mat["color"], (len(verts), 1))
        if "texture" in mat:
            with Image.open(mat["texture"]) as image:
                pixels = np.asarray(image.convert("RGB"))
            uv = uvs[attrs[:, 1], :2] % 1
            x = (uv[:, 0] * pixels.shape[1]).astype(int)
            y = ((1.0 - uv[:, 1]) * pixels.shape[0]).astype(int) % pixels.shape[0]
            colors = pixels[y, x] / 255.0
        output["vertices"].append(verts.astype("f4"))
        output["normals"].append(normals[attrs[:, 2]].astype("f4"))
        output["colors"].append(colors.astype("f4"))
        output["faces"].append((faces + offset).astype("i4"))
        kind = {
            "Carro_Vidros": 1,
            "Carro_Pintura": 2,
            "Carro_Cromado": 2,
            "Carro_Espelhos": 2,
            "Carro_Roda": 2,
        }.get(name, 0)
        output["finish"].append(np.full(len(verts), kind, np.uint8))
        offset += len(verts)
    np.savez_compressed(
        path.parent / "camp_jimny.npz",
        **{k: np.concatenate(v) for k, v in output.items()},
    )


if __name__ == "__main__":
    bake(next(Path(__file__).parent.glob("*.obj")))
