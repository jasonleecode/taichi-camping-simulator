"""Bake the credited glTF from license.txt into the woodland render format."""

from pathlib import Path
from collections import defaultdict

import fast_simplification
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def bake(path):
    scene = trimesh.load_scene(path)
    out = defaultdict(list)
    offset = 0
    for node in scene.graph.nodes_geometry:
        matrix, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(matrix)
        material = mesh.visual.material
        src = mesh.vertices
        # Merge subpixel details (especially grille and tread) before decimation.
        _, group = np.unique(
            np.round(src / 0.010).astype(int), axis=0, return_inverse=True
        )
        counts = np.bincount(group)
        pts = np.stack([np.bincount(group, weights=c) / counts for c in src.T], axis=1)
        faces = group[mesh.faces]
        faces = faces[
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 0] != faces[:, 2])
        ]
        if not len(faces):
            continue
        target = min(len(faces), max(32, round(len(faces) * 0.23)))
        pts, faces = fast_simplification.simplify(
            pts, faces.astype("i4"), target_count=target
        )
        if not len(faces):
            continue
        idx = cKDTree(src).query(pts)[1]
        color = material.baseColorFactor
        factor = (
            np.ones(3)
            if color is None
            else (np.asarray(color[:3]) / 255.0) ** (1 / 2.2)
        )
        colors = np.tile(factor, (len(pts), 1))
        if material.baseColorTexture is not None:
            image = np.asarray(material.baseColorTexture.convert("RGB"))
            uv = mesh.visual.uv[idx] % 1.0
            colors *= (
                image[
                    ((1 - uv[:, 1]) * image.shape[0]).astype(int) % image.shape[0],
                    (uv[:, 0] * image.shape[1]).astype(int),
                ]
                / 255.0
            )
        kind = (
            1
            if material.name in ("Glass_-_Tinted", "Material.003")
            else int(material.name.startswith("Car_Paint")) * 2
        )
        out["vertices"].append(pts.astype("f4"))
        out["normals"].append(mesh.vertex_normals[idx].astype("f4"))
        out["colors"].append(colors.astype("f4"))
        out["faces"].append((faces + offset).astype("i4"))
        out["finish"].append(np.full(len(pts), kind, np.uint8))
        offset += len(pts)
    result = {k: np.concatenate(v) for k, v in out.items()}
    p = result["vertices"]
    center = (p.max(0) + p.min(0)) / 2
    center[1] = p[:, 1].min()
    p -= center
    p *= 3.68 / np.ptp(p[:, 2])
    np.savez_compressed(path.with_name("camp_jimny.npz"), **result)
    print(len(p), "vertices,", len(result["faces"]), "faces")


if __name__ == "__main__":
    bake(Path(__file__).with_name("scene.gltf"))
