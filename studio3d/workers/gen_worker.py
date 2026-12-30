"""Isolated GPU worker for Pixal3D / Pixal3D MV / TRELLIS.2 3D generation.

Executed as a standalone subprocess inside venv_gen so VRAM is cleanly reclaimed on exit.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image


def build_camera_transforms(view_names: List[str], fov_deg: float, angles: Dict[str, int]) -> Dict[str, Any]:
    angle_rad = math.radians(fov_deg)
    radius = 0.55 / math.tan(angle_rad / 2.0)
    frames = []
    for name in view_names:
        a = math.radians(angles.get(name, 0))
        c, s = math.cos(a), math.sin(a)
        mat = [
            [c, 0.0, s, radius * s],
            [s, 0.0, -c, -radius * c],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        frames.append({"name": name, "file_path": f"{name}.png", "transform_matrix": mat})
    return {"frames": frames, "camera_angle_x": angle_rad, "mesh_scale": 1.0}


def main() -> None:
    payload = json.loads(sys.argv[1])
    repo_dir = Path(payload["repo_dir"])
    out_dir = Path(payload["out_dir"])
    glb_path = Path(payload["glb_path"])
    opt = payload["options"]

    sys.path.insert(0, str(repo_dir))
    import torch  # type: ignore

    engine = opt["engine"]
    print(f"[gen_worker] Loading {engine} on {torch.cuda.get_device_name(0)}...", flush=True)

    # Import Pixal3D / TRELLIS.2 pipeline from pinned repo
    if engine in ("pixal3d_mv", "pixal3d"):
        from pixal3d.pipelines import Pixal3DImageTo3DPipeline  # type: ignore
        import inference_mv as api  # type: ignore

        pipe = Pixal3DImageTo3DPipeline.from_pretrained("TencentARC/Pixal3D")
        pipe.cuda()

        view_names = [k for k in ("front", "right", "back", "left") if (out_dir / f"{k}.png").exists()]
        kwargs = {
            "seed": int(opt["seed"]),
            "return_latent": True,
            "pipeline_type": f"{int(opt['res'])}_cascade",
            "max_num_tokens": int(opt["tokens"]),
        }

        if engine == "pixal3d_mv" and len(view_names) >= 2:
            meta = build_camera_transforms(view_names, float(opt["fov"]), opt.get("mv_angles", {}))
            (out_dir / "transforms.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            views = api.load_views(str(out_dir), rembg=api.make_rembg(pipe))
            api.check_main_view(views)
            meshes, latent = pipe.run_mv(views, **kwargs)
        else:
            front_img = Image.open(out_dir / "front.png").convert("RGBA")
            pre = pipe.preprocess_image(front_img)
            pre.save(out_dir / "preprocessed.png")
            a = math.radians(float(opt["fov"]))
            dist = api.distance_from_fov(a, torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0, 511]), 1.0, 512)
            kwargs["camera_params"] = {
                "camera_angle_x": a,
                "distance": dist["distance_from_x"],
                "mesh_scale": 1.0,
            }
            meshes, latent = pipe.run(pre, preprocess_image=False, **kwargs)

        mesh = meshes[0]
        actual_res = int(latent[-1])
        import o_voxel  # type: ignore

        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=pipe.pbr_attr_layout,
            grid_size=actual_res,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=int(opt["faces"]),
            texture_size=int(opt["tex"]),
            remesh=True,
            remesh_band=1,
            remesh_project=0.0,
            use_tqdm=False,
        )
    elif engine == "trellis2":
        from trellis2.pipelines import Trellis2ImageTo3DPipeline  # type: ignore
        import o_voxel  # type: ignore

        pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        pipe.cuda()
        front_img = Image.open(out_dir / "front.png").convert("RGBA")
        mesh = pipe.run(front_img, seed=int(opt["seed"]))[0]
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=pipe.pbr_attr_layout,
            grid_size=int(opt["res"]),
            decimation_target=int(opt["faces"]),
            texture_size=int(opt["tex"]),
            remesh=True,
            use_tqdm=False,
        )
    else:
        raise ValueError(f"Unsupported engine: {engine}")

    if opt.get("matte") and hasattr(glb, "visual") and hasattr(glb.visual, "material"):
        mat = glb.visual.material
        mat.metallicFactor = 0.0
        mat.roughnessFactor = 1.0
        mat.metallicRoughnessTexture = None

    # Normalize pivot to Y=0 bottom-center & target game height
    bounds = glb.bounds
    height = float(bounds[1][1] - bounds[0][1])
    if height > 1e-6:
        glb.apply_scale(float(opt.get("target_height", 1.80)) / height)
        b = glb.bounds
        glb.apply_translation([-(b[0][0] + b[1][0]) * 0.5, -b[0][1], -(b[0][2] + b[1][2]) * 0.5])

    glb.export(str(glb_path))
    print(f"[gen_worker] Exported {glb_path.name}", flush=True)


if __name__ == "__main__":
    main()
