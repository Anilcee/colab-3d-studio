"""Isolated GPU worker for Pixal3D / Pixal3D MV / TRELLIS.2 3D generation.

Caches only required weights selectively onto persistent Google Drive (and reuses
MyDrive/FrozenTowers3D/models if already downloaded from earlier V3/V4 notebooks!).
"""

from __future__ import annotations

import gc
import shutil
import time
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

PIXAL_MODEL_REVISION = "b0cb2e1b794cab9aa0ac38a95d794a4d9337437f"
TRELLIS_MODEL_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
DINO_MODEL_REVISION = "3c276edd87d6f6e569ff0c4400e086807d0f3881"
BIREFNET_MODEL_REVISION = "ee8863f3d5a45cee9a24359528309b5b8b8ced06"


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


def _resolve_shared_model_dir(models_root: Path, name: str, legacy_name: str | None = None) -> Path:
    """Reuse existing weights from MyDrive/FrozenTowers3D/models if already downloaded."""
    legacy_root = Path("/content/drive/MyDrive/FrozenTowers3D/models")
    cand = legacy_root / (legacy_name or name)
    if cand.is_dir() and any(cand.glob("*.safetensors")):
        print(f"[gen_worker] Mevcut Drive ağırlıkları kullanılıyor: {cand}", flush=True)
        return cand
    target = models_root / name
    target.mkdir(parents=True, exist_ok=True)
    return target


def _valid_weight_file(path: Path) -> bool:
    """Check tensor payload length without reading multi-GB weights into memory."""
    if not path.is_file() or not path.stat().st_size:
        return False
    try:
        if path.suffix == ".json":
            return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        if path.suffix == ".safetensors":
            with path.open("rb") as stream:
                size = int.from_bytes(stream.read(8), "little")
                if not 0 < size <= 100_000_000:
                    return False
                header = json.loads(stream.read(size))
                end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
                return path.stat().st_size == 8 + size + end
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False
    return True


def stage_weights(required, roots, cache, reserve=10 * 1024**3):
    """Copy only the selected checkpoints. Keep resumable partial files on the VM."""
    started = time.monotonic()
    try:
        cache.mkdir(parents=True, exist_ok=True)
        local = [cache / key for key in ("pipeline", "dino", "birefnet")]
        for folder in local:
            folder.mkdir(exist_ok=True)
        tasks = []
        total = 0
        for src in dict.fromkeys(required):
            index = next(i for i, root in enumerate(roots) if src.is_relative_to(root))
            rel = src.relative_to(roots[index])
            if ".." in rel.parts:
                raise ValueError("Geçersiz ağırlık yolu")
            dest = local[index] / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            stamp = dest.with_name(dest.name + ".source")
            stat = src.stat()
            identity = json.dumps([str(src), stat.st_size, stat.st_mtime_ns])
            same = stamp.is_file() and stamp.read_text() == identity
            if same and dest.is_file() and dest.stat().st_size == stat.st_size and _valid_weight_file(dest):
                continue
            if not same or (part.exists() and part.stat().st_size > stat.st_size):
                part.unlink(missing_ok=True)
            offset = part.stat().st_size if part.exists() else 0
            total += stat.st_size - offset
            tasks.append((src, dest, part, stamp, identity, offset))
        if total and shutil.disk_usage(cache).free < total + reserve:
            raise OSError("SSD alanı yetersiz")
        copied = 0
        last = 0
        for src, dest, part, stamp, identity, offset in tasks:
            dest.unlink(missing_ok=True)
            stamp.write_text(identity)
            with src.open("rb") as inp, part.open("ab") as out:
                inp.seek(offset)
                while chunk := inp.read(8 * 1024**2):
                    out.write(chunk)
                    copied += len(chunk)
                    if time.monotonic() - last >= 2:
                        print(f"[SSD] {copied/1e9:.2f}/{total/1e9:.2f} GB · {src.name}", flush=True)
                        last = time.monotonic()
            after = src.stat()
            if (part.stat().st_size != after.st_size or
                    json.dumps([str(src), after.st_size, after.st_mtime_ns]) != identity):
                raise OSError(f"Eksik veya değişen dosya: {src.name}")
            part.replace(dest)
            if not _valid_weight_file(dest):
                dest.unlink()
                raise OSError(f"Geçersiz kopya: {src.name}")
        print(f"[SSD] Hazır · {copied/1e9:.2f} GB aktarıldı · {time.monotonic()-started:.1f} sn", flush=True)
        return local
    except OSError as exc:
        print(f"[SSD] {exc} · Drive kullanılacak", flush=True)
        return roots


def prepare_weights_on_drive(models_root: Path, engine: str, api_mod: Any = None, cache=None) -> Path:
    """Download only the needed .safetensors into Drive once (skips ~22 GB unused files)."""
    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore

    is_tre = engine == "trellis2"
    is_mv = engine == "pixal3d_mv"
    repo_id = "microsoft/TRELLIS.2-4B" if is_tre else "TencentARC/Pixal3D"
    rev = TRELLIS_MODEL_REVISION if is_tre else PIXAL_MODEL_REVISION
    folder_name = "TRELLIS.2" if is_tre else ("Pixal3D-mv" if is_mv else "Pixal3D-single")
    legacy_name = "TRELLIS.2" if is_tre else "Pixal3D-single"

    model_dir = _resolve_shared_model_dir(models_root, folder_name, legacy_name=legacy_name)
    dino_dir = _resolve_shared_model_dir(models_root, "DINOv3")
    birefnet_dir = _resolve_shared_model_dir(models_root, "BiRefNet")

    config_name = "pipeline_mv.json" if is_mv else "pipeline.json"
    cfg_file = hf_hub_download(repo_id, config_name, revision=rev)
    cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))

    def complete(directory, files):
        return all(_valid_weight_file(directory / name) for name in files)

    required = []
    weights: List[str] = []
    for key, stem in cfg["args"]["models"].items():
        if stem.startswith("microsoft/TRELLIS-image-large/"):
            sub_stem = stem.split("/", 2)[2]
            pair = [f"{sub_stem}.json", f"{sub_stem}.safetensors"]
            required.extend(model_dir / f for f in pair)
            if not complete(model_dir, pair):
                snapshot_download(
                    repo_id="microsoft/TRELLIS-image-large",
                    revision="main",
                    local_dir=str(model_dir),
                    allow_patterns=[n for n in pair if not complete(model_dir, [n])],
                    force_download=True,
                    max_workers=3,
                )
            cfg["args"]["models"][key] = sub_stem
        else:
            pair = [f"{stem}.json", f"{stem}.safetensors"]
            required.extend(model_dir / f for f in pair)
            if not complete(model_dir, pair):
                weights.extend(n for n in pair if not complete(model_dir, [n]))

    if weights:
        print(f"[gen_worker] Eksik {engine} ağırlıkları Drive'a indiriliyor (yalnızca 1 kez)...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            revision=rev,
            local_dir=str(model_dir),
            allow_patterns=weights + ["LICENSE", "NOTICE"],
            force_download=True,
            max_workers=3,
        )

    auxiliary = ["config.json", "model.safetensors"]
    for directory, repo, revision, files in (
        (dino_dir, "camenduru/dinov3-vitl16-pretrain-lvd1689m", DINO_MODEL_REVISION,
         auxiliary + ["preprocessor_config.json"]),
        (birefnet_dir, "ZhengPeng7/BiRefNet", BIREFNET_MODEL_REVISION,
         auxiliary + ["birefnet.py", "BiRefNet_config.py"]),
    ):
        missing = [f for f in files if not _valid_weight_file(directory / f)]
        if missing:
            snapshot_download(repo, revision=revision, local_dir=str(directory), max_workers=3,
                              allow_patterns=missing, force_download=True)
        required.extend(directory / f for f in files)
    missing = [str(f) for f in required if not _valid_weight_file(f)]
    if missing:
        raise RuntimeError(f"Incomplete model cache: {missing}")

    if cache is not None:
        model_dir, dino_dir, birefnet_dir = stage_weights(
            required, (model_dir, dino_dir, birefnet_dir), cache
        )

    cfg["args"]["rembg_model"]["args"]["model_name"] = str(birefnet_dir)
    if is_tre:
        cfg["args"]["image_cond_model"]["args"]["model_name"] = str(dino_dir)
    elif api_mod is not None and hasattr(api_mod, "IMAGE_COND_CONFIGS"):
        for cond in api_mod.IMAGE_COND_CONFIGS.values():
            cond["model_name"] = str(dino_dir)

    (model_dir / config_name).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return model_dir


def generate(payload, state):
    repo_dir = Path(payload["repo_dir"])
    trellis_repo_dir = Path(payload.get("trellis_repo_dir", repo_dir))
    models_root = Path(payload["models_root"])
    if not payload.get("preload"):
        out_dir = Path(payload["out_dir"])
        glb_path = Path(payload["glb_path"])
    opt = payload["options"]
    engine = opt["engine"]

    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("Worker CUDA aygıtını göremiyor. Colab GPU ve sürücü uyumunu kontrol edin.")
    print(f"[gen_worker] Motor={engine} | GPU={torch.cuda.get_device_name(0)}", flush=True)

    if engine in ("pixal3d_mv", "pixal3d"):
        if not state:
            sys.path.insert(0, str(repo_dir))
        os.chdir(str(repo_dir))
        import o_voxel  # type: ignore

        view_names = [] if payload.get("preload") else [k for k in ("front", "right", "back", "left") if (out_dir / f"{k}.png").exists()]
        use_mv = engine == "pixal3d_mv" and (payload.get("preload") or len(view_names) >= 2)
        if use_mv:
            import inference_mv as api  # type: ignore
        else:
            import inference as api  # type: ignore
            engine = "pixal3d"

        if not state:
            cache = Path(payload["ssd"]) / engine if payload.get("ssd") else None
            model_dir = prepare_weights_on_drive(models_root, engine, api_mod=api, cache=cache)
            start = time.monotonic()
            print(f"[Model] {engine} yükleniyor", flush=True)
            pipe = api.init_pipeline(str(model_dir), low_vram=True)
            print(f"[Model] {engine} hazır · {time.monotonic()-start:.1f} sn", flush=True)
            state.update(engine=engine, pipe=pipe)
        if state["engine"] != engine:
            raise RuntimeError("Worker motoru değişti")
        pipe = state["pipe"]
        if payload.get("preload"):
            return

        kwargs = {
            "seed": int(opt["seed"]),
            "return_latent": True,
            "pipeline_type": f"{int(opt['res'])}_cascade",
            "max_num_tokens": int(opt["tokens"]),
        }

        if use_mv:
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
        # Official Pixal3D -> Three.js/glTF coordinate rotation
        rotation = np.array(
            [[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        glb.apply_transform(rotation)

    elif engine == "trellis2":
        sys.path.insert(0, str(trellis_repo_dir))
        os.chdir(str(trellis_repo_dir))
        from trellis2.pipelines import Trellis2ImageTo3DPipeline  # type: ignore
        import o_voxel  # type: ignore

        model_dir = prepare_weights_on_drive(models_root, "trellis2")
        pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(model_dir))
        pipe.low_vram = True
        pipe.to(torch.device("cuda"))
        front_img = Image.open(out_dir / "front.png").convert("RGBA")
        meshes, latent = pipe.run(
            front_img,
            seed=int(opt["seed"]),
            return_latent=True,
            pipeline_type=f"{int(opt['res'])}_cascade",
            max_num_tokens=int(opt["tokens"]),
        )
        mesh = meshes[0]
        actual_res = int(latent[-1])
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
    else:
        raise ValueError(f"Desteklenmeyen motor: {engine}")

    if opt.get("matte") and hasattr(glb, "visual") and hasattr(glb.visual, "material"):
        mat = glb.visual.material
        mat.metallicFactor = 0.0
        mat.roughnessFactor = 1.0
        mat.metallicRoughnessTexture = None

    # Normalize pivot to Y=0 bottom-center & target game height
    bounds = glb.bounds
    height = float(bounds[1][1] - bounds[0][1])
    if math.isfinite(height) and height > 1e-6:
        glb.apply_scale(float(opt.get("target_height", 1.80)) / height)
        b = glb.bounds
        glb.apply_translation([-(b[0][0] + b[1][0]) * 0.5, -b[0][1], -(b[0][2] + b[1][2]) * 0.5])
    else:
        raise RuntimeError("Üretilen modelin Y yüksekliği geçersiz.")
    glb.export(str(glb_path))
    print(f"[gen_worker] GLB kaydedildi: {glb_path.name} ({len(glb.faces)} üçgen)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--serve":
        state = {}
        for line in sys.stdin:
            request = json.loads(line)
            generate(request, state)
            gc.collect()
            print("\n" + request["ack"], flush=True)
    else:
        generate(json.loads(sys.argv[1]), {})
