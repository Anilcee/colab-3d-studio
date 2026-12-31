"""Colab-only isolated Kimodo generation and reusable SOMA motion cache."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

from . import env_manager as env
from .animation_worker import soma_track

REV = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"
MODEL = "Kimodo-SOMA-RP-v1.2"
KEY = "motion_" + REV[:10]


def environment(paths, log):
    box = paths.envs_root / KEY
    py = box / "venv/bin/python"
    marker = box / "repo/kimodo.ready"
    variables = env._build_worker_env(paths, box, "kimodo")
    check = "import torch, kimodo, motion_correction; from kimodo.skeleton.definitions import SOMASkeleton77; SOMASkeleton77()"

    def ready():
        return marker.is_file() and env._python_ok(py, check, variables)

    if not ready():
        if not (env.restore_env_snapshot(paths.envs_root, KEY, paths.snapshots, on_log=log) and ready()):
            log("Kimodo · Python 3.11 ve CUDA bağımlılıkları kuruluyor")
            uv = env._ensure_uv(log)
            env._stream_cmd([uv, "venv", "--allow-existing", "--managed-python", "--python", "3.11",
                             str(box / "venv")], env=variables, on_log=log)
            install = [uv, "pip", "install", "--python", str(py)]
            env._stream_cmd(install + ["torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"],
                            env=variables, on_log=log)
            env._stream_cmd(install + ["git+https://github.com/nv-tlabs/kimodo.git@" + REV],
                            env=variables, on_log=log)
            if not env._python_ok(py, check, variables):
                raise RuntimeError("Kimodo veya SOMA yüklenemedi. Kurulum günlüğünü kontrol edin.")
            marker.parent.mkdir(exist_ok=True)
            marker.write_text(REV)
            try:
                env.save_env_snapshot(paths.envs_root, KEY, paths.snapshots, on_log=log)
            except Exception as exc:
                log(f"Kimodo ortamı Drive'a kaydedilemedi: {exc}")
    return py, env._model_env(paths, variables)


def generate(paths, stage, settings, log):
    fingerprint = json.dumps([REV, MODEL, settings], sort_keys=True).encode()
    cache = paths.models / "Animations" / "Kimodo" / hashlib.sha256(fingerprint).hexdigest()
    outputs = [stage / f"Kimodo_{i+1:02}.npz" for i in range(settings["count"])]
    if all((cache / dest.name).is_file() for dest in outputs):
        try:
            for dest in outputs:
                shutil.copyfile(cache / dest.name, dest)
                soma_track(dest)
            log("Kimodo · Kayıtlı hareket kullanılıyor")
            return outputs
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            log("Hareket önbelleği okunamadı, yeniden üretiliyor")
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Kimodo üretimi için Colab GPU oturumu açın.")
    if not env._model_env(paths, {}).get("HF_TOKEN"):
        raise RuntimeError("Yeni Kimodo hareketi için Meta-Llama-3-8B-Instruct erişimi olan bir "
                           "Hugging Face hesabı gerekiyor. Colab Secrets’a HF_TOKEN ekleyip "
                           "2. ve 3. hücreleri yeniden çalıştırın. Hazır hareketler anahtarsız kullanılabilir.")
    py, variables = environment(paths, log)
    variables["TEXT_ENCODER_MODE"] = "local"
    variables["LOCAL_CACHE"] = "true"
    variables["TEXT_ENCODER_DEVICE"] = "cpu" if settings["cpu"] else "cuda"
    log("Kimodo · Metinden hareket üretiliyor")
    cmd = [str(py), "-I", "-u", str(Path(__file__).with_name("motion_worker.py")),
           "--model", MODEL, "--duration", str(settings["duration"]), "--num_samples",
           str(settings["count"]), "--seed", str(settings["seed"]), "--output", str(stage / "sample")]
    if not settings["postprocess"]:
        cmd.append("--no-postprocess")
    env._stream_cmd(cmd + ["--", settings["prompt"]], cwd=stage, env=variables, on_log=log)
    for dest in outputs:
        soma_track(dest)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        for dest in outputs:
            part = cache / (dest.name + ".part")
            shutil.copyfile(dest, part)
            os.replace(part, cache / dest.name)
    except OSError as exc:
        log(f"Hareket önbelleğe alınamadı: {exc}")
    return outputs


def blender(paths, log):
    """Allow existing rigged uploads in fresh sessions without installing a rig model."""
    env._ensure_headless_libs(log)
    box = paths.envs_root / "motion_blender"
    variables = env._build_worker_env(paths, box, "motion_blender")
    py = box / "venv/bin/python"
    if not env._python_ok(py, "import bpy", variables):
        uv = env._ensure_uv(log)
        env._stream_cmd([uv, "venv", "--managed-python", "--allow-existing", "--python", "3.11",
                         str(box / "venv")], env=variables, on_log=log)
        env._stream_cmd([uv, "pip", "install", "--python", str(py), "bpy==4.5.3"],
                        env=variables, on_log=log)
    return py, variables
