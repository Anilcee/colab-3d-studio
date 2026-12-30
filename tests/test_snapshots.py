"""Tests for single-file Drive snapshot save & restore engine."""

import shutil
from pathlib import Path

from studio3d.workers.snapshots import (
    find_existing_snapshot,
    list_snapshot_statuses,
    restore_env_snapshot,
    save_env_snapshot,
)


def test_save_and_restore_env_snapshot_roundtrip(tmp_path: Path):
    envs_root = tmp_path / "local_envs"
    snapshots_dir = tmp_path / "drive_snapshots"
    env_box = envs_root / "rig_mia"
    (env_box / "venv" / "bin").mkdir(parents=True)
    (env_box / "repo" / "weights_tmp").mkdir(parents=True)
    (env_box / "venv" / "bin" / "python").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    (env_box / "repo" / "app.py").write_text("READY = True\n", encoding="utf-8")
    (env_box / "repo" / "weights_tmp" / "big.bin").write_bytes(b"x" * 2048)

    logs: list[str] = []
    archive = save_env_snapshot(
        envs_root=envs_root,
        env_key="rig_mia",
        snapshots_dir=snapshots_dir,
        exclude_rel_paths=["repo/weights_tmp"],
        on_log=logs.append,
    )
    assert archive.is_file()
    assert find_existing_snapshot(snapshots_dir, "rig_mia") == archive

    statuses = list_snapshot_statuses(snapshots_dir)
    assert statuses["rig_mia"]["cached"] is True
    assert statuses["rig_skintokens"]["cached"] is False

    # Simulate a brand-new Colab VM where /content/ local SSD was wiped
    shutil.rmtree(envs_root)
    assert not env_box.exists()

    ok = restore_env_snapshot(
        envs_root=envs_root,
        env_key="rig_mia",
        snapshots_dir=snapshots_dir,
        on_log=logs.append,
    )
    assert ok is True
    assert (env_box / "venv" / "bin" / "python").is_file()
    assert (env_box / "repo" / "app.py").read_text(encoding="utf-8") == "READY = True\n"
    # Excluded folder must not have been packed into the snapshot
    assert not (env_box / "repo" / "weights_tmp").exists()
