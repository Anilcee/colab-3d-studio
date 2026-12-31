"""Executed only inside the pinned Kimodo environment."""
from pathlib import Path
import sys


def main():
    import numpy as np
    import torch
    from kimodo.scripts.generate import main as generate
    from kimodo.skeleton.definitions import SOMASkeleton77

    if not torch.cuda.is_available():
        raise RuntimeError("Kimodo CUDA aygıtına erişemedi")
    stage = Path.cwd()
    generate()
    skeleton = SOMASkeleton77()
    names = [name for name, _ in skeleton.bone_order_names_with_parents]
    files = sorted(stage.glob("sample/sample_*.npz")) or [stage / "sample.npz"]
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=False) as data:
            np.savez(stage / f"Kimodo_{i+1:02}.npz", names=names,
                     rest=skeleton.neutral_joints.cpu().numpy(),
                     posed_joints=data["posed_joints"], global_rot_mats=data["global_rot_mats"])


if __name__ == "__main__":
    main()
