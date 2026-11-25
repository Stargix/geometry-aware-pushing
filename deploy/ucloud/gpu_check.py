"""Fail early if PyTorch or Warp cannot run kernels on this GPU, or MuJoCo is mixed up."""

import importlib.metadata as metadata

import torch
import warp as wp

for package in ("torch", "warp-lang", "mujoco", "mujoco-warp", "mjlab", "mjviser", "numpy"):
    try:
        print(f"{package} {metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package} not installed")

# The library MuJoCo actually loads, not only the installed package's label: a second
# MuJoCo distribution (mujoco-core) can replace its files without changing the label.
import mujoco  # noqa: E402

print(f"MuJoCo runtime {mujoco.mj_versionString()}")
try:
    metadata.version("mujoco-core")
    raise SystemExit("mujoco-core is installed next to mujoco; rerun setup.sh to remove it")
except metadata.PackageNotFoundError:
    pass
if mujoco.mj_versionString() != metadata.version("mujoco"):
    raise SystemExit(
        f"MuJoCo runtime {mujoco.mj_versionString()} differs from the installed "
        f"mujoco package {metadata.version('mujoco')}"
    )

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see a CUDA GPU")
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
arch = f"sm_{major}{minor}"
print(f"GPU: {name} ({arch}), PyTorch CUDA {torch.version.cuda}")
if arch not in torch.cuda.get_arch_list():
    raise SystemExit(f"This PyTorch build has no kernels for {arch}: {torch.cuda.get_arch_list()}")
x = torch.arange(4.0, device="cuda")
assert torch.allclose((x * 2).cpu(), torch.tensor([0.0, 2.0, 4.0, 6.0]))


@wp.kernel
def double(values: wp.array(dtype=float)):
    i = wp.tid()
    values[i] = values[i] * 2.0


wp.init()
values = wp.array([1.0, 2.0, 3.0], dtype=float, device="cuda:0")
wp.launch(double, dim=3, inputs=[values], device="cuda:0")
assert values.numpy().tolist() == [2.0, 4.0, 6.0]
print("PyTorch and Warp kernels run on the GPU")
