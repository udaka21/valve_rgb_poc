# Optional branch: Gaussian splatting (rendering only)

Trains 3D Gaussians on the session's posed RGB images (initialised from the dense MVS cloud) and
renders an orbit video and stills with the stem axis and contact candidates drawn on top. It is
**not used for any measurement**: the axis, contacts and metrics come from the MVS geometry.

## One-time setup (a separate Python environment is used)

From the repository root:

```bash
python3 -m venv .venv-splat
source .venv-splat/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128     # CUDA 12.8 build (tested on an RTX 5080)
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pip install -r requirements-splat-lock.txt                                # tested versions
deactivate
```
The torch check must print `True` and the GPU name. gsplat compiles its CUDA kernels the first
time it renders (several minutes, once); it needs `nvcc` (CUDA 12.8) on the PATH.

## Run (after the measurement pipeline has produced work/ and results/)

```bash
source .venv-splat/bin/activate
export TORCH_CUDA_ARCH_LIST="12.0"
python scripts/gaussian_splat.py --config config.yaml          # --steps 15000 by default
deactivate
```
Or: `SPLAT=1 bash scripts/run_all.sh config.yaml low_texture` runs it at the end.

## Outputs (results/splat/)

| File | What |
|---|---|
| `still_axis.png`, `still_plain.png` | a rendered novel view with and without the axis/contacts overlay |
| `orbit.mp4` | 5 s orbit over the arc the real cameras covered (never the unseen side) |
| `test_*.png` | held-out views: render (left) next to the real photo (right) |
| `gaussians.ply` | standard 3DGS PLY (COLMAP model frame), viewable in common splat viewers |
| `logs/gate_splat.json` | Gaussians, steps, time, held-out PSNR |

Every 8th image is held out; PSNR and SSIM on those views measure rendering quality only, not geometric accuracy.
