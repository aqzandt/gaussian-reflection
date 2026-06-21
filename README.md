
# Source

This repo contains scripts to create and insert a mirror at a scene, and has a modified viewer to render the mirror.
The modified viewer uses gsplat (<https://github.com/nerfstudio-project/gsplat>) as a base.

## Changes

For installing/building gsplat run `python -m pip install -e . --no-build-isolation --no-deps` in /gsplat to avoid overwriting cuda pytorch
The dependency `fused-ssim` in /examples/requirements.txt initially failed to build on my setup of CUDA 12.8.2, PyTorch 2.11, Windows 11, VS2022. The fix was to replace

`StreamSegmentSize(cudaStream_t s, bool small, size_t sz)
    : stream(s), is_small_pool(small), total_size(sz) {}`

with

`StreamSegmentSize(cudaStream_t s, bool small_, size_t sz)
    : stream(s), is_small_pool(small_), total_size(sz) {}`

on/near line 105 (note the '_' after small) in `lib\site-packages\torch\include\c10\cuda\CUDACachingAllocator.h`. The issue has to do with a Windows C++ macro replacing "small" with "char", causing it to not compile. As of the time of this repo, there is a commit that fixes this issue on the PyTorch repository, but it has not yet been added to the official build.

## Synthetic Scenes

There are two synthetic scenes. They can be created by running the python scripts inside `create_scene`. Running `create_scene_cube.py` creates a cube.pt file which showcases planar reflection. `create_scene_sphere` creates a scene with checkerboard walls and a Mirror Gaussian sphere in the center. There is an extra off-centre floating orange sphere to verify that the correct cubemap side is being sampled.

## Insert mirror

The script `add_reflection/add_reflection.py` is used to specify a bounding box to add the mirror Gaussian flag to any Gaussians enclosed inside.

## Commands

These commands should be run from inside the `gsplat/examples` folder using a VS developer command prompt.

After downloading the playroom dataset from MipNeRF-360 and extracting it to `gsplat/examples/data/playroom`, the room scene can be trained with `python simple_trainer.py default --data-dir data/playroom --data-factor 1 --result_dir results/room_3dgs`.

The synthetic scenes and trained scenes (after mirror insertion) are then viewable by running `python simple_viewer_reflect.py --scene_grid 5 --ckpt <scene-path>.pt`.

## Render images

Images are rendered by first using the built in video render tool from the simple viewer. Then the images are extracted directly from the rendered video using ffmpeg.

`ffmpeg -i traj_default.mp4 %0d.png`
