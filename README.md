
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

## Test Scene

The synthetic scene is created in Blender and exported using the BlenderNeRF addon (<https://github.com/maximeraafat/BlenderNeRF>). This is then converted to COLMAP using the script at `convert/convert.py`. The COLMAP data can then be trained on in gsplat.

The trained scene will be stored inside a .pt file under the directory given as an argument to `result_dir`.
It can then be viewed using the following command:

`python simple_viewer.py --scene_grid 5 --ckpt results/cornell/ckpts/ckpt_29999_rank0.pt`

There is also a script to create a scene programmaticaly by directly placing the gaussians.

The reflection has been tested on the playroom dataset provided by MipNeRF360.

## Commands

These commands should be run from inside the `gsplat/examples` folder using a VS developer command prompt in the conda environment.

Train cornell scene 3DGS `python simple_trainer.py default --data-dir data/cornell --data-factor 1 --result_dir results/cornell_3dgs`
Train cornell scene 2DGS `python simple_trainer_2dgs.py --data-dir data/cornell --data-factor 1 --result_dir results/cornell_2dgs`
Train room scene 3DGS `python simple_trainer.py default --data-dir data/playroom --data-factor 1 --result_dir results/room_3dgs`

Run synthetic scene `python simple_viewer_reflect.py --scene_grid 5 --ckpt ../../create_scene/cube.pt`
Run room scene with inserted mirror `python simple_viewer_reflect.py --scene_grid 5 --ckpt ../../add_reflection/ckpt_29999_black_bbox.pt`
Run room scene with inserted mirror and force mirror position and normal `python simple_viewer_reflect.py --scene_grid 5 --ckpt ../../add_reflection/ckpt_29999_black_bbox.pt --normal="0.054,-0.105,-0.03" --mirror_mean="-0.618,1.356,1.081"`

## Render images

Images are rendered by first using the built in video render tool from the simple viewer. Then the images are extracted directly from the rendered video using ffmpeg.

`ffmpeg -i traj_default.mp4 room_%0d.png`
