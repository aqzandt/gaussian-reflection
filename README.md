
# Source

This repo uses gsplat hosted at <https://github.com/nerfstudio-project/gsplat> as a base.

## Changes

For installing/building gsplat run `python -m pip install -e . --no-build-isolation --no-deps` in /gsplat to avoid overwriting cuda pytorch
The dependency fused-ssim in /examples/requirements.txt failed to build on my setup of CUDA 12.8.2, PyTorch 2.11, Windows 11, VS2022. The fix was to replace

`StreamSegmentSize(cudaStream_t s, bool small, size_t sz)
    : stream(s), is_small_pool(small), total_size(sz) {}`

with

`StreamSegmentSize(cudaStream_t s, bool small_, size_t sz)
    : stream(s), is_small_pool(small_), total_size(sz) {}`

on/near line 105 (note the '_' after small) in `lib\site-packages\torch\include\c10\cuda\CUDACachingAllocator.h`. The issue has to do with a Windows C++ macro replacing "small" with "char", causing it to not compile.

## Test Scene

The synthetic scene is create in Blender and exported using the BlenderNeRF addon (<https://github.com/maximeraafat/BlenderNeRF>). This is then converted to COLMAP from convert/convert.py. The COLMAP data can then be trained on in gsplat.

`python simple_trainer.py default --data-dir data/cornell --data-factor 1 --result_dir results/cornell`
