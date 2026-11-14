# meancolor: a native embedder plugin with no model

An example embedder for omxcore's plugin registry (F-239; docs/c-api.md, "The embed pipeline" and "Plugins"). It turns each
frame into its mean colour over a 4 x 4 grid, so the engine's whole embed pipeline (sample moments, decode on the GPU, batch,
embed, check, index, search) runs without a model, a download or a GPU of its own: tests, C programs and `mx robot embed` use it.

## The vector

For a frame of uint8 planar RGB `(3, H, W)`, dim 48, unit length:

- cell `(gy, gx)` (each 0..3) covers rows `[gy*H/4, (gy+1)*H/4)` and columns `[gx*W/4, (gx+1)*W/4)` (integer division);
- `v[c*16 + gy*4 + gx] = mean of channel c over the cell / 255` (c: 0 red, 1 green, 2 blue);
- `out = v / |v|` (|v| in double; an all-black frame, |v| < 1e-12, gives every value `1/sqrt(48)`).

Sums are exact (uint64), the rest double, the output rounded to float32 once. model_id `omxcore/meancolor-grid4@1`, version
`1.0.0`, caps `host_input` and `thread_safe` (it keeps no state), no `embed_text`. Frames smaller than 4 x 4, device frames or
another channel count are refused (`OMX_E_ARG`, with the reason from `last_error`).

## Build

```sh
bash plugins/meancolor/build.sh          # -> plugins/meancolor/build/libomx_meancolor.so (.dylib on macOS); needs only a C compiler
```

In a source checkout the registry finds it there (`plugins/*/build/`). Elsewhere copy the library into a folder of
`OMXCORE_PLUGIN_PATH`, or load it with `omx_plugin_load(path)` / `robot.plugins.load_library(path)`.

## Use

```sh
mx robot embed lerobot/svla_so100_pickplace --embedder meancolor --out so100.parquet
mx robot search so100.parquet --like lerobot/svla_so100_pickplace:3 -k 5
python -m omxcore.robot embed lerobot/svla_so100_pickplace --embedder meancolor --out so100.parquet
```

```python
import omxcore.robot as robot
ds = robot.open("lerobot/svla_so100_pickplace")
idx = ds.embed("meancolor")                       # the engine's pipeline; also attached: ds.search(like=3)
pool = robot.embed(["lerobot/svla_so100_pickplace", "lerobot/svla_so100_stacking"], "meancolor")
```

From C: `omx_dataset_embed(d, (const omx_embedder *)omx_plugin_find(OMX_PLUGIN_EMBEDDER, "meancolor"), &opts, &idx, &stats)`
(tests/c/test_robot_embed.c is a complete program).

## How good it is

It is a test embedder, not a model: over the three SO-100 datasets (158 episodes, 2,543 moments at 1 fps) search by example
finds an episode of the same task with R-precision 0.47, chance being 0.33 (tests/test_robot_embed.py). It embeds about 4,000
frames a second of 640 x 480 on one CPU core; the pipeline around it (NVDEC decode, host copy) runs about 1,200 frames a second.
