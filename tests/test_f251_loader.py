"""F-251: Zero-copy GPU / CPU policy training DataLoader (`omx_loader`, `Dataset.loader`).

Single-threaded targeted verification (no benchmarks or stress loops):
1. C ABI contract: `sizeof(omx_loader_options) == 368`, field-by-field `offsetof` parity with `robot._lib._LoaderOptions`,
   end-to-end pure-C iteration/epoch-reset, and NULL/invalid-arg refusals.
2. Fused `crop + align_corners=False bilinear resize + (px / 255 - mean) / std` in `convert.mojo` across `float32` and
   IEEE-754 RNE `bfloat16`, verified on CPU and GPU against an independent reference (and PyTorch `F.interpolate` when installed).
3. Zero-copy DLPack (`__dlpack__`), `__cuda_array_interface__`, `output="torch"|"tensor"|"numpy"|"auto"`, and independent
   buffer lifetime surviving `batch.close()`, `loader.close()`, and `ds.close()`.
4. Episode-clamped `delta_timestamps` horizons, distinct per-modality horizons (`<key>_is_pad` + `pad_mask`), `tolerance`,
   `direction` (`nearest`, `backward`, `forward`), `OWN_FRAMES` reader support, and `TIMESTAMP[ns]` MCAP datasets (`F-250`).
5. SQL `where` filtering over `frames`, vector indexing, and `IN (SELECT ...)` subqueries over `episodes`, `tasks`, and
   attached `moments`, plus refusal of external file reads / multi-statement SQL / empty anchor sets.
6. Deterministic SplitMix64 `(seed, epoch)` Fisher-Yates permutation across `set_epoch`, partial-epoch `reset()`, `drop_last`,
   and bit-for-bit equality between `prefetch=3` (background `pthread` ring) and `prefetch=0` (synchronous).
7. Up-front `gpu_budget` check raising `BudgetError` (`OMX_E_BUDGET` with `needed`, `available`, `max_frames`).
8. Item-for-item oracle parity on `lerobot/svla_so100_pickplace` (episodes `[0, 3]`) across multi-camera horizons.
"""
from __future__ import annotations

import ctypes as C
import json
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from capi_common import ROOT, build_lib, so100_root


@pytest.fixture(scope="module")
def robot():
    build_lib()
    import omxcore.robot as r
    return r


def _gpu_usable(robot) -> bool:
    from omxcore.robot import _lib
    return bool(_lib.gpu_available() and _lib.nvdec_available())


# ---------------------------------------------------------------------------
# Independent Reference Oracle (NumPy exact align_corners=False + RNE bf16)
# ---------------------------------------------------------------------------

def _ref_bilinear_crop_norm(
    rgb_u8: np.ndarray,
    *,
    crop: tuple[int, int, int, int] | None,
    resize: tuple[int, int] | None,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    bf16: bool = False,
) -> np.ndarray:
    """Reference `crop -> align_corners=False bilinear -> (px/255 - mean)/std` on `(N, 3, H, W)` uint8."""
    n, c, h, w = rgb_u8.shape
    assert c == 3
    cy, cx, ch, cw = crop if crop is not None else (0, 0, h, w)
    oh, ow = resize if resize is not None else (ch, cw)
    cropped = rgb_u8[:, :, cy : cy + ch, cx : cx + cw].astype(np.float32)

    if (ch, cw) == (oh, ow):
        sampled = cropped
    else:
        ys = (np.arange(oh, dtype=np.float32) + np.float32(0.5)) * np.float32(ch / oh) - np.float32(0.5)
        xs = (np.arange(ow, dtype=np.float32) + np.float32(0.5)) * np.float32(cw / ow) - np.float32(0.5)
        ys = np.clip(ys, np.float32(0.0), np.float32(max(ch - 1, 0)))
        xs = np.clip(xs, np.float32(0.0), np.float32(max(cw - 1, 0)))
        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        y1 = np.minimum(y0 + 1, ch - 1)
        x1 = np.minimum(x0 + 1, cw - 1)
        wy = (ys - y0.astype(np.float32))[:, None]
        wx = (xs - x0.astype(np.float32))[None, :]

        p00 = cropped[:, :, y0[:, None], x0[None, :]]
        p01 = cropped[:, :, y0[:, None], x1[None, :]]
        p10 = cropped[:, :, y1[:, None], x0[None, :]]
        p11 = cropped[:, :, y1[:, None], x1[None, :]]
        top = p00 + (p01 - p00) * wx
        bot = p10 + (p11 - p10) * wx
        sampled = top + (bot - top) * wy

    m = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    inv_s = (np.float32(1.0) / np.asarray(std, dtype=np.float32)).reshape(1, 3, 1, 1)
    out = (sampled * np.float32(1.0 / 255.0) - m) * inv_s
    if not bf16:
        return out.astype(np.float32)
    bits = out.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    bf16_u16 = ((bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    return (bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


# ---------------------------------------------------------------------------
# Synthetic LeRobot v3 Fixture (works with and without GPU via PyAV + H.264/AV1)
# ---------------------------------------------------------------------------

def _make_synthetic_lerobot(root: Path, *, fps: int = 10) -> Path:
    """Tiny 3-episode LeRobot v3 dataset (episodes 0, 1, 2 of lengths 6, 8, 5 = 19 frames) with 2 cameras (`cam_hi` 48x64,
    `cam_lo` 32x48), `observation.state` (dim 4), and `action` (dim 3)."""
    av = pytest.importorskip("av")
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)

    cams = {"observation.images.cam_hi": (48, 64), "observation.images.cam_lo": (32, 48)}
    for cname in cams:
        (root / "videos" / cname / "chunk-000").mkdir(parents=True)

    ep_lengths = [6, 8, 5]
    ep_tasks = [0, 1, 0]
    tasks_tbl = pa.table({
        "task_index": pa.array([0, 1], type=pa.int64()),
        "task": pa.array(["reach target", "place block"], type=pa.string()),
    })
    pq.write_table(tasks_tbl, root / "meta" / "tasks.parquet")

    # Encode one MP4 per camera concatenating all 3 episodes so from_timestamp / to_timestamp offsets are exercised!
    ep_from: dict[str, list[float]] = {c: [] for c in cams}
    ep_to: dict[str, list[float]] = {c: [] for c in cams}
    for cname, (h, w) in cams.items():
        vpath = root / "videos" / cname / "chunk-000" / "file-000.mp4"
        container = av.open(str(vpath), mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "10", "g": "4"}
        cursor = 0
        for ep_idx, length in enumerate(ep_lengths):
            ep_from[cname].append(cursor / fps)
            for fi in range(length):
                yy = np.arange(h, dtype=np.uint8)[:, None]
                xx = np.arange(w, dtype=np.uint8)[None, :]
                img = np.empty((h, w, 3), dtype=np.uint8)
                img[:, :, 0] = (ep_idx * 53 + fi * 19 + yy * 3) & 0xFF
                img[:, :, 1] = (ep_idx * 29 + fi * 31 + xx * 2) & 0xFF
                img[:, :, 2] = (120 + ep_idx * 17 - fi * 11 + yy + xx) & 0xFF
                vf = av.VideoFrame.from_ndarray(img, format="rgb24")
                for pkt in stream.encode(vf):
                    container.mux(pkt)
                cursor += 1
            ep_to[cname].append(cursor / fps)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()

    ep_cols: dict[str, list] = {
        "episode_index": [0, 1, 2],
        "length": ep_lengths,
        "tasks": [["reach target"], ["place block"], ["reach target"]],
        "data/chunk_index": [0, 0, 0],
        "data/file_index": [0, 0, 0],
    }
    for cname in cams:
        ep_cols[f"videos/{cname}/chunk_index"] = [0, 0, 0]
        ep_cols[f"videos/{cname}/file_index"] = [0, 0, 0]
        ep_cols[f"videos/{cname}/from_timestamp"] = ep_from[cname]
        ep_cols[f"videos/{cname}/to_timestamp"] = ep_to[cname]
    pq.write_table(pa.table(ep_cols), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    f_ep, f_fi, f_idx, f_ti, f_ts, f_state, f_act = [], [], [], [], [], [], []
    g_idx = 0
    for ep_idx, (length, ti) in enumerate(zip(ep_lengths, ep_tasks)):
        for fi in range(length):
            t = fi / fps
            f_ep.append(ep_idx)
            f_fi.append(fi)
            f_idx.append(g_idx)
            f_ti.append(ti)
            f_ts.append(np.float32(t))
            f_state.append([np.float32(ep_idx * 10.0 + fi + d * 0.25) for d in range(4)])
            f_act.append([np.float32(-ep_idx * 5.0 + fi * 0.5 - d) for d in range(3)])
            g_idx += 1

    frames_tbl = pa.table({
        "episode_index": pa.array(f_ep, type=pa.int64()),
        "frame_index": pa.array(f_fi, type=pa.int64()),
        "index": pa.array(f_idx, type=pa.int64()),
        "task_index": pa.array(f_ti, type=pa.int64()),
        "timestamp": pa.array(f_ts, type=pa.float32()),
        "observation.state": pa.FixedSizeListArray.from_arrays(
            pa.array(np.asarray(f_state, dtype=np.float32).reshape(-1), type=pa.float32()), 4
        ),
        "action": pa.FixedSizeListArray.from_arrays(
            pa.array(np.asarray(f_act, dtype=np.float32).reshape(-1), type=pa.float32()), 3
        ),
    })
    pq.write_table(frames_tbl, root / "data" / "chunk-000" / "file-000.parquet")

    features = {
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "observation.state": {"dtype": "float32", "shape": [4]},
        "action": {"dtype": "float32", "shape": [3]},
    }
    for cname, (h, w) in cams.items():
        features[cname] = {"dtype": "video", "shape": [h, w, 3], "info": {"video.codec": "h264", "video.fps": fps}}

    info = {
        "codebase_version": "v3.0",
        "robot_type": "synth_arm",
        "fps": fps,
        "total_episodes": 3,
        "total_frames": sum(ep_lengths),
        "total_tasks": 2,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    return root


@pytest.fixture(scope="module")
def synth_ds_path(tmp_path_factory):
    return _make_synthetic_lerobot(tmp_path_factory.mktemp("synth_f251") / "synth_arm")


# ---------------------------------------------------------------------------
# 1. C ABI Struct Layout & Pure-C End-to-End Test
# ---------------------------------------------------------------------------

def test_c_abi_struct_layout_and_pure_c_loop(robot, synth_ds_path, tmp_path):
    from omxcore.robot import _lib

    assert C.sizeof(_lib._LoaderOptions) == 368

    # Compile a C program checking sizeof, offsetof of every field, NULL/arg refusals, and a full epoch loop.
    fields = [name for name, _ in _lib._LoaderOptions._fields_]
    py_offsets = [getattr(_lib._LoaderOptions, f).offset for f in fields]
    c_checks = "\n    ".join(
        f'if ((int)offsetof(omx_loader_options, {f}) != {off}) {{ fprintf(stderr, "offset mismatch {f}: %zu != {off}\\n", offsetof(omx_loader_options, {f})); return 2; }}'
        for f, off in zip(fields, py_offsets)
    )
    c_src = tmp_path / "check_loader_abi.c"
    c_bin = tmp_path / "check_loader_abi"
    c_src.write_text(f"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "omxcore_robot.h"

int main(int argc, char **argv) {{
    if (argc < 2) return 1;
    if (sizeof(omx_loader_options) != 368) {{
        fprintf(stderr, "sizeof(omx_loader_options) = %zu != 368\\n", sizeof(omx_loader_options));
        return 2;
    }}
    {c_checks}

    /* NULL and bad-arg refusals */
    omx_loader *ldr = NULL;
    omx_loader_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.size = sizeof(opts);
    if (omx_loader_create(NULL, &opts, &ldr) != OMX_E_HANDLE) return 3;
    if (omx_loader_anchor_count(NULL) != -1) return 4;
    if (omx_batch_size(NULL) != -1) return 5;

    omx_dataset *ds = NULL;
    if (omx_dataset_open(argv[1], &ds) != OMX_OK) {{
        fprintf(stderr, "open failed: %s\\n", omx_last_error());
        return 6;
    }}
    opts.size = 16; /* wrong struct size */
    if (omx_loader_create(ds, &opts, &ldr) != OMX_E_ARG) return 7;

    /* State + action only so pure-C check runs even on machines without NVDEC */
    memset(&opts, 0, sizeof(opts));
    opts.size = sizeof(opts);
    opts.batch_size = 5;
    opts.has_cameras = 1;
    opts.n_cameras = 0;
    opts.shuffle = 1;
    opts.seed = 99;
    opts.prefetch = 2;
    opts.device = OMX_LOADER_DEVICE_CPU;
    const double s_deltas[2] = {{-0.1, 0.0}};
    opts.state_deltas = s_deltas;
    opts.n_state_deltas = 2;

    if (omx_loader_create(ds, &opts, &ldr) != OMX_OK) {{
        fprintf(stderr, "create failed: %s\\n", omx_last_error());
        return 8;
    }}
    if (omx_loader_anchor_count(ldr) != 19 || omx_loader_batch_count(ldr) != 4) return 9;
    if (omx_loader_on_gpu(ldr) != 0 || omx_loader_epoch(ldr) != 0) return 10;

    int64_t total_rows = 0;
    int64_t batches = 0;
    float first_batch_state[40];
    memset(first_batch_state, 0, sizeof(first_batch_state));

    omx_batch *b = NULL;
    while (omx_loader_next(ldr, &b) == OMX_OK && b != NULL) {{
        int64_t bsz = omx_batch_size(b);
        int64_t si = omx_batch_find_tensor(b, "state");
        if (si < 0 || omx_batch_tensor_dtype(b, si) != OMX_LOADER_DTYPE_F32) return 11;
        if (omx_batch_tensor_ndim(b, si) != 3) return 12;
        int64_t dims[3] = {{0, 0, 0}};
        if (omx_batch_tensor_shape(b, si, dims, 3) != OMX_OK) return 13;
        if (dims[0] != bsz || dims[1] != 2 || dims[2] != 4) return 14;
        if (batches == 0) {{
            if (omx_batch_tensor_copy_to_host(b, si, first_batch_state, bsz * 2 * 4 * (int64_t)sizeof(float)) != OMX_OK) return 15;
        }}
        total_rows += bsz;
        batches++;
        omx_batch_free(b);
    }}
    if (total_rows != 19 || batches != 4) return 16;

    /* Reset rewinds epoch 0 to the exact same first batch */
    if (omx_loader_reset(ldr) != OMX_OK) return 17;
    if (omx_loader_next(ldr, &b) != OMX_OK || b == NULL) return 18;
    float again[40];
    int64_t si = omx_batch_find_tensor(b, "state");
    if (omx_batch_tensor_copy_to_host(b, si, again, sizeof(again)) != OMX_OK) return 19;
    if (memcmp(first_batch_state, again, sizeof(again)) != 0) return 20;
    omx_batch_free(b);

    omx_loader_free(ldr);
    omx_dataset_free(ds);
    printf("C_ABI_OK\\n");
    return 0;
}}
""")
    lib_so = ROOT / "build" / "libomxcore_robot.so"
    comp = subprocess.run(
        ["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "include"), str(c_src), str(lib_so),
         f"-Wl,-rpath,{lib_so.parent}", "-o", str(c_bin)],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(c_bin), str(synth_ds_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"rc={run.returncode} stderr={run.stderr}"
    assert run.stdout.strip() == "C_ABI_OK"


# ---------------------------------------------------------------------------
# 2. Fused Crop + Resize + Normalize (`float32` & `bfloat16`, CPU == GPU == Oracle)
# ---------------------------------------------------------------------------

def test_fused_crop_resize_normalize_and_bf16(robot, synth_ds_path):
    if not _gpu_usable(robot):
        pytest.skip("NVDEC / GPU required to decode H.264 synthetic cameras")

    crop = (4, 6, 36, 44)
    resize = (20, 26)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    with robot.open(synth_ds_path) as ds:
        # Decode raw uint8 frames on episode 1 (`frames` 0..5) as ground-truth input to reference transform
        raw_u8 = ds.decode(1, [0.0, 0.1, 0.2, 0.3], camera="observation.images.cam_hi", device="cpu").numpy()
        assert raw_u8.shape == (4, 3, 48, 64)

        for dtype_name, is_bf16, atol in [("float32", False, 1e-5), ("bfloat16", True, 2e-2)]:
            want = _ref_bilinear_crop_norm(raw_u8, crop=crop, resize=resize, mean=mean, std=std, bf16=is_bf16)
            results = {}
            for dev in ("cpu", "cuda"):
                with ds.loader(
                    batch_size=4,
                    cameras=["observation.images.cam_hi"],
                    episodes=[1],
                    where="frame_index < 4",
                    crop=crop,
                    resize=resize,
                    dtype=dtype_name,
                    mean="imagenet",
                    prefetch=0,
                    device=dev,
                    output="tensor",
                ) as ldr:
                    b = ldr.next()
                    assert b is not None
                    bt = b["frames"]
                    assert bt.dtype == dtype_name
                    assert bt.shape == (4, 1, 3, 20, 26)
                    assert bt.on_gpu is (dev == "cuda")
                    got = bt.numpy()[:, 0]  # (4, 3, 20, 26) float32
                    results[dev] = got
                    np.testing.assert_allclose(got, want, rtol=1e-5, atol=atol)

            # CPU and GPU kernels execute the same IEEE-754 RNE formula (within 1 bf16 ULP when CUDA FMA breaks a tie)
            if is_bf16:
                np.testing.assert_allclose(results["cpu"], results["cuda"], rtol=8e-3, atol=2e-5)
            else:
                np.testing.assert_allclose(results["cpu"], results["cuda"], rtol=1e-6, atol=1e-6)

            # In the robotics env where PyTorch is available, verify against F.interpolate(..., align_corners=False) too!
            try:
                import torch
                import torch.nn.functional as F
            except ImportError:
                torch = None
            if torch is not None:
                t_in = torch.from_numpy(raw_u8[:, :, 4:40, 6:50]).to(torch.float32) / 255.0
                t_rs = F.interpolate(t_in, size=resize, mode="bilinear", align_corners=False)
                t_m = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
                t_s = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
                t_norm = (t_rs - t_m) / t_s
                if is_bf16:
                    t_norm = t_norm.to(torch.bfloat16).to(torch.float32)
                np.testing.assert_allclose(results["cuda"], t_norm.numpy(), rtol=1e-5, atol=1e-5 if not is_bf16 else 8e-3)


# ---------------------------------------------------------------------------
# 3. Zero-Copy DLPack, `__cuda_array_interface__`, and Independent Tensor Lifetime
# ---------------------------------------------------------------------------

def test_zero_copy_dlpack_cuda_interface_and_lifetime(robot, synth_ds_path):
    with robot.open(synth_ds_path) as ds:
        # CPU zero-copy DLPack via NumPy (works in every environment without torch)
        with ds.loader(batch_size=3, cameras=[], episodes=[0], prefetch=0, device="cpu", output="tensor") as ldr:
            b = ldr.next()
            st = b["state"]
            arr = np.from_dlpack(st)
            assert arr.__array_interface__["data"][0] == st.data_ptr
            snap = arr.copy()
            b.close()
            # `arr` holds a DLPack reference to `_BatchOwner`, so memory remains valid after `b.close()`!
            np.testing.assert_array_equal(arr, snap)
            with pytest.raises(robot.ClosedError):
                _ = st.data_ptr

    if not _gpu_usable(robot):
        return

    ds_gpu = robot.open(synth_ds_path)
    ldr_gpu = ds_gpu.loader(
        batch_size=3,
        cameras=["observation.images.cam_hi"],
        delta_timestamps=[-0.1, 0.0],
        resize=(24, 32),
        dtype="bfloat16",
        prefetch=2,
        device="cuda",
        output="tensor",
    )
    b_gpu = ldr_gpu.next()
    ft = b_gpu["frames"]
    assert ft.on_gpu and ft.device == "cuda:0"
    cai = ft.__cuda_array_interface__
    assert cai["data"] == (ft.data_ptr, False)
    assert cai["shape"] == (3, 2, 3, 24, 32)
    assert cai["typestr"] == "<V2"
    raw_ptr = ft.data_ptr
    host_copy = ft.numpy()

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and torch.cuda.is_available():
        tt = ft.torch()
        assert tt.is_cuda and tt.dtype == torch.bfloat16
        assert tt.data_ptr() == raw_ptr  # zero-copy CUDA pointer identity!
        pm_t = b_gpu["pad_mask"].torch()
        assert pm_t.is_cuda and pm_t.dtype == torch.bool and pm_t.data_ptr() == b_gpu["pad_mask"].data_ptr
        # Close batch, loader, AND dataset while `tt` and `pm_t` are still alive on CUDA
        b_gpu.close()
        ldr_gpu.close()
        ds_gpu.close()
        np.testing.assert_array_equal(tt.float().cpu().numpy(), host_copy)
        assert pm_t.shape == (3, 2)
    else:
        b_gpu.close()
        ldr_gpu.close()
        ds_gpu.close()


# ---------------------------------------------------------------------------
# 4. Episode-Clamped `delta_timestamps`, Distinct Modalities, `tolerance`, & MCAP
# ---------------------------------------------------------------------------

def test_horizons_episode_clamping_distinct_modalities_and_tolerance(robot, synth_ds_path):
    with robot.open(synth_ds_path) as ds:
        # Episode 0 has 6 frames at timestamps [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        # Episode 1 has 8 frames at timestamps [0.0, 0.1, ..., 0.7]
        with ds.loader(
            batch_size=14,
            cameras=[],
            episodes=[0, 1],
            delta_timestamps={"state": [-0.2, -0.1, 0.0], "action": [0.0, 0.1, 0.2]},
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr:
            b = ldr.next()
            assert b.batch_size == 14
            assert "state_is_pad" in b and "action_is_pad" in b
            assert b.state.shape == (14, 3, 4)
            assert b.action.shape == (14, 3, 3)

            # Anchor 0 (ep 0, frame 0, t=0.0): state [-0.2, -0.1, 0.0] clamps first two steps to frame 0!
            assert b["state_is_pad"][0].tolist() == [True, True, False]
            np.testing.assert_allclose(b.state[0, 0], b.state[0, 2])
            np.testing.assert_allclose(b.state[0, 1], b.state[0, 2])
            assert b["action_is_pad"][0].tolist() == [False, False, False]

            # Anchor 5 (ep 0, frame 5, t=0.5 — last frame of ep 0): action [0.0, 0.1, 0.2] clamps last two steps to ep 0 frame 5
            # and NEVER bleeds into episode 1 (whose action starts at -5.0)!
            assert b["episode_index"][5] == 0 and b["frame_index"][5] == 5
            assert b["action_is_pad"][5].tolist() == [False, True, True]
            np.testing.assert_allclose(b.action[5, 1], b.action[5, 0])
            np.testing.assert_allclose(b.action[5, 2], b.action[5, 0])

            # Anchor 6 (ep 1, frame 0, t=0.0 — first frame of ep 1): state clamps to ep 1 frame 0 (10.0..), never ep 0!
            assert b["episode_index"][6] == 1 and b["frame_index"][6] == 0
            assert b["state_is_pad"][6].tolist() == [True, True, False]
            assert abs(float(b.state[6, 0, 0]) - 10.0) < 1e-6

        # Tolerance & direction check: at delta=-0.04s on 10Hz grid (0.0, 0.1, ...):
        # anchor frame 1 (t=0.1) + (-0.04) = 0.06 -> nearest is frame 1 (|0.1 - 0.06| = 0.04), backward is frame 0 (0.0, diff 0.06).
        with ds.loader(
            batch_size=2,
            cameras=[],
            episodes=[0],
            where="frame_index = 1",
            delta_timestamps=[-0.04, 0.0],
            direction="backward",
            tolerance=0.05,
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr_bw:
            b_bw = ldr_bw.next()
            # Backward picks t=0.0 (frame 0, state[0]=0.0), diff=0.06 > tolerance 0.05 -> pad_mask[0, 0] == True!
            assert abs(float(b_bw.state[0, 0, 0]) - 0.0) < 1e-6
            assert b_bw.pad_mask[0].tolist() == [True, False]

        with ds.loader(
            batch_size=2,
            cameras=[],
            episodes=[0],
            where="frame_index = 1",
            delta_timestamps=[-0.04, 0.0],
            direction="nearest",
            tolerance=0.05,
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr_nr:
            b_nr = ldr_nr.next()
            # Nearest picks t=0.1 (frame 1, state[0]=1.0), diff=0.04 <= tolerance 0.05 -> pad_mask[0, 0] == False!
            assert abs(float(b_nr.state[0, 0, 0]) - 1.0) < 1e-6
            assert b_nr.pad_mask[0].tolist() == [False, False]


def _mcap_rec(op: int, body: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(body)) + body


def _mcap_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _make_mini_mcap(path: Path) -> Path:
    """Minimal valid indexed ROS 2 `.mcap` bag with JSON `/joint_states` + `/cmd_vel` so `TIMESTAMP[ns]` loader path is tested."""
    magic = b"\x89MCAP0\r\n"
    header = _mcap_rec(0x01, _mcap_str("ros2") + _mcap_str("omx-test"))
    sch_js = _mcap_rec(0x03, struct.pack("<H", 1) + _mcap_str("sensor_msgs/msg/JointState") + _mcap_str("jsonschema") + _mcap_str("{}"))
    sch_tw = _mcap_rec(0x03, struct.pack("<H", 2) + _mcap_str("geometry_msgs/msg/Twist") + _mcap_str("jsonschema") + _mcap_str("{}"))
    ch_js = _mcap_rec(0x04, struct.pack("<HH", 1, 1) + _mcap_str("/joint_states") + _mcap_str("json") + struct.pack("<I", 0))
    ch_tw = _mcap_rec(0x04, struct.pack("<HH", 2, 2) + _mcap_str("/cmd_vel") + _mcap_str("json") + struct.pack("<I", 0))

    msgs = bytearray()
    base_ns = 1_700_000_000_000_000_000
    for i in range(6):
        t_ns = base_ns + i * 100_000_000  # 10 Hz
        js_payload = json.dumps({"position": [float(i), float(i + 10)], "velocity": [0.5, -0.5], "effort": []}).encode()
        msgs += _mcap_rec(0x05, struct.pack("<HIQQ", 1, i, t_ns, t_ns) + js_payload)
        tw_payload = json.dumps({"linear": {"x": float(i) * 0.1, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 1.0}}).encode()
        msgs += _mcap_rec(0x05, struct.pack("<HIQQ", 2, i, t_ns, t_ns) + tw_payload)

    data_end = _mcap_rec(0x0F, struct.pack("<I", 0))
    body_prefix = magic + header + sch_js + sch_tw + ch_js + ch_tw + bytes(msgs) + data_end
    summary_start = len(body_prefix)
    summary = sch_js + sch_tw + ch_js + ch_tw
    footer_body = struct.pack("<QQ", summary_start, 0)
    summary_crc = zlib.crc32(summary + bytes([0x02]) + struct.pack("<Q", 20) + footer_body) & 0xFFFFFFFF
    footer = _mcap_rec(0x02, footer_body + struct.pack("<I", summary_crc))
    path.write_bytes(body_prefix + summary + footer + magic)
    return path


def test_loader_on_mcap_timestamp_ns_dataset(robot, tmp_path):
    bag = _make_mini_mcap(tmp_path / "mini.mcap")
    with robot.open(bag) as ds:
        assert ds.reader == "mcap"
        with ds.loader(
            batch_size=3,
            cameras=[],
            state="joint_states.position",
            action="cmd_vel.twist",
            delta_timestamps=[-0.1, 0.0],
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr:
            assert ldr.anchor_count == 6
            b = ldr.next()
            assert b.state.shape == (3, 2, 2)
            assert b.action.shape == (3, 2, 6)
            assert b.pad_mask[0].tolist() == [True, False]
            assert b.pad_mask[1].tolist() == [False, False]
            np.testing.assert_allclose(b.state[1, 0], [0.0, 10.0])
            np.testing.assert_allclose(b.state[1, 1], [1.0, 11.0])


# ---------------------------------------------------------------------------
# 5. SQL `where` Filtering (Predicates, Subqueries over `episodes`/`moments`, Security)
# ---------------------------------------------------------------------------

def test_where_predicates_subqueries_and_refusals(robot, synth_ds_path):
    with robot.open(synth_ds_path) as ds:
        # Attach a MomentIndex on episode 2 only
        v = np.ones((2, 4), dtype=np.float32) * 0.5
        idx = robot.MomentIndex(dim=4).add(ds, [2, 2], [0.0, 0.2], v)
        ds.use_index(idx)

        # 1. Plain column + 1-based SQL vector element predicate (`v[1]` is element 0)
        with ds.loader(
            batch_size=10,
            cameras=[],
            where='frame_index >= 4 AND "observation.state"[1] >= 10.0',
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr1:
            # Only episode 1 (frames 4,5,6,7 -> state[1]=14..17) and episode 2 (frame 4 -> state[1]=24) match = 5 rows!
            assert ldr1.anchor_count == 5
            b1 = ldr1.next()
            assert b1["episode_index"].tolist() == [1, 1, 1, 1, 2]
            assert b1["frame_index"].tolist() == [4, 5, 6, 7, 4]

        # 2. Subquery over `episodes` + `tasks`
        with ds.loader(
            batch_size=10,
            cameras=[],
            where="episode_index IN (SELECT episode_index FROM episodes WHERE length = 8)",
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr2:
            assert ldr2.anchor_count == 8
            b2 = ldr2.next()
            assert set(b2["episode_index"].tolist()) == {1}

        # 3. Subquery over attached `moments`
        with ds.loader(
            batch_size=10,
            cameras=[],
            where="episode_index IN (SELECT episode FROM moments WHERE t >= 0.1)",
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr3:
            assert ldr3.anchor_count == 5
            b3 = ldr3.next()
            assert set(b3["episode_index"].tolist()) == {2}

        # 4. Empty matching set yields a valid 0-anchor, 0-batch loader (`list(ldr) == []`)
        with ds.loader(batch_size=4, cameras=[], where="frame_index > 999999", prefetch=0, device="cpu") as ldr_empty:
            assert ldr_empty.anchor_count == 0 and len(ldr_empty) == 0 and list(ldr_empty) == []

        # 5. Security & invalid `where` refusals
        for bad_where in [
            "1=1; SELECT 1",
            "episode_index IN (SELECT * FROM 'outside.parquet')",
            "nonexistent_col = 1",
            "1 = 1 ORDER BY frame_index",
        ]:
            with pytest.raises(robot.ArgError):
                ds.loader(batch_size=4, cameras=[], where=bad_where, prefetch=0, device="cpu")


# ---------------------------------------------------------------------------
# 6. Deterministic `(seed, epoch)` Shuffle, `reset()`, `drop_last`, & `prefetch` Parity
# ---------------------------------------------------------------------------

def test_deterministic_shuffle_epochs_drop_last_and_prefetch_parity(robot, synth_ds_path):
    with robot.open(synth_ds_path) as ds:
        # drop_last=False (19 / 4 -> 5 batches, last batch has 3) vs drop_last=True (4 batches of 4 = 16)
        with ds.loader(batch_size=4, cameras=[], drop_last=False, prefetch=0, device="cpu", output="numpy") as l_keep:
            assert len(l_keep) == 5
            sizes = [b.batch_size for b in l_keep]
            assert sizes == [4, 4, 4, 4, 3]
        with ds.loader(batch_size=4, cameras=[], drop_last=True, prefetch=0, device="cpu", output="numpy") as l_drop:
            assert len(l_drop) == 4
            sizes = [b.batch_size for b in l_drop]
            assert sizes == [4, 4, 4, 4]

        # Compare synchronous (`prefetch=0`) vs background pthread ring (`prefetch=3`) across 2 epochs!
        def collect_epoch_orders(prefetch: int) -> dict[int, list[tuple[int, int]]]:
            out: dict[int, list[tuple[int, int]]] = {}
            with ds.loader(
                batch_size=4,
                cameras=["observation.images.cam_lo"] if _gpu_usable(robot) else [],
                delta_timestamps=[-0.1, 0.0, 0.1],
                resize=(16, 24) if _gpu_usable(robot) else None,
                shuffle=True,
                seed=20261204,
                prefetch=prefetch,
                device="cuda" if _gpu_usable(robot) else "cpu",
                output="numpy",
            ) as ldr:
                for ep in (0, 1):
                    ldr.set_epoch(ep)
                    assert ldr.epoch == ep
                    pairs = []
                    for b in ldr:
                        pairs.extend(zip(b["episode_index"].tolist(), b["frame_index"].tolist()))
                    assert len(pairs) == 19
                    out[ep] = pairs
                # Partial-epoch consumption followed by set_epoch(0) reproduces epoch 0 identically!
                ldr.set_epoch(1)
                _ = ldr.next()  # leave background prefetch ring mid-flight and cancel cleanly!
                ldr.set_epoch(0)
                again = []
                for b in ldr:
                    again.extend(zip(b["episode_index"].tolist(), b["frame_index"].tolist()))
                assert again == out[0]
            return out

        sync_orders = collect_epoch_orders(0)
        async_orders = collect_epoch_orders(3)
        assert sync_orders[0] == async_orders[0]
        assert sync_orders[1] == async_orders[1]
        assert sync_orders[0] != sync_orders[1]
        assert sorted(sync_orders[0]) == sorted(sync_orders[1])  # true bijection of all 19 anchors


# ---------------------------------------------------------------------------
# 7. Up-Front `gpu_budget` Check (`BudgetError` / `OMX_E_BUDGET`)
# ---------------------------------------------------------------------------

def test_gpu_budget_refusal(robot, synth_ds_path):
    if not _gpu_usable(robot):
        pytest.skip("GPU required for gpu_budget enforcement test")
    with robot.open(synth_ds_path) as ds:
        with pytest.raises(robot.BudgetError) as exc_info:
            ds.loader(
                batch_size=4,
                cameras=["observation.images.cam_hi"],
                prefetch=2,
                device="cuda",
                gpu_budget=1024,  # 1 KiB — far smaller than 3 * batch_bytes + workspace
            )
        err = exc_info.value
        assert err.code == "OMX_E_BUDGET"
        assert err.needed is not None and err.needed > 1024
        assert err.available == 1024


# ---------------------------------------------------------------------------
# 8. SO-100 Item-for-Item Multi-Camera Policy Batch Oracle
# ---------------------------------------------------------------------------

def test_so100_item_for_item_oracle(robot):
    root = so100_root()
    if root is None or not _gpu_usable(robot):
        pytest.skip("SO-100 dataset + NVDEC GPU required for SO-100 oracle")

    deltas = {"observation.images.top": [-0.1, 0.0], "observation.images.wrist": [0.0], "state": [-0.1, 0.0], "action": [0.0, 0.1, 0.2]}
    resize = (96, 128)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    with robot.open(root) as ds:
        # Filter to the first 5 frames of episodes 0 and 3 (10 total anchors -> fast, cold, exact!)
        with ds.loader(
            batch_size=4,
            cameras=["observation.images.top", "observation.images.wrist"],
            delta_timestamps=deltas,
            resize=resize,
            mean="imagenet",
            episodes=[0, 3],
            where="frame_index < 5",
            shuffle=False,
            prefetch=2,
            device="cuda",
            output="numpy",
        ) as ldr:
            assert ldr.anchor_count == 10 and len(ldr) == 3

            # Build reference from `ds.windows` + `ds.decode` + `_ref_bilinear_crop_norm`
            anchors_tbl = ds.sql(
                "SELECT episode_index, frame_index, timestamp FROM frames "
                "WHERE episode_index IN (0, 3) AND frame_index < 5 ORDER BY episode_index, frame_index"
            )
            win_top = ds.windows(deltas["observation.images.top"], columns=["timestamp"], anchors=anchors_tbl)
            win_wri = ds.windows(deltas["observation.images.wrist"], columns=["timestamp"], anchors=anchors_tbl)
            win_st = ds.windows(deltas["state"], columns=["observation.state"], anchors=anchors_tbl)
            win_ac = ds.windows(deltas["action"], columns=["action"], anchors=anchors_tbl)

            anc_eps = anchors_tbl.column("episode_index").to_pylist()
            anc_fis = anchors_tbl.column("frame_index").to_pylist()
            anc_ts = anchors_tbl.column("timestamp").to_pylist()

            top_ts_2d = np.asarray(win_top.column("timestamp").to_pylist(), dtype=np.float64).reshape(10, 2)
            wri_ts_2d = np.asarray(win_wri.column("timestamp").to_pylist(), dtype=np.float64).reshape(10, 1)
            want_st = np.asarray(win_st.column("observation.state").to_pylist(), dtype=np.float32).reshape(10, 2, -1)
            want_ac = np.asarray(win_ac.column("action").to_pylist(), dtype=np.float32).reshape(10, 3, -1)
            want_top_pad = np.asarray(win_top.column("is_pad").to_pylist(), dtype=bool).reshape(10, 2)
            want_ac_pad = np.asarray(win_ac.column("is_pad").to_pylist(), dtype=bool).reshape(10, 3)

            row_cursor = 0
            for b in ldr:
                bsz = b.batch_size
                sl = slice(row_cursor, row_cursor + bsz)
                assert b["episode_index"].tolist() == anc_eps[sl]
                assert b["frame_index"].tolist() == anc_fis[sl]
                np.testing.assert_allclose(b["timestamp"], anc_ts[sl], atol=1e-6)
                np.testing.assert_allclose(b.state, want_st[sl], atol=1e-6)
                np.testing.assert_allclose(b.action, want_ac[sl], atol=1e-6)
                np.testing.assert_array_equal(b["observation.images.top_is_pad"], want_top_pad[sl])
                np.testing.assert_array_equal(b.pad_mask, want_top_pad[sl])
                np.testing.assert_array_equal(b["action_is_pad"], want_ac_pad[sl])

                # Decode exact expected camera frames for this batch and apply reference crop+resize+norm
                pairs_top = [(anc_eps[row_cursor + i], float(top_ts_2d[row_cursor + i, s])) for i in range(bsz) for s in range(2)]
                raw_top = ds.decode(pairs_top, camera="observation.images.top", device="cuda").numpy()
                want_top = _ref_bilinear_crop_norm(raw_top, crop=None, resize=resize, mean=mean, std=std).reshape(bsz, 2, 3, 96, 128)
                np.testing.assert_allclose(b["observation.images.top"], want_top, rtol=1e-5, atol=1e-5)
                np.testing.assert_array_equal(b.frames, b["observation.images.top"])

                pairs_wri = [(anc_eps[row_cursor + i], float(wri_ts_2d[row_cursor + i, 0])) for i in range(bsz)]
                raw_wri = ds.decode(pairs_wri, camera="observation.images.wrist", device="cuda").numpy()
                want_wri = _ref_bilinear_crop_norm(raw_wri, crop=None, resize=resize, mean=mean, std=std).reshape(bsz, 1, 3, 96, 128)
                np.testing.assert_allclose(b["observation.images.wrist"], want_wri, rtol=1e-5, atol=1e-5)

                row_cursor += bsz
            assert row_cursor == 10


# ---------------------------------------------------------------------------
# 9. Review Regression Suite: Sticky Worker Error, Auto-Epoch, `OWN_FRAMES` Lifetime, & Extreme Deltas
# ---------------------------------------------------------------------------

class _ToyOwnSource:
    def __init__(self, fail_episode: list[int | None], closed_log: list[bool]):
        self._fail_episode = fail_episode
        self._closed_log = closed_log
        self.closed = False

    def info(self) -> dict:
        return {"fps": 10.0, "repo": "test/f251_own", "robot": "toy", "cameras": ["cam"], "source_format": "toy_own"}

    def table(self, name: str) -> pa.Table:
        if name == "tasks":
            return pa.table({"task_index": pa.array([0], type=pa.int64()), "task": pa.array(["hold"], type=pa.string())})
        if name == "episodes":
            return pa.table({
                "episode_index": pa.array([0, 1], type=pa.int64()),
                "length": pa.array([4, 4], type=pa.int64()),
                "task": pa.array(["hold", "hold"], type=pa.string()),
                "seconds": pa.array([0.4, 0.4], type=pa.float64()),
            })
        if name == "frames":
            eps = [0] * 4 + [1] * 4
            fis = [0, 1, 2, 3, 0, 1, 2, 3]
            idx = list(range(8))
            ts = [fi * 0.1 for fi in fis]
            st = [[float(e * 10 + fi), 1.0] for e, fi in zip(eps, fis)]
            ac = [[float(fi), -1.0] for fi in fis]
            return pa.table({
                "episode_index": pa.array(eps, type=pa.int64()),
                "frame_index": pa.array(fis, type=pa.int64()),
                "index": pa.array(idx, type=pa.int64()),
                "task_index": pa.array([0] * 8, type=pa.int64()),
                "timestamp": pa.array(ts, type=pa.float32()),
                "observation.state": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.asarray(st, dtype=np.float32).reshape(-1), type=pa.float32()), 2
                ),
                "action": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.asarray(ac, dtype=np.float32).reshape(-1), type=pa.float32()), 2
                ),
            })
        raise KeyError(name)

    def frame_size(self, camera: str, episode: int) -> tuple[int, int]:
        return (8, 12)

    def decode(self, camera: str, episodes, times) -> np.ndarray:
        if self.closed:
            raise RuntimeError("use-after-close on _ToyOwnSource")
        fail_ep = self._fail_episode[0]
        out = np.zeros((len(episodes), 3, 8, 12), dtype=np.uint8)
        for i, (ep, t) in enumerate(zip(episodes, times)):
            if fail_ep is not None and int(ep) == fail_ep:
                raise RuntimeError(f"injected decode failure on episode {ep}")
            out[i, 0] = int(ep) * 50 + int(round(float(t) * 10.0))
            out[i, 1] = 77
            out[i, 2] = 123
        return out

    def close(self) -> None:
        self.closed = True
        self._closed_log.append(True)


class _ToyOwnReader:
    kind = "reader"
    name = "f251_own_test"
    version = "1"
    abi = 1
    caps = {"own_frames", "thread_safe"}

    def __init__(self):
        self.fail_episode: list[int | None] = [None]
        self.closed_log: list[bool] = []

    def probe(self, path: str) -> int:
        return 95 if str(path).endswith(".f251own") else 0

    def open(self, path: str, options=None) -> _ToyOwnSource:
        return _ToyOwnSource(self.fail_episode, self.closed_log)


_TOY_OWN_READER: _ToyOwnReader | None = None


def _get_toy_own_reader(robot) -> _ToyOwnReader:
    global _TOY_OWN_READER
    if _TOY_OWN_READER is None:
        from omxcore.robot import plugins
        _TOY_OWN_READER = _ToyOwnReader()
        plugins.register(_TOY_OWN_READER)
    _TOY_OWN_READER.fail_episode[0] = None
    _TOY_OWN_READER.closed_log.clear()
    return _TOY_OWN_READER


def test_sticky_worker_error_no_deadlock_and_epoch_recovery(robot, tmp_path):
    toy = _get_toy_own_reader(robot)
    marker = tmp_path / "fail_mid_stream.f251own"
    marker.write_text("own")

    # Episode 0 (batch 0, 4 frames) succeeds; Episode 1 (batch 1, 4 frames) fails in background worker (`prefetch=2`).
    toy.fail_episode[0] = 1
    with robot.open(marker, reader="f251_own_test") as ds:
        ldr = ds.loader(batch_size=4, cameras=["cam"], prefetch=2, shuffle=False, device="cpu", output="numpy")
        try:
            b0 = ldr.next()
            assert b0 is not None and b0.batch_size == 4
            assert b0["episode_index"].tolist() == [0, 0, 0, 0]

            # Batch 1 raises PluginError from the worker thread
            with pytest.raises(robot.PluginError, match=r"f251_own_test.*decode"):
                ldr.next()

            # Subsequent next() MUST re-raise sticky error immediately instead of deadlocking on cv_cons!
            with pytest.raises(robot.PluginError, match=r"f251_own_test.*decode"):
                ldr.next()

            # Clearing the fault and calling reset() / set_epoch() recovers cleanly!
            toy.fail_episode[0] = None
            ldr.reset()
            batches = list(ldr)
            assert [b.batch_size for b in batches] == [4, 4]
        finally:
            ldr.close()  # Must join cleanly without hanging on self._lock or cv_prod

        # Synchronous mode (`prefetch=0`) also records sticky error and recovers on reset()
        toy.fail_episode[0] = 1
        with ds.loader(batch_size=4, cameras=["cam"], prefetch=0, shuffle=False, device="cpu", output="numpy") as ldr_sync:
            assert ldr_sync.next().batch_size == 4
            with pytest.raises(robot.PluginError, match=r"f251_own_test.*decode"):
                ldr_sync.next()
            with pytest.raises(robot.PluginError, match=r"f251_own_test.*decode"):
                ldr_sync.next()
            toy.fail_episode[0] = None
            ldr_sync.reset()
            assert [b.batch_size for b in ldr_sync] == [4, 4]
            # Abandoning an iteration partway and iterating again advances/rewinds cleanly
            for b in ldr_sync:
                assert b.batch_size == 4
                break
            assert [b.batch_size for b in ldr_sync] == [4, 4]


def test_own_frames_and_lerobot_dataset_close_while_loader_iterates(robot, synth_ds_path, tmp_path):
    # 1. OWN_FRAMES dataset closed BEFORE loader iterates (with background prefetch=2!)
    toy = _get_toy_own_reader(robot)
    marker = tmp_path / "lifetime.f251own"
    marker.write_text("own")

    ds_own = robot.open(marker, reader="f251_own_test")
    ldr_own = ds_own.loader(batch_size=3, cameras=["cam"], prefetch=2, shuffle=False, device="cpu", output="numpy")
    ds_own.close()
    assert ds_own.closed
    # ArcPointer[OwnSource] keeps plugin source open while loader is alive!
    assert toy.closed_log == []
    seen = sum(b.batch_size for b in ldr_own)
    assert seen == 8
    ldr_own.close()
    assert toy.closed_log == [True]

    # 2. LeRobot dataset closed while loader is open and iterating
    ds_lr = robot.open(synth_ds_path)
    ldr_lr = ds_lr.loader(batch_size=5, cameras=[], prefetch=2, shuffle=True, seed=99, device="cpu", output="numpy")
    ds_lr.close()
    assert ds_lr.closed
    assert sum(b.batch_size for b in ldr_lr) == 19
    ldr_lr.close()


def test_auto_epoch_advance_drop_last_underflow_dlpack_close_and_extreme_deltas(robot, synth_ds_path, tmp_path):
    with robot.open(synth_ds_path) as ds:
        # 1. Repeated `for b in ldr:` with `shuffle=True` auto-advances epoch (0 -> 1 -> 2)
        with ds.loader(batch_size=6, cameras=[], shuffle=True, seed=42, prefetch=2, device="cpu", output="numpy") as ldr:
            epochs_seen = []
            orders = []
            for _ in range(3):
                order = []
                for b in ldr:
                    order.extend(zip(b["episode_index"].tolist(), b["frame_index"].tolist()))
                epochs_seen.append(ldr.epoch)
                orders.append(order)
            assert epochs_seen == [0, 1, 2]
            assert orders[0] != orders[1] and orders[1] != orders[2]
            # Explicit reset() re-runs the SAME epoch (epoch 2)
            ldr.reset()
            again_e2 = []
            for b in ldr:
                again_e2.extend(zip(b["episode_index"].tolist(), b["frame_index"].tolist()))
            assert ldr.epoch == 2 and again_e2 == orders[2]

        # With `shuffle=False`, repeated `for b in ldr:` keeps epoch == 0 and repeats exact order
        want_pairs = [(0, i) for i in range(6)] + [(1, i) for i in range(8)] + [(2, i) for i in range(5)]
        with ds.loader(batch_size=6, cameras=[], shuffle=False, prefetch=0, device="cpu", output="numpy") as ldr_ns:
            for _ in range(2):
                rows = [
                    (int(e), int(f))
                    for b in ldr_ns
                    for e, f in zip(b["episode_index"].tolist(), b["frame_index"].tolist())
                ]
                assert ldr_ns.epoch == 0 and rows == want_pairs

        # 2. `drop_last=True` when `N < batch_size` produces 0 batches cleanly
        with ds.loader(batch_size=64, cameras=[], drop_last=True, prefetch=2, device="cpu", output="numpy") as ldr_zero:
            assert ldr_zero.anchor_count == 19
            assert len(ldr_zero) == 0
            assert list(ldr_zero) == []

        # 3. `Batch.close()` while multiple live DLPack views are held
        with ds.loader(batch_size=4, cameras=[], episodes=[0], prefetch=0, device="cpu", output="tensor") as ldr_dl:
            b = ldr_dl.next()
            v_state = np.from_dlpack(b["state"])
            v_act = np.from_dlpack(b["action"])
            want_state = v_state.copy()
            want_act = v_act.copy()
            b.close()
            assert b.closed
            np.testing.assert_array_equal(v_state, want_state)
            np.testing.assert_array_equal(v_act, want_act)
            with pytest.raises(robot.ClosedError):
                _ = b["state"].data_ptr

        # 4. Extreme `delta_timestamps` (`[-1e15, 0.0, 1e15]`) saturate cleanly on FLOAT timestamps
        with ds.loader(
            batch_size=6,
            cameras=[],
            episodes=[0],
            delta_timestamps=[-1e15, 0.0, 1e15],
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr_huge_f:
            b_hf = ldr_huge_f.next()
            assert b_hf.state.shape == (6, 3, 4)
            assert b_hf.pad_mask[2].tolist() == [True, False, True]
            # Step 0 clamped to ep 0 frame 0; step 2 clamped to ep 0 frame 5
            np.testing.assert_allclose(b_hf.state[2, 0], b_hf.state[0, 1])
            np.testing.assert_allclose(b_hf.state[2, 2], b_hf.state[5, 1])

    # 5. Extreme `delta_timestamps` (`[-1e15, 0.0, 1e15]`) saturate without Int64 overflow on TIMESTAMP[ns] MCAP!
    bag = _make_mini_mcap(tmp_path / "huge_delta.mcap")
    with robot.open(bag) as ds_mcap:
        with ds_mcap.loader(
            batch_size=6,
            cameras=[],
            state="joint_states.position",
            action="cmd_vel.twist",
            delta_timestamps=[-1e15, 0.0, 1e15],
            prefetch=0,
            device="cpu",
            output="numpy",
        ) as ldr_huge_ns:
            b_hns = ldr_huge_ns.next()
            assert b_hns.state.shape == (6, 3, 2)
            assert b_hns.pad_mask[2].tolist() == [True, False, True]
            np.testing.assert_allclose(b_hns.state[2, 0], [0.0, 10.0])
            np.testing.assert_allclose(b_hns.state[2, 2], [5.0, 15.0])

