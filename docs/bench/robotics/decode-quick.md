# F-232 decode (quick: small sizes, correctness first; times are not for publication)

Run 2026-11-14 00:55:06 on NVIDIA GeForce RTX 3090, 24576 MiB, 615.78.08, 4, 16; engine be502d4 (lib 39e2efc0f939).

Machine before: load [10.34, 14.15, 10.99], GPU 0, 53, 24576, 44, 210, 20.85, 3 other GPU process(es); quiet: 3 other compute process(es) on GPU 0: ['3163, /usr/lib/voxtype/voxtype-osd-gtk4, 6 MiB', '3517, /opt/1Password/1password --type=gpu-process --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=3426 --enable-crash-reporter=8fa02b1a-6014-49eb-85ed-7facc218d4c9?no_channel --user-data-dir=/home/abhisheksreesaila/.config/1Password --gpu-preferences=UAAAAAAAAAAgAQAEAAAAAAAAAAAAAGAAAQAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAYAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAA --shared-files --field-trial-handle=3?i?4122937246347285540?13321372115718729650?262144 --enable-features=PdfUseShowSaveFilePicker --disable-features=DropInputEventsWhilePaintHolding?LocalNetworkAccessChecks?ScreenAIOCREnabled?SpareRendererForSitePerProcess?TraceSiteInstanceGetProcessCreation --variations-seed-version --pseudonymization-salt-handle=7?i?2819523403723307909?13231731440689165039?4 --trace-process-track-uuid=3190708988185955192, 6 MiB', '13476, /usr/lib/chromium/chromium --type=gpu-process --gpu-recent-crash-count=0 --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=13434 --enable-crash-reporter=?Arch Linux --change-stack-guard-on-fork=enable --gpu-preferences=YAAAAAAAAAAgAQAEAAAAAAAAAAAAAGAASAAAAAAAAAABAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAMAAAAAQAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAA== --shared-files --metrics-shmem-handle=4?i?16987739578643168542?11454279556028888604?262144 --field-trial-handle=3?i?9382230294770642993?4958035387833626422?262144 --enable-features=OverlayScrollbar?SingleAxisScrollContainers?TouchpadOverscrollHistoryNavigation --variations-seed-version --pseudonymization-salt-handle=7?i?11587125249189721746?4164397930883674815?4 --trace-process-track-uuid=3190708988185955192, 6 MiB']; load average 10.34 > 2.0.
Machine after: load [7.95, 13.05, 10.75], GPU 1, 127, 24576, 50, 1785, 121.89.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| case | work | tool | warm ms median (min-max) | frames/s | first call ms | max MAD / why not counted |
|---|---|---|---|---|---|---|
| sparse_libero | 194 frames / 6 files | engine_device | 38.569 (35.776-38.978) | 5,030 | 783.78 | - |
| sparse_libero | 194 frames / 6 files | dali | 175.847 (168.370-177.343) | 1,103 | 3421.04 | 1.055 |
| dense_libero | 120 frames / 2 files | engine_device | 13.584 (12.867-14.671) | 8,834 | 548.3 | - |
| dense_libero | 120 frames / 2 files | dali | 41.071 (40.859-45.141) | 2,922 | 371.8 | 1.053 |
| manyfiles_libero | 16 frames / 4 files | engine_device | 3.454 (3.367-3.656) | 4,633 | 601.89 | - |
| manyfiles_libero | 16 frames / 4 files | dali | 60.616 (60.415-61.126) | 264 | 717.71 | 1.085 |
| sparse_so100 | 84 frames / 1 files | engine_device | 42.399 (41.568-46.692) | 1,981 | 285.44 | - |
| sparse_so100 | 84 frames / 1 files | dali | 44.229 (40.914-45.742) | 1,899 | 1316.33 | 1.097 |
| dense_so100 | 180 frames / 1 files | engine_device | 48.002 (45.166-49.087) | 3,750 | 315.04 | - |
| dense_so100 | 180 frames / 1 files | dali | 57.521 (54.927-58.459) | 3,129 | 459.59 | 1.078 |

Notes:
- frames/s = frames / warm median; first_call = opening decoders (and DALI reading the files into memory) plus the first decode
- check: per-frame mean absolute difference vs engine_device <= 3.0/255 (every frame in --quick, 400 evenly spaced in a full run)
- DALI's AV1 support on Ampere: fn.decoders.video ('mixed') and fn.experimental.readers.video decode AV1 on the 3090; the legacy fn.readers.video refuses it ('Unhandled codec 222')
