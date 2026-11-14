# F-232 search (quick: small sizes, correctness first; times are not for publication)

Run 2026-11-14 00:59:43 on NVIDIA GeForce RTX 3090, 24576 MiB, 615.78.08, 4, 16; engine be502d4 (lib 39e2efc0f939).

Machine before: load [7.49, 10.37, 10.19], GPU 0, 571, 24576, 55, 1785, 121.69, 4 other GPU process(es); quiet: 4 other compute process(es) on GPU 0: ['3163, /usr/lib/voxtype/voxtype-osd-gtk4, 6 MiB', '3517, /opt/1Password/1password --type=gpu-process --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=3426 --enable-crash-reporter=8fa02b1a-6014-49eb-85ed-7facc218d4c9?no_channel --user-data-dir=/home/abhisheksreesaila/.config/1Password --gpu-preferences=UAAAAAAAAAAgAQAEAAAAAAAAAAAAAGAAAQAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAYAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAgAAAAAAAAA --shared-files --field-trial-handle=3?i?4122937246347285540?13321372115718729650?262144 --enable-features=PdfUseShowSaveFilePicker --disable-features=DropInputEventsWhilePaintHolding?LocalNetworkAccessChecks?ScreenAIOCREnabled?SpareRendererForSitePerProcess?TraceSiteInstanceGetProcessCreation --variations-seed-version --pseudonymization-salt-handle=7?i?2819523403723307909?13231731440689165039?4 --trace-process-track-uuid=3190708988185955192, 6 MiB', '13476, /usr/lib/chromium/chromium --type=gpu-process --gpu-recent-crash-count=0 --ozone-platform=wayland --render-node-override=/dev/dri/renderD128 --crashpad-handler-pid=13434 --enable-crash-reporter=?Arch Linux --change-stack-guard-on-fork=enable --gpu-preferences=YAAAAAAAAAAgAQAEAAAAAAAAAAAAAGAASAAAAAAAAAABAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAMAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAMAAAAAQAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAA== --shared-files --metrics-shmem-handle=4?i?16987739578643168542?11454279556028888604?262144 --field-trial-handle=3?i?9382230294770642993?4958035387833626422?262144 --enable-features=OverlayScrollbar?SingleAxisScrollContainers?TouchpadOverscrollHistoryNavigation --variations-seed-version --pseudonymization-salt-handle=7?i?11587125249189721746?4164397930883674815?4 --trace-process-track-uuid=3190708988185955192, 6 MiB']; load average 7.49 > 2.0.
Machine after: load [7.49, 10.37, 10.19], GPU 39, 571, 24576, 56, 1785, 128.77.

Versions: numpy 2.2.6, pyarrow 26.0.1, torch 2.15.0+cu132, torchcodec 0.17.0+cu130, av 15.1.0, nvidia.dali 2.4.0, faiss 1.14.1, lancedb 0.41.0, duckdb 1.5.6, polars 1.34.0, lerobot 0.7.0, torch.cuda 13.2

| pool | case | tool | ms/query median (min-max) | build ms | check |
|---|---|---|---|---|---|
| rand100k_64 | k10_none | faiss_gpu | 0.254 (0.241-0.281) | 339.0 | equal |
| rand100k_64 | k10_none | engine_gpu | 0.184 (0.180-0.190) | 208.5 | equal |
| rand100k_64 | k10_f10 | faiss_gpu | 0.076 (0.067-0.083) | 339.0 | equal |
| rand100k_64 | k10_f10 | engine_gpu | 0.213 (0.209-0.215) | 208.5 | equal |
| rand100k_64 | k10_f50 | faiss_gpu | 0.152 (0.150-0.157) | 339.0 | equal |
| rand100k_64 | k10_f50 | engine_gpu | 0.217 (0.210-0.241) | 208.5 | equal |
| rand100k_64 | k100_none | faiss_gpu | 0.293 (0.288-0.327) | 339.0 | equal |
| rand100k_64 | k100_none | engine_gpu | 0.238 (0.234-0.249) | 208.5 | equal |
| rand100k_64 | k100_f10 | faiss_gpu | 0.093 (0.088-0.098) | 339.0 | equal |
| rand100k_64 | k100_f10 | engine_gpu | 0.269 (0.266-0.274) | 208.5 | equal |
| rand100k_64 | k100_f50 | faiss_gpu | 0.192 (0.183-0.195) | 339.0 | equal |
| rand100k_64 | k100_f50 | engine_gpu | 0.267 (0.265-0.277) | 208.5 | equal |
| rand100k_64 | by_example_k10 | faiss_gpu | 0.054 (0.052-0.056) | 339.0 | equal |
| rand100k_64 | by_example_k10 | engine_gpu | 0.092 (0.090-0.110) | 208.5 | equal |

Notes:
- time = per-query latency (batch 1), median (min-max) over repeats x queries; build = load + index + upload, outside the query times
- equal = k distinct ids passing the filter whose exact float64 scores equal the exact top-k within 2e-05
- 10M x 768 (30.7 GB float32) is not run: no exact index of it fits the 3090's 24 GB
- engine_sql_* runs rows only: SQL has no group-mean unit (VEC_GROUP_MAX only); its time includes parse and plan
