"""The omxcore robot quick start (docs/design/robot-api.md section 0): `pixi run robot-quickstart-py [OUT]`.

Opens a LeRobot dataset from the Hugging Face cache (downloaded once when it is not there), prints it, runs SQL, decodes
frames, finds the episodes most like episode 3 and exports them as a LeRobot v3 dataset into OUT (default
out/picked; it must be new or empty). tests/test_robot_examples.py runs it and checks what it prints.
"""
import sys

import omxcore.robot as robot

out = sys.argv[1] if len(sys.argv) > 1 else "out/picked"

ds = robot.open("lerobot/svla_so100_pickplace")          # a folder, or a Hugging Face repo id (cached, else fetched once)
print(ds)                                                # <Dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, ...>
for row in ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task").to_pylist():   # a pyarrow Table
    print(f"{row['n']:>4} episodes  {row['task']}")
px = ds.decode(3, [0.0, 0.5, 1.0])                       # Frames (3, 3, 480, 640) uint8: on the GPU when there is one
print(px)                                                # torch.from_dlpack(px): zero copy
index = ds.embed("meancolor", fps=1)                     # the embedder is a plugin (meancolor: native, no model; or "embeddinggemma")
hits = ds.search(like=3, where="seconds > 10", k=5)      # episodes like episode 3 (by example), best first
for h in hits.to_pylist():                               # a pyarrow Table, one row a hit
    print(f"episode {h['episode']:>3}  score {h['score']:.4f}  {h['task']}")
print(ds.export(out, episodes=hits))                     # a LeRobot v3 dataset `lerobot` trains on
