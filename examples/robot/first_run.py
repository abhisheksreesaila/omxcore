import sys

import numpy as np
import omxcore.robot as robot

out = sys.argv[1] if len(sys.argv) > 1 else "picked"         # where the new dataset goes

ds = robot.open("lerobot/svla_so100_pickplace")              # or a folder, or a ROS 2 .mcap bag
print(ds)

longest = ds.sql("SELECT episode_index, length FROM episodes ORDER BY length DESC LIMIT 3")
print(longest.to_pylist())

print(ds.decode(3, [0.0, 0.5, 1.0]))                         # episode 3 at three moments


class Colours:                                               # your own model goes here
    kind, name, caps = "embedder", "colours", {"host_input"}
    model_id, dim, normalized = "colours@1", 48, True

    def embed_frames(self, frames):                          # uint8, (n, 3, height, width)
        n, c, h, w = frames.shape
        v = frames.reshape(n, c, 4, h // 4, 4, w // 4).mean((3, 5)).reshape(n, -1)
        v -= v.mean(1, keepdims=True)
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype("float32")

    def embed_text(self, texts):
        raise NotImplementedError


ds.embed(Colours(), fps=1)                                   # one moment a second
hits = ds.search(like=3, k=5)                                # the episodes most like episode 3
for h in hits.to_pylist():
    print(f"episode {h['episode']:>2}   {h['score']:.4f}")

print(ds.export(out, episodes=hits))                         # a LeRobot v3 dataset, ready to train on
