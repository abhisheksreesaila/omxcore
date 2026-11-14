"""SQL over a robot dataset, vectors included (the robotics docs' SQL quick start): `pixi run robot-sql-py`.

The tables are `episodes`, `frames` and `tasks`, plus `moments` once an index is attached. A `?` binds a float32 vector, so
nearest-k is `ORDER BY dot(v, ?) DESC LIMIT k`. tests/test_robot_examples.py runs it and checks what it prints against
examples/robot/output/sql.py.txt.
"""
import numpy as np
import pyarrow.compute as pc

import omxcore.robot as robot

ds = robot.open("lerobot/svla_so100_pickplace")

# the tables: the three longest episodes, and a few frames of one
print(ds.sql("SELECT episode_index, length, seconds FROM episodes ORDER BY length DESC LIMIT 3").to_pylist())
print(ds.sql("SELECT frame_index, timestamp FROM frames WHERE episode_index = 3 AND frame_index < 3").to_pylist())

# a vector column: observation.state is the arm's 6 joint positions a frame; rank the frames by dot with q
q = np.array([0, 0, 0, 0, 0, 1], np.float32)
print(ds.sql('SELECT episode_index, frame_index, dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 3', q).to_pylist())

# moments: embed one moment a second (meancolor, no model); the index is then the table `moments`. A VECTOR is read in SQL
# only through dot(v, ?): take the query, episode 3's moment at 2 s, from the index's pyarrow table
m = ds.embed("meancolor", fps=1).table
like = m.filter(pc.and_(pc.equal(m["episode"], 3), pc.equal(m["t"], 2.0)))["vector"][0].values.to_numpy()
print(ds.sql("SELECT episode, max(dot(vector, ?)) AS s FROM moments WHERE episode <> 3 GROUP BY episode ORDER BY s DESC LIMIT 3",
             like).column("episode").to_pylist())
