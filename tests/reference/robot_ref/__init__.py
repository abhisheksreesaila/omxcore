"""The reference implementation of the robot verbs (torch / pyarrow / torchcodec / DuckDB): the oracle every native verb is
tested against (docs/design/robot-api.md 1.1). It left the package in F-243: nothing in `omxcore.robot` imports it, and it is
not installed. Tests import it as `robot_ref` (tests/conftest.py puts tests/reference on sys.path):

    from robot_ref.dataset import open_lerobot
    from robot_ref.search import Index

`decode` and `search` import torch (the robotics env); `dataset` and `exporter` need only pyarrow.
"""
