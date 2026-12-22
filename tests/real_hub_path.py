"""Import this before `huggingface_hub` in a test that compares file paths with the reference: the engine names a dataset's files by their
real path, the reference by the path it was given. When ~/.cache/huggingface is a link (here since 2026-12-17) one file then has two
names; this gives both sides the real folder. Not for every test: the recorded examples print the usual path."""
import os

os.environ["HF_HUB_CACHE"] = os.path.realpath(os.environ.get("HF_HUB_CACHE") or
                                              os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
