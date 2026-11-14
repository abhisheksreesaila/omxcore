# F-228: reading only some columns of a Parquet file (`read_parquet(path, columns)`), and LeRobot's list<float> state / action read as
# VECTOR from a dataset in the Hugging Face cache when there is one. Every list type against pyarrow: tests/test_mojo_list_parquet.py.
from std.os import getenv
from std.os.path import exists
from omxcore import Table, INT, TEXT, FLOAT, VECTOR, write_parquet, read_parquet


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def test_projection() raises:
    var t = Table.empty()
    var id = t.add_column("id", INT)
    var w = t.add_column("w", TEXT)
    var v = t.add_vector_column("v", 2)
    for r in range(4):
        t.append(id, Int64(r))
        t.append_text(w, "w" + String(r % 2))
        var x = List[Float32]()
        x.append(Float32(r))
        x.append(Float32(-r))
        t.append_vector(v, x)
    write_parquet("proj.parquet", t)
    var cols = List[String]()
    cols.append("v")
    cols.append("id")
    var r = read_parquet("proj.parquet", cols)
    expect(r.table.columns() == 2 and r.table.name(0) == "id" and r.table.name(1) == "v", "the columns asked, in the file's order")
    expect(r.table.rows() == 4 and r.table.get(0, 3) == 3 and r.table.vector(1, 3)[1] == -3, "their values")
    var none = List[String]()
    none.append("nope")
    try:
        _ = read_parquet("proj.parquet", none)
        raise Error("FAILED: an unknown column read")
    except e:
        expect("column `nope` not found" in String(e), "an unknown column raises: " + String(e))


def test_lerobot_state_and_action() raises:
    var f = getenv("HOME") + "/.cache/huggingface/hub/datasets--lerobot--svla_so100_pickplace/snapshots/728583b5eaf9e739a7f119e2def466fa1d552402/data/chunk-000/file-000.parquet"
    if not exists(f):
        print("skip: SO-100 pick-place is not in the Hugging Face cache")
        return
    var r = read_parquet(f)
    var a = r.table.column("action")
    var s = r.table.column("observation.state")
    expect(r.table.kind(a) == VECTOR and r.table.dim(a) == 6 and r.table.dim(s) == 6, "list<float> of 6 as VECTOR(6)")
    expect(r.table.rows() == 19631, "every frame")


def main() raises:
    test_projection()
    test_lerobot_state_and_action()
    print("ok")
