"""Audit captured device outputs using only Python's standard library."""
from pathlib import Path
from struct import unpack
import sys


def check(folder, dtype):
    data = Path(folder)
    fmt = {"int8": "b", "uint8": "B", "fp16": "e"}[dtype]
    offset = 128 if dtype == "uint8" else 0

    def read(name):
        return unpack("<1024" + fmt, (data / (name + ".raw")).read_bytes())

    x, y, cpu = map(read, ("x", "y", "cpu"))
    ref = tuple(a + b - offset for a, b in zip(x, y))
    if ref != cpu:
        raise ValueError(f"{dtype}: invalid CPU reference")
    got = read("direct")
    raw = (data / "direct.raw").read_bytes()
    exact = all((data / f"out{i}/Result_0/sum_native.raw").read_bytes() == raw for i in (1, 2))
    error = [abs(a - b) for a, b in zip(got, ref)]
    print(f"{dtype} cpu_reference_ok=1 reloads_bit_exact={int(exact)} n={len(got)} "
          f"zeros={got.count(0)} mismatches={sum(v != 0 for v in error)} max_abs_error={max(error)}")
    return exact and got == ref


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work/sm8735")
    results = [check(root / ("graph-" + ty), ty) for ty in ("int8", "uint8", "fp16")]
    sys.exit(0 if all(results) else 1)
