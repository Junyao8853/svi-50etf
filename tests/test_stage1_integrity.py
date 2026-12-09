# -*- coding: utf-8 -*-
"""Final integrity check for the Stage-1 deliverable."""
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

TAB = Path("results/tables")
m = json.load(io.open("results/meta/dataset_manifest.json", encoding="utf-8"))


def sha(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


print("== manifest hash check ==")
ok = True
for name, rec in m["files"].items():
    p = TAB / name
    if not p.exists():
        print(f"  MISSING {name}")
        ok = False
        continue
    same = sha(p) == rec["sha256"]
    ok &= same
    print(f"  {'OK  ' if same else 'FAIL'} {name}")
print("all hashes match:", ok)
print("unowned files present:", m["unowned_files_present"])

print()
print("== invariants ==")
d = pd.read_csv(TAB / "cleaned_option_surface_data.csv")
f = pd.read_csv(TAB / "cleaning_funnel.csv")
checks = {
    "quotes == funnel last step": len(d) == int(f["quotes"].iloc[-1]),
    "slices == manifest": d.groupby(["trade_date", "expiry"]).ngroups == m["n_slices"],
    "no NaN in k/w/iv": bool(d[["k", "w", "iv"]].notna().all().all()),
    "all w > 0": bool((d["w"] > 0).all()),
    "all volume > 0": bool((d["volume"] > 0).all()),
    "no duplicate (date,expiry,strike)":
        not d.duplicated(["trade_date", "expiry", "strike"]).any(),
    "funnel monotone decreasing":
        bool((f["quotes"].diff().dropna() <= 0).all()),
}
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("ALL PASS:", all(checks.values()) and ok)
