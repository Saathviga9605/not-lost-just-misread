"""Hash every V1 and V2 file before final cleanup (never overwrites an existing snapshot)."""
import os, json, hashlib
out = "data/configs/final/v1_v2_snapshot_sha256.json"
if os.path.exists(out): raise SystemExit("snapshot exists; not overwritten")
files = []
for root in ["data", "scripts"]:
    for dp, dns, fs in os.walk(root):
        dns[:] = [d for d in dns if d != "final" and not (root == "data" and dp == "data" and d == "intermediate" and False)]
        files += [os.path.join(dp, f).replace(os.sep, "/") for f in fs]
files = sorted(f for f in files if "/final/" not in f + "/" or False)
files = [f for f in files if not f.startswith(("data/processed/final", "data/reports/final", "data/logs/final", "data/configs/final", "scripts/final"))]
json.dump({f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}, open(out, "w"), indent=0)
print(len(files), "files hashed")
