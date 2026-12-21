"""Snapshot SHA-256 of every Version 1 file (everything outside v2 dirs) so tests can prove V1 is untouched."""
import os, hashlib, json, sys
def v1_files():
    out = []
    for root in ["data", "scripts"]:
        for dp, dns, fs in os.walk(root):
            dns[:] = [d for d in dns if d not in ("v2", "amazon_v2")]
            out += [os.path.join(dp, f).replace(os.sep, "/") for f in fs]
    return sorted(out + ["dynasent-v1.1.zip"])
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/configs/v2/v1_snapshot_sha256.json"
    if os.path.exists(out): raise SystemExit("snapshot exists; refusing to overwrite")
    snap = {p: sha(p) for p in v1_files()}
    json.dump(snap, open(out, "w"), indent=1); print(len(snap), "files")
