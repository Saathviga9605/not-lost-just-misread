"""Download 1 MB slices at seeded uniform-random byte offsets (review JSONL only) into data/raw/amazon_v2/.
V1 slices in data/raw/amazon/ are not touched. Resumable; verifies HTTP 206."""
import json, os, sys, time, hashlib
import numpy as np, requests
from huggingface_hub import HfApi, hf_hub_url

cfg = json.load(open("data/configs/v2/pipeline_config_v2.json")); A = cfg["amazon"]; seed = cfg["random_seed"]
out = cfg["paths"]["amazon_raw_dir_v2"]; os.makedirs(out, exist_ok=True)
paths = [A["hf_file_template"].format(category=c) for c in A["categories"]]
info = HfApi().get_paths_info(A["hf_repo"], paths, repo_type="dataset")
sizes = {i.path: i.size for i in info}
rev = HfApi().dataset_info(A["hf_repo"]).sha
man = []
for ci, (cat, p) in enumerate(zip(A["categories"], paths)):
    size = sizes[p]; url = hf_hub_url(A["hf_repo"], p, repo_type="dataset", revision=rev)
    offs = np.sort(np.random.default_rng(seed + ci).integers(0, size - A["slice_bytes"], A["slices_per_category"]))
    for k, start in enumerate(int(o) for o in offs):
        end = start + A["slice_bytes"] - 1
        fn = os.path.join(out, f"{cat}__r{k:02d}.jsonl.part")
        if not os.path.exists(fn):
            for att in range(6):
                try:
                    r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120); r.raise_for_status()
                    if r.status_code != 206: raise RuntimeError(r.status_code)
                    break
                except Exception as e:
                    print("retry", cat, k, e, file=sys.stderr, flush=True); time.sleep(5 * (att + 1))
            else: raise SystemExit(f"failed {cat} {k}")
            open(fn + ".tmp", "wb").write(r.content); os.replace(fn + ".tmp", fn)
        b = open(fn, "rb").read()
        man.append({"category": cat, "slice": k, "file": fn.replace(os.sep, "/"), "hf_path": p, "hf_revision": rev,
                    "file_size_bytes": size, "byte_start": start, "byte_end": end, "offset_fraction": round(start / size, 5),
                    "n_bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
    print(cat, "done", flush=True)
json.dump({"repo": A["hf_repo"], "revision": rev, "seed": seed, "slices": man}, open(os.path.join(out, "download_manifest_v2.json"), "w"), indent=1)
