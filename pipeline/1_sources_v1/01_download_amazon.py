"""Download deterministic byte-range slices of Amazon Reviews 2023 raw review JSONL.
Only review files are touched (no metadata/images/videos). Slices are written verbatim
(raw bytes) to data/raw/amazon/ and never modified afterwards. Resumable: existing slices are skipped."""
import json, os, sys, time, hashlib
import requests
from huggingface_hub import HfApi, hf_hub_url

cfg = json.load(open("data/configs/pipeline_config.json"))
A = cfg["amazon"]
out_dir = cfg["paths"]["amazon_raw_dir"]
os.makedirs(out_dir, exist_ok=True)
api = HfApi()
paths = [A["hf_file_template"].format(category=c) for c in A["categories"]]
sizes = {i.path: i.size for i in api.get_paths_info(A["hf_repo"], paths, repo_type="dataset")}
manifest = []
for cat, p in zip(A["categories"], paths):
    size = sizes[p]
    url = hf_hub_url(A["hf_repo"], p, repo_type="dataset")
    for k, frac in enumerate(A["slice_offset_fractions"][: A["slices_per_category"]]):
        start = int(size * frac)
        end = min(size - 1, start + A["slice_bytes"] - 1)
        fn = os.path.join(out_dir, f"{cat}__slice{k}.jsonl.part")
        if not os.path.exists(fn):
            for attempt in range(5):
                try:
                    r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                    r.raise_for_status()
                    assert r.status_code == 206, r.status_code
                    data = r.content
                    break
                except Exception as e:
                    print("retry", cat, k, e, file=sys.stderr); time.sleep(5 * (attempt + 1))
            else:
                raise SystemExit(f"failed {cat} slice {k}")
            with open(fn + ".tmp", "wb") as f:
                f.write(data)
            os.replace(fn + ".tmp", fn)
        b = open(fn, "rb").read()
        manifest.append({"category": cat, "slice": k, "file": fn, "hf_path": p, "file_size_bytes": size,
                         "byte_start": start, "byte_end": end, "n_bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
        print(cat, k, start, len(b))
json.dump({"repo": A["hf_repo"], "slices": manifest}, open(os.path.join(out_dir, "download_manifest.json"), "w"), indent=1)
