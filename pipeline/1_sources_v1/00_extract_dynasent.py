"""Extract DynaSent v1.1 JSONL files (zip is preserved; __MACOSX resource forks skipped). Idempotent."""
import json, os, zipfile, hashlib
cfg = json.load(open("data/configs/pipeline_config.json"))
z = zipfile.ZipFile(cfg["paths"]["dynasent_zip"]); out = "data/raw/dynasent"
for n in z.namelist():
    if n.startswith("dynasent-v1.1/") and n.endswith(".jsonl") and not os.path.exists(os.path.join(out, n)):
        z.extract(n, out)
print("zip sha256", hashlib.sha256(open(cfg["paths"]["dynasent_zip"], "rb").read()).hexdigest())
