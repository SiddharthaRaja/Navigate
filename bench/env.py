"""Where data lives, on Colab, Kaggle or a laptop.

Every notebook calls ``paths = setup()`` first. Data is never stored in the git repo.

Colab : Google Drive, MyDrive/Navigate/data (zips dropped in MyDrive/Navigate/inputs are unpacked into it)
Kaggle: /kaggle/working/Navigate/data  (pulled from a Hugging Face dataset repo if HF_DATA_REPO is set)
Laptop: ./data  (or the NAVIGATE_DATA environment variable)
"""
import os


def where():
    if os.path.exists("/kaggle/working"):          # checked first: Kaggle's image also looks like Colab
        return "kaggle"
    if os.path.exists("/content") and "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    return "local"


def get_secret(name, default=None):
    """Read a secret from Colab secrets, Kaggle secrets, or an environment variable."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        if where() == "colab":
            from google.colab import userdata
            return userdata.get(name)
        if where() == "kaggle":
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret(name)
    except Exception:
        pass
    return default


def setup(city="hyderabad", root=None, hf_repo=None, version=None):
    """Create the folders and return a dict of paths.

    version: None = the v2 benchmark (bench/<city>, runs/<city>). "v3" (or env NAV_DATA_VERSION=v3) = the rebuilt
    benchmark with type-balanced new areas: bench/<city>_v3 and runs/<city>_v3, so v2 files and runs are never
    overwritten. Map tables (gazetteer) are shared."""
    w = where()
    version = version or os.environ.get("NAV_DATA_VERSION") or None
    if root is None:
        if os.environ.get("NAVIGATE_DATA"):
            root = os.environ["NAVIGATE_DATA"]
        elif w == "colab":
            if not os.path.exists("/content/drive/MyDrive"):
                from google.colab import drive
                drive.mount("/content/drive")
            root = "/content/drive/MyDrive/Navigate/data"
        elif w == "kaggle":
            root = "/kaggle/working/Navigate/data"
        else:
            root = os.path.abspath("data")
    p = {
        "where": w, "city": city, "root": root,
        "raw": f"{root}/raw",
        "gaz": f"{root}/gazetteer/{city}",      # notebooks 01-03: map tables
        "bench": f"{root}/bench/{city}" + (f"_{version}" if version else ""),   # notebooks 04-07: benchmark tables
        "runs": f"{root}/runs/{city}" + (f"_{version}" if version else ""),     # notebooks 08+: predictions and scores
        "version": version or "v2",
        "cache": f"{root}/cache/{city}",        # API caches (commercial ones are purged after 30 days)
    }
    for k in ("raw", "gaz", "bench", "runs", "cache"):
        os.makedirs(p[k], exist_ok=True)
    if w == "kaggle":
        import_kaggle_inputs(p)
    if w == "colab":
        import_drive_inputs(p)
    import_trained(p)                        # trained/<city> for v2, trained/<city>_v3 for v3: never mixed
    hf_repo = hf_repo or os.environ.get("HF_DATA_REPO")
    if w != "colab" and hf_repo and not os.listdir(p["bench"]):
        from huggingface_hub import snapshot_download
        snapshot_download(hf_repo, repo_type="dataset", local_dir=root, token=get_secret("HF_TOKEN"))
    return p


def import_trained(p):
    """Small trained models kept in the repo (trained/<city>/<run>/ for v2, trained/<city>_v3/<run>/ for v3: a LoRA
    adapter plus its validation predictions) are copied into the runs folder when that run is missing there, so a later
    notebook (GRPO, predict-only runs) finds them without attaching anything. Never overwrites a run already in place."""
    import shutil
    sub = p["city"] + ("" if p.get("version", "v2") == "v2" else f"_{p['version']}")
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trained", sub)
    if not os.path.isdir(src):
        return
    for run in sorted(os.listdir(src)):
        dest = os.path.join(p["runs"], run)
        if os.path.exists(os.path.join(dest, "adapter", "adapter_config.json")):
            continue
        shutil.copytree(os.path.join(src, run), dest, dirs_exist_ok=True)
        print(f"trained model from the repo: {run} -> {dest}")


GAZ_FILES = {"buildings.parquet", "landmarks.parquet", "roads.parquet", "areas.parquet", "addr_tagged.parquet", "entrances.parquet",
             "landmark_areas.parquet", "overture_places.parquet", "landmarks_merged.parquet", "real_addresses_overture.parquet",
             "pincode_areas.parquet", "pincode_method.json", "manifest.json", "manifest_02.json"}


def import_drive_inputs(p, inputs=None, scratch="/content/inputs"):
    """Colab's stand-in for Kaggle's Add Input. Put the same zips you upload to Kaggle (navigate-v3.zip,
    navigate-v3-para.zip) and any notebook's packed outputs (e.g. 12v3c_outputs.zip) in MyDrive/Navigate/inputs.
    Each zip is unpacked and sorted into the data folder exactly like a Kaggle input (see import_kaggle_inputs).
    Each zip is handled once (a marker file in inputs/ remembers it); files already in place are never overwritten."""
    import glob
    import zipfile
    inputs = inputs or os.path.join(os.path.dirname(p["root"]), "inputs")
    if not os.path.isdir(inputs):
        os.makedirs(inputs, exist_ok=True)
        print(f"put the dataset zips (navigate-v3.zip, navigate-v3-para.zip) in {inputs} and rerun this cell")
        return
    for z in sorted(glob.glob(f"{inputs}/*.zip")):
        mark = f"{z}.{os.path.getsize(z)}.imported"
        if os.path.exists(mark):
            continue
        dest = os.path.join(scratch, os.path.splitext(os.path.basename(z))[0])
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
        import_kaggle_inputs(p, src=dest)
        open(mark, "w").write("done")


def import_kaggle_inputs(p, src="/kaggle/input"):
    """Kaggle cannot see Google Drive. Files you attach to a Kaggle notebook (Add Input > upload) appear under
    /kaggle/input. This copies every file it recognises into the folder the notebooks expect, whatever
    folder structure the upload had; an earlier notebook's packed outputs (paths with runs/) go back to the same place
    under runs/, so its adapter and predictions are found. Files already in place are not overwritten."""
    import shutil
    if not os.path.exists(src):
        return
    copied = []
    for d, _, files in os.walk(src):
        for f in files:
            full = os.path.join(d, f)
            if f"{os.sep}runs{os.sep}" in full:      # a notebook's packed outputs (runs/<city>/<run>/...): restore in place
                out = os.path.join(p["root"], full[full.index(f"{os.sep}runs{os.sep}") + 1:])
                if not os.path.exists(out):
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    shutil.copy(full, out)
                    copied.append(f"{f} -> {os.path.dirname(out)}")
                continue
            if f in GAZ_FILES:
                dest = p["gaz"]
            elif f.startswith("paraphrase_") or f.endswith(".jsonl"):
                dest = p["cache"]
            elif f.endswith((".parquet", ".json")):
                dest = p["bench"]
            else:
                continue
            if not os.path.exists(os.path.join(dest, f)):
                shutil.copy(os.path.join(d, f), dest)
                copied.append(f"{f} -> {dest}")
    if copied:
        print(f"copied from {src}:\n  " + "\n  ".join(copied))


def push_to_hub(paths, repo, folders=("bench", "gazetteer"), private=True):
    """Copy the benchmark and map tables to a Hugging Face dataset repo, so a Kaggle GPU notebook can pull them.
    Needs the secret HF_TOKEN (a token with write access). Not needed if you only use Colab + Google Drive."""
    from huggingface_hub import HfApi
    api = HfApi(token=get_secret("HF_TOKEN"))
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    import glob
    import pandas as pd
    for t in glob.glob(f"{paths['root']}/bench/{paths['city']}/test*.parquet"):     # friends-and-family rows stay private
        assert "private" not in set(pd.read_parquet(t, columns=["source"])["source"]), f"{t} holds private rows: not uploading"
    for f in folders:
        src = f"{paths['root']}/{f}/{paths['city']}"
        api.upload_folder(folder_path=src, path_in_repo=f"{f}/{paths['city']}", repo_id=repo, repo_type="dataset",
                          ignore_patterns=["*.png", "*.geojsonseq", "*.pbf"])
        print("uploaded", src)


def pack_outputs(paths, name, files, skip=(".pt", ".safetensors", ".bin"), max_weight_mb=25):
    """Zip one notebook's new output files into <data>/share/<name>.zip, so they can be downloaded and
    shared in one go. `files` may hold files or folders; missing ones are skipped. Model weights are left out unless
    they are small (LoRA adapters are about 9 MB), so a trained adapter comes back with its predictions."""
    import zipfile
    share = f"{paths['root']}/share"
    os.makedirs(share, exist_ok=True)
    out = f"{share}/{name}.zip"
    added = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            todo = [f] if os.path.isfile(f) else [os.path.join(d, x) for d, _, xs in os.walk(f) for x in xs] if os.path.isdir(f) else []
            for x in todo:
                if x.endswith(skip) and os.path.getsize(x) > max_weight_mb * 1e6:
                    continue
                arc = os.path.relpath(x, paths["root"]) if x.startswith(paths["root"]) else os.path.join("repo", os.path.basename(x))
                z.write(x, arc)
                added.append((arc, os.path.getsize(x)))
    for arc, size in added:
        print(f"  {arc:60s} {size / 1e6:8.1f} MB")
    print(f"\nPacked {len(added)} files into {out} ({os.path.getsize(out) / 1e6:.1f} MB).")
    print("Download it from Drive: My Drive > Navigate > data > share")
    return out
