"""Create (or update) the Hugging Face Space and upload this folder. Run from this folder:

    pip install huggingface_hub
    hf auth login          # paste a token with write access (huggingface.co/settings/tokens)
    python deploy.py <your-hf-username>
"""
import os
import sys

from huggingface_hub import HfApi

user = sys.argv[1] if len(sys.argv) > 1 else input("Hugging Face username: ").strip()
repo = f"{user}/navigate"
api = HfApi()
api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=os.path.dirname(os.path.abspath(__file__)), repo_id=repo, repo_type="space",
                  delete_patterns=["assets/memory.parquet", "navigate_core/hints.py", "navigate_core/retrieval.py"],   # used by the previous model
                  ignore_patterns=["build/*", "__pycache__/*", "*/__pycache__/*", "deploy.py", ".gitignore"])
print(f"uploaded. The Space builds in a few minutes: https://huggingface.co/spaces/{repo}")
