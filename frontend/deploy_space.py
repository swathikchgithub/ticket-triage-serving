"""Create (or update) the HF Space and push this frontend's contents to it.

Usage:
    python frontend/deploy_space.py --hf-username <your-username>
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-username", required=True)
    parser.add_argument("--space-name", default="it-ticket-triage")
    args = parser.parse_args()

    repo_id = f"{args.hf_username}/{args.space_name}"
    api = HfApi()

    create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(
        folder_path=str(Path(__file__).parent),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=["deploy_space.py", "__pycache__"],
    )
    print(f"Deployed to https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
