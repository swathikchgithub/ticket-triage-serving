"""Upload the ticket-triage train/val/test splits as a PRIVATE Hugging Face
Dataset, viewable in-browser via the Pro Dataset Viewer without writing any
custom parsing/inspection scripts.

Usage:
    python data/upload_dataset.py --hf-username <your-username>
"""

import argparse

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-username", required=True)
    parser.add_argument("--repo-name", default="it-ticket-triage")
    parser.add_argument(
        "--source-dir",
        default="/Volumes/LaCie/llm-finetuning/data",
        help="Directory containing train.jsonl / val.jsonl / test.jsonl",
    )
    args = parser.parse_args()

    repo_id = f"{args.hf_username}/{args.repo_name}"

    splits = {}
    for name in ["train", "val", "test"]:
        ds = load_dataset("json", data_files=f"{args.source_dir}/{name}.jsonl", split="train")
        splits[name] = ds
        print(f"{name}: {len(ds)} examples")

    dataset_dict = DatasetDict(splits)

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    dataset_dict.push_to_hub(repo_id, private=True)

    print(f"\nUploaded (private) to https://huggingface.co/datasets/{repo_id}")
    print("Enable the Dataset Viewer on it from the dataset's Settings tab (needs HF PRO for private datasets).")


if __name__ == "__main__":
    main()
