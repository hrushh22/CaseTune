"""Publishes a trained model to the Hugging Face Hub: the LoRA adapter with its model card, and the 4-bit GGUF in a
second repo (<repo>-GGUF) for llama.cpp and the in-browser demo.

    python scripts/push_hub.py --name grpo-1.7b --model Qwen/Qwen3-1.7B --repo user/casetune-qwen3-1.7b \\
        --adapter runs/grpo-2b/adapter --gguf runs/serve-2b/casetune-q4_k_m.gguf [--public] [--dry-run]

Repos are created private unless --public is given. Needs HF_TOKEN with write access.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from model_card import card  # noqa: E402

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
SITE = "https://hrushh22.github.io/CaseTune/try.html"


def gguf_name(repo: str) -> str:
    """The file name the in-browser demo asks for (site/try.html)."""
    return f"{repo.split('/')[-1]}-Q4_K_M.gguf"


def gguf_card(repo: str, model: str) -> str:
    name = gguf_name(repo)
    return "\n".join(
        [
            "---",
            "license: apache-2.0",
            f"base_model: {repo}",
            "base_model_relation: quantized",
            "tags: [gguf, llama.cpp, information-extraction, citations]",
            "---",
            "",
            f"# {repo.split('/')[-1]} (GGUF, Q4_K_M)",
            "",
            f"The [{repo}](https://huggingface.co/{repo}) adapter merged into "
            f"[{model}](https://huggingface.co/{model}) and quantized to 4 bits with llama.cpp. Results, prompt and "
            "limits are on that model's card.",
            "",
            f"Run it in a browser, on your own device: [{SITE}]({SITE}). Or with llama.cpp:",
            "",
            "```sh",
            f"llama-server -hf {repo}-GGUF:Q4_K_M --temp 0",
            "```",
            "",
            f"The file is `{name}`. Send the prompt from `casetune.prompt` with thinking turned off.",
            "",
        ]
    )


def plan(
    name: str, model: str, repo: str, adapter: Path, gguf: Path | None, folder: Path
) -> list[tuple[str, Path, str]]:
    """(repo, local file, path in the repo) for every upload; the cards are written into folder."""
    missing = [f for f in ADAPTER_FILES if not (adapter / f).exists()]
    if missing:
        raise SystemExit(f"{adapter} lacks {', '.join(missing)}")
    (folder / "README.md").write_text(card(name, model, repo), encoding="utf-8")
    uploads = [(repo, adapter / f, f) for f in ADAPTER_FILES] + [(repo, folder / "README.md", "README.md")]
    if gguf:
        if not gguf.exists():
            raise SystemExit(f"{gguf} not found")
        (folder / "GGUF.md").write_text(gguf_card(repo, model), encoding="utf-8")
        uploads += [(f"{repo}-GGUF", gguf, gguf_name(repo)), (f"{repo}-GGUF", folder / "GGUF.md", "README.md")]
    return uploads


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="result file name, e.g. grpo-1.7b")
    ap.add_argument("--model", required=True, help="base model id")
    ap.add_argument("--repo", required=True, help="adapter repo id; the GGUF goes to <repo>-GGUF")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        uploads = plan(args.name, args.model, args.repo, args.adapter, args.gguf, Path(tmp))
        for repo, local, remote in uploads:
            print(f"{repo}/{remote} <- {local} ({local.stat().st_size / 1e6:.1f} MB)")
        if args.dry_run:
            return
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        for repo in dict.fromkeys(r for r, _, _ in uploads):
            api.create_repo(repo, private=not args.public, exist_ok=True)
            if args.public:  # an earlier private upload stays private otherwise
                api.update_repo_settings(repo, private=False)
        for repo, local, remote in uploads:
            api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=repo)
        print("published" if args.public else "uploaded to private repos; rerun with --public to publish")


if __name__ == "__main__":
    main()
