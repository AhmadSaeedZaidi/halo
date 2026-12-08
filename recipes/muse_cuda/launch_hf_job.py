"""Launch Muse-Glimmer-30B SFT / SDPG on Hugging Face Jobs (1x H200)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

STAGE_SPECS = {
    "sft": (
        "scripts/training/sft.py",
        "recipes/muse_cuda/muse_glimmer_30b_sft_lora_h200.yaml",
    ),
    "sdpg": (
        "scripts/training/distillation/self_distill.py",
        "recipes/muse_cuda/muse_glimmer_30b_sdpg_lora_h200.yaml",
    ),
}


def build_command(stage: str, repo_url: str, branch: str, extra_args: list[str]) -> list[str]:
    script, config = STAGE_SPECS[stage]
    extra = " ".join(extra_args)
    shell_cmd = (
        f"set -euo pipefail; "
        f"git clone --depth 1 --branch {branch} {repo_url} /tmp/halo && cd /tmp/halo && "
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"python {script} {config} --report_to=none {extra}"
    ).strip()
    return ["bash", "-lc", shell_cmd]


def main() -> None:
    parser = argparse.ArgumentParser(description="HF Jobs H200 launcher for ft-meta (Muse-Glimmer-30B)")
    parser.add_argument("--stage", choices=sorted(STAGE_SPECS), required=True)
    parser.add_argument("--bucket", default="AhmadSaeedZaidi/halo-runs")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="3h")
    parser.add_argument("--repo-url", default="https://github.com/AhmadSaeedZaidi/halo-private.git")
    parser.add_argument("--branch", default="ft-meta")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra", nargs="*", default=[])
    args = parser.parse_args()

    script, config = STAGE_SPECS[args.stage]
    if not Path(config).exists():
        raise FileNotFoundError(f"Missing config: {config}")

    cmd = build_command(args.stage, args.repo_url, args.branch, args.extra)
    spec = {
        "image": HALO_HOPPER_IMAGE,
        "flavor": args.flavor,
        "timeout": args.timeout,
        "bucket": args.bucket,
        "mount_path": "/outputs",
        "script": script,
        "config": config,
        "command": cmd,
    }
    print(json.dumps(spec, indent=2))
    if args.dry_run:
        return

    from huggingface_hub import Volume, run_job  # type: ignore

    job = run_job(
        image=HALO_HOPPER_IMAGE,
        command=cmd,
        flavor=args.flavor,
        timeout=args.timeout,
        volumes=[Volume(type="bucket", source=args.bucket, mount_path="/outputs")],
    )
    print(f"Submitted HF Job: {job.id} ({job.url})")


if __name__ == "__main__":
    main()
