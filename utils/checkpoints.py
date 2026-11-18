# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Shared local and Hugging Face checkpoint arguments."""

import argparse
from pathlib import Path


def add_checkpoint_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Local checkpoint file")
    source.add_argument("--hf-repo", help="Hugging Face model repository (owner/name)")
    parser.add_argument("--hf-filename", help="Checkpoint filename inside the Hugging Face repository")
    parser.add_argument("--hf-revision", help="Hugging Face branch, tag, or full commit hash (default: main)")


def validate_checkpoint_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    if args.hf_repo is not None:
        if not args.hf_repo.strip() or not args.hf_filename or not args.hf_filename.strip():
            parser.error("--hf-repo requires a non-empty repository and --hf-filename")
    elif args.hf_filename is not None or args.hf_revision is not None:
        parser.error("--hf-filename and --hf-revision require --hf-repo")
    return args


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    """Return the local path, downloading through the Hub cache when requested."""
    if args.checkpoint is not None:
        return args.checkpoint

    # Keep local checkpoint use independent of Hub availability.
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id=args.hf_repo,
        filename=args.hf_filename,
        revision=args.hf_revision,
    ))
