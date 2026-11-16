"""Portable training entry point; launch with torchrun for distributed training."""
from pathlib import Path
import torch.distributed as dist
from main_pretrain import get_args_parser, main

if __name__ == "__main__":
    args = get_args_parser().parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    try:
        main(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
