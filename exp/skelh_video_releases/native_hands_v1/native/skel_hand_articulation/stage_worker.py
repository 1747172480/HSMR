"""Entry file for the server's existing GPU lock and allocator budget wrapper."""

import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    if len(sys.argv) < 2:
        raise SystemExit("Specify motion or render")
    stage = sys.argv[1]
    if stage == "motion":
        from skel_hand_articulation.motion import main as run
    elif stage == "render":
        from skel_hand_articulation.render_video import main as run
    else:
        raise SystemExit(f"Unknown stage: {stage}")
    try:
        run(sys.argv[2:])
    finally:
        print(f"PyTorch peak allocated: {torch.cuda.max_memory_allocated()/2**20:.1f} MiB; "
              f"reserved: {torch.cuda.max_memory_reserved()/2**20:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
