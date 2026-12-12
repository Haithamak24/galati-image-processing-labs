"""Small shared helper so every lab runs the same way:

    python labs/<lab>.py path/to/image.jpg            # opens the plot window
    python labs/<lab>.py path/to/image.jpg --save results/

With --save the figure is written as a PNG instead of shown, so the labs
also run on a machine without a display.
"""
import argparse
import os
from pathlib import Path

DEFAULT_IMAGE = Path(__file__).resolve().parent.parent / "samples" / "coffee.jpg"


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("image", nargs="?", default=str(DEFAULT_IMAGE),
                        help="input image (default: samples/coffee.jpg)")
    parser.add_argument("--save", metavar="DIR",
                        help="save the figure to DIR instead of showing it")
    args = parser.parse_args()
    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    return args


def finish(plt, args, name):
    """Show the current figure, or save it when --save was given."""
    if args.save:
        os.makedirs(args.save, exist_ok=True)
        path = os.path.join(args.save, f"{name}.png")
        plt.savefig(path, dpi=110, bbox_inches="tight")
        plt.close()
        print(f"saved {path}")
    else:
        plt.show()
