"""
Inspect a recorded dataset sample - the #1 debugging step when predictions look random.

If the model predicts nonsense, first check the DATA: open a few .npy samples and make
sure each shows a clear, centred mouth moving through the word. If the crops are off,
dark, or barely show lips, no model will learn from them.

    python team_video_processing/inspect_sample.py                       # a random sample
    python team_video_processing/inspect_sample.py dataset/bat/003.npy   # a specific one
    python team_video_processing/inspect_sample.py --all bat             # 12 samples of one word
    python team_video_processing/inspect_sample.py --all bat --session lamp-2  # one sitting only
    python team_video_processing/inspect_sample.py --all bat --speaker dhruv     # one speaker only
    python team_video_processing/inspect_sample.py --summary             # quality table, all words

Saves a PNG montage (22 frames in a grid) next to this script, and also tries to show it.
"""

from __future__ import annotations
import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASET_DIR = HERE / "dataset"

# same thresholds as collect.py's quality gate (kept here so this script needs no dlib import)
MIN_MOTION = 1.5
MIN_BRIGHTNESS = 25


def count_sessions(word_dir: Path) -> int:
    """How many different recording sittings (collect.py --session tags) a word has."""
    log = word_dir / "session_log.csv"
    if not log.exists():
        return 0
    with log.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]  # skip the header row
    # session is the 4th column; old files have a 3-column header, so read by position
    tags = {(r[3] if len(r) > 3 and r[3] else "untagged")
            for r in rows if len(r) > 1 and r[1] == "saved"}
    return len(tags)


def count_speakers(word_dir: Path) -> int:
    """How many different speakers (collect.py --speaker) a word has samples from.
    Logs written before --speaker existed have no 5th column; those rows count as one
    "untagged" speaker."""
    log = word_dir / "session_log.csv"
    if not log.exists():
        return 0
    with log.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]  # skip the header row
    names = {(r[4] if len(r) > 4 and r[4] else "untagged")
             for r in rows if len(r) > 1 and r[1] == "saved"}
    return len(names)


def files_by_session(word_dir: Path) -> dict[str, set[str]]:
    """session tag -> names of the .npy files saved in that session (from session_log.csv)."""
    log = word_dir / "session_log.csv"
    out: dict[str, set[str]] = {}
    if not log.exists():
        return out
    with log.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]  # skip the header row
    for r in rows:
        if len(r) > 2 and r[1] == "saved":
            tag = r[3] if len(r) > 3 and r[3] else "untagged"
            out.setdefault(tag, set()).add(r[2])
    return out


def files_by_speaker(word_dir: Path) -> dict[str, set[str]]:
    """speaker -> names of the .npy files they recorded (from session_log.csv).
    Rows from before collect.py --speaker existed go under "untagged"."""
    log = word_dir / "session_log.csv"
    out: dict[str, set[str]] = {}
    if not log.exists():
        return out
    with log.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]  # skip the header row
    for r in rows:
        if len(r) > 2 and r[1] == "saved":
            name = r[4] if len(r) > 4 and r[4] else "untagged"
            out.setdefault(name, set()).add(r[2])
    return out


def summarize_dataset() -> None:
    """Print per-word sample count + how many samples look too dark or static."""
    word_dirs = sorted(d for d in DATASET_DIR.iterdir() if d.is_dir() and any(d.glob("*.npy")))
    if not word_dirs:
        sys.exit(f"no .npy samples under {DATASET_DIR} - record some with collect.py first")

    print(f"{'word':<8}{'samples':>8}{'dark':>6}{'static':>8}{'brightness':>12}{'motion':>8}"
          f"{'sessions':>10}{'speakers':>10}")
    for d in word_dirs:
        brightness, motion = [], []
        dark = static = 0
        for f in sorted(d.glob("*.npy")):
            seq = np.load(f) * 255.0
            b = float(seq.mean())
            m = float(np.abs(np.diff(seq, axis=0)).mean())
            brightness.append(b)
            motion.append(m)
            dark += b < MIN_BRIGHTNESS
            static += m < MIN_MOTION
        print(f"{d.name:<8}{len(brightness):>8}{dark:>6}{static:>8}"
              f"{np.mean(brightness):>12.1f}{np.mean(motion):>8.2f}{count_sessions(d):>10}"
              f"{count_speakers(d):>10}")


def montage(seq: np.ndarray, cols: int = 8) -> np.ndarray:
    """(T, H, W, 3) 0..1 -> one (rows*H, cols*W, 3) uint8 image."""
    t, h, w, _ = seq.shape
    rows = (t + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i in range(t):
        r, c = divmod(i, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = (seq[i] * 255).clip(0, 255).astype("uint8")
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect a LipSense .npy sample")
    ap.add_argument("path", nargs="?", help="path to a .npy sample")
    ap.add_argument("--all", metavar="WORD", help="montage the first sample of each class, "
                                                  "or all samples of WORD")
    ap.add_argument("--show", action="store_true", help="also open a window (else just save the PNG)")
    ap.add_argument("--summary", action="store_true",
                    help="print sample count and dark/static counts for every word (no files written)")
    ap.add_argument("--session", help="with --all: only samples recorded in this session tag, e.g. lamp-2")
    ap.add_argument("--speaker", help="with --all: only samples recorded by this speaker "
                                      "(collect.py --speaker), or 'untagged' for older samples")
    args = ap.parse_args()

    if args.summary:
        summarize_dataset()
        return

    import cv2

    if args.all:
        word_dir = DATASET_DIR / args.all
        files = sorted(word_dir.glob("*.npy"))
        if args.session:
            keep = files_by_session(word_dir).get(args.session, set())
            files = [f for f in files if f.name in keep]
        if args.speaker:
            by_speaker = files_by_speaker(word_dir)
            keep = by_speaker.get(args.speaker.strip().lower(), set())
            files = [f for f in files if f.name in keep]
            if not files:
                sys.exit(f"no samples by speaker '{args.speaker}' in {word_dir} "
                         f"(speakers: {', '.join(sorted(by_speaker)) or 'none'})")
        if not files:
            sys.exit(f"no samples in {word_dir}")
        rows = []
        # spread the 12 picks over all samples, so later sittings show up too
        step = max(1, len(files) // 12)
        for f in files[::step][:12]:
            rows.append(montage(np.load(f), cols=22))
        img = np.vstack(rows)
        suffix = (f"_{args.session}" if args.session else "") + \
                 (f"_{args.speaker.strip().lower()}" if args.speaker else "")
        out = HERE / f"_inspect_{args.all}{suffix}.png"
    else:
        if args.path:
            path = Path(args.path)
            if not path.is_absolute():
                path = HERE / path if (HERE / path).exists() else Path.cwd() / path
        else:
            all_npy = list(DATASET_DIR.rglob("*.npy"))
            if not all_npy:
                sys.exit(f"no .npy files under {DATASET_DIR} - record some with collect.py first")
            path = random.choice(all_npy)
        seq = np.load(path)
        print(f"{path}\n  shape {seq.shape}  dtype {seq.dtype}  range ({seq.min():.2f}, {seq.max():.2f})")
        if seq.min() < -0.01 or seq.max() > 1.01:
            print("  [warn] values outside 0..1 - preprocessing issue")
        img = montage(seq)
        out = HERE / f"_inspect_{path.parent.name}_{path.stem}.png"

    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out), img_bgr)
    print(f"saved -> {out}   (open it to check the mouth is centred and clear)")
    if args.show:
        cv2.imshow("sample (press any key)", img_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
