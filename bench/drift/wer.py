"""Optional full-story intelligibility check via the local Whisper server."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transcribelib import post_file


def words(text):
    return re.findall(r"[a-z]+", text.lower().replace("’", "").replace("'", ""))


def wer(expected, heard):
    row = list(range(len(heard) + 1))
    for i, word in enumerate(expected, 1):
        prev, row = row, [i]
        for j, other in enumerate(heard, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (word != other)))
    return row[-1] / len(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    expected = words(Path(__file__).with_name("english.txt").read_text())
    if args.extended:
        expected += words(Path(__file__).with_name("epilogue.txt").read_text())
    for path in args.files:
        text = post_file("http://127.0.0.1:8878", path, "en")
        print(f"{path.stem} {wer(expected, words(text)):.2%}", flush=True)
