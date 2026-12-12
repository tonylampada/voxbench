"""Print a Markdown summary and compact per-voice measurements."""
import csv
from pathlib import Path
from statistics import mean, median

from grid import PRESETS, VOICES

rows = list(csv.DictReader(Path(__file__).with_name("results.csv").open()))
assert len(rows) == len(VOICES)*len(PRESETS)
print("""## Across seven voices

Means of per-take measurements except TTFA, which uses the median. Pitch is the mean of voice medians. Span is in semitones.

| Take | Cosine | Match % | TTFA ms | Seconds | Pitch Hz | Span | RMS dBFS |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for key, (name, _, _) in PRESETS.items():
    cells = [name]
    for field, digits in zip("cosine match_pct ttfa_ms seconds median_hz span_st rms_dbfs".split(),
                             [3, 1, 0, 1, 0, 1, 1]):
        values = [float(r[field]) for r in rows if r["preset"] == key]
        value = median(values) if field == "ttfa_ms" else mean(values)
        cells.append(f"{value:.{digits}f}")
    print("| " + " | ".join(cells) + " |")

print("\n## Individual takes\n\nEach cell gives cosine / word match % / TTFA in ms.")
for group in [VOICES[:3], VOICES[3:5], VOICES[5:]]:
    print("\n| Take | " + " | ".join(group) + " |")
    print("|---|" + "---:|"*len(group))
    for key, (name, _, _) in PRESETS.items():
        cells = [name]
        for voice in group:
            r, = [r for r in rows if r["voice"] == voice and r["preset"] == key]
            cells.append(f"{float(r['cosine']):.3f} / {float(r['match_pct']):.1f} / {r['ttfa_ms']}")
        print("| " + " | ".join(cells) + " |")
