"""Golden set loader (ML_ENGINEERING §3.3): `<root>/labels/*.labels.json` written by the
labelling page (`python -m disstruments.ml.golden page`) + local audio in `<root>/audio/`.

Per leaf: present -> positive (ancestor-closed); unsure -> that leaf unknown (its ancestors
stay observed only through other evidence); absent -> negative *only if* the labeller
confirmed `listened_fully`, otherwise every non-present leaf is unknown. A non-leaf node
("Electric guitar (type not sure)") marked present is positive with every subtype unknown,
unless a subtype is also marked present. Evaluation only.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..taxonomy import Taxonomy
from .base import DatasetIndex, Record, check_unique_ids

NAME = "golden"


CLIP_SECONDS = 10.0
CLIP_SR = 22050


def window_tag(start: float) -> str:
    return f"w{float(start):g}"


def cut_clips(root: Path | str, seconds: float = CLIP_SECONDS, sr: int = CLIP_SR) -> list[Path]:
    """Writes `<root>/clips/<audio stem>_w<start>.flac`: mono, `sr` Hz, every full `seconds`
    window of every labelled song's audio (hop = `seconds`; the tail shorter than one window is
    dropped). Same shape as the MoisesDB clip protocol, so a model is scored on the golden set
    exactly as it is scored on MoisesDB (10 s windows, pooled per song by the artist bootstrap).
    Existing clips are kept. Returns the clip paths written or found."""
    import librosa
    import soundfile as sf
    root = Path(root)
    out_dir = root / "clips"
    out_dir.mkdir(exist_ok=True)
    done: list[Path] = []
    for f in sorted((root / "labels").glob("*.labels.json")):
        d = json.loads(f.read_text())
        audio = root / "audio" / d.get("audio_filename", "")
        if not audio.exists():
            continue
        y, _ = librosa.load(str(audio), sr=sr, mono=True)
        n = int(sr * seconds)
        for k in range(len(y) // n):
            p = out_dir / f"{audio.stem}_{window_tag(k * seconds)}.flac"
            if not p.exists():
                sf.write(str(p), y[k * n:(k + 1) * n], sr, format="FLAC")
            done.append(p)
    return done


def load(root: Path | str, *, strict: bool = True, taxonomy: Taxonomy | None = None,
         window_start: float | str | None = None) -> DatasetIndex:
    """Song-level records by default. `window_start` (a start in seconds, or "all") switches to
    the clip records written by `cut_clips`: one item per 10 s window, item_id
    `<song>@w<start>`, carrying the song's labels (only 2 of 278 golden-1 labels have time
    intervals, so labels are song-level, as in pooled MoisesDB) and the song's artist, so the
    artist bootstrap resamples whole songs."""
    tax = taxonomy or Taxonomy.load()
    root = Path(root)
    files = sorted((root / "labels").glob("*.labels.json"))
    if not files:
        raise FileNotFoundError(f"golden: no labels/*.labels.json under {root}")
    all_nodes = frozenset(tax.nodes)
    records, missing_audio = [], []
    for f in files:
        d = json.loads(f.read_text())
        labels = d.get("labels") or {}
        bad = [l for l in labels if l not in tax]
        if bad and strict:
            raise ValueError(f"golden {f.name}: unknown leaves {bad}")
        present = [l for l, v in labels.items() if v.get("state") == "present" and l in tax]
        unsure = [l for l, v in labels.items() if v.get("state") == "unsure" and l in tax]
        pos = frozenset(tax.close_upward(present))
        if d.get("listened_fully"):
            unknown = set(unsure)
            # "Electric guitar (type not sure)": the instrument is known, its subtype is not.
            for n in present + unsure:
                if not tax.is_leaf(n) and not pos & set(tax.descendants(n)):
                    unknown |= set(tax.descendants(n))
        else:                                   # only positives are trustworthy
            unknown = set(tax.leaves()) - set(present)
        # A node is unknown if it is an unknown leaf, or an ancestor whose status rests
        # only on unknown children (not already implied positive).
        unk_closed = {a for u in unknown for a in tax.close_upward([u])} - pos
        observed = all_nodes - frozenset(unk_closed)
        audio = root / "audio" / d.get("audio_filename", "")
        if not audio.exists():
            missing_audio.append(d.get("audio_filename"))
        item = (d.get("artist", "") + " - " + d.get("title", "")).strip(" -") or f.stem
        records.append(Record(dataset=NAME, item_id=item, split="test",
                              artist=(d.get("artist") or item).strip().lower(),
                              positive=pos, observed=observed,
                              source_labels=tuple(sorted(labels)),
                              audio={"mix": audio} if audio.exists() else {},
                              extra={"genre": d.get("genre"), "listened_fully": d.get("listened_fully"),
                                     "intervals": {l: v.get("intervals", []) for l, v in labels.items()}}))
    config: dict = {"dataset": NAME, "taxonomy_version": tax.version}
    stats: dict = {"n_songs": len(records), "missing_audio": missing_audio}
    if window_start is not None:
        pooled = str(window_start) == "all"
        pattern = "w*" if pooled else window_tag(float(window_start))
        clip_dir = root / "clips"
        if not clip_dir.is_dir():
            raise FileNotFoundError(f"golden: no clips/ under {root}; run `python -m disstruments.ml.golden clips`")
        clips, missing_clips = [], []
        for r in records:
            mix = r.audio.get("mix")
            found = sorted(clip_dir.glob(f"{mix.stem}_{pattern}.flac")) if mix else []
            if not found:
                missing_clips.append(r.item_id)
            for p in found:
                start = float(p.stem.rsplit("_w", 1)[1])
                clips.append(Record(dataset=NAME, item_id=f"{r.item_id}@{window_tag(start)}", split="test",
                                    artist=r.artist, positive=r.positive, observed=r.observed,
                                    source_labels=r.source_labels, audio={"mix": p},
                                    extra=r.extra | {"song": r.item_id, "window_start": start}))
        records = clips
        config["window_start"] = "all" if pooled else float(window_start)
        stats.update(n_clips=len(clips), missing_clips=missing_clips)
    check_unique_ids(NAME, [r.item_id for r in records])
    return DatasetIndex(NAME, records, config, stats)
