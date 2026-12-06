"""Golden set: labelling page generation and loader semantics."""
import json

from disstruments.ml.datasets import load_dataset
from disstruments.ml.golden.__main__ import build_page
from disstruments.ml.taxonomy import Taxonomy


def _write(root, name, **doc):
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "audio").mkdir(exist_ok=True)
    (root / "audio" / doc["audio_filename"]).write_bytes(b"x")
    (root / "labels" / f"{name}.labels.json").write_text(json.dumps(doc))


def test_page_embeds_taxonomy(tmp_path):
    page = build_page(tmp_path)
    html = page.read_text()
    assert "/*__LEAVES__*/" not in html and "keys.electric_piano.rhodes" in html
    assert (tmp_path / "labels").is_dir() and (tmp_path / "audio").is_dir()


def test_loader_semantics(tmp_path):
    tax = Taxonomy.load()
    _write(tmp_path, "a", audio_filename="a.mp3", artist="Band", title="Song", listened_fully=True,
           labels={"guitar.electric.distorted": {"state": "present", "intervals": [[1.0, 9.5]]},
                   "keys.electric_piano.rhodes": {"state": "unsure", "intervals": []}})
    _write(tmp_path, "b", audio_filename="b.mp3", artist="Other", title="Two", listened_fully=False,
           labels={"bass.electric.fingered": {"state": "present", "intervals": []}})
    idx = load_dataset("golden", tmp_path)
    a = next(r for r in idx.records if r.artist == "band")
    assert {"guitar", "guitar.electric", "guitar.electric.distorted"} <= a.positive
    assert "keys.electric_piano.rhodes" not in a.observed           # unsure -> unknown
    assert "guitar.electric.clean" in a.negative                    # fully listened -> absent is negative
    b = next(r for r in idx.records if r.artist == "other")
    assert "bass.electric.fingered" in b.positive and "bass" in b.observed
    assert "guitar.electric.clean" not in b.observed                # not fully listened -> unknown
    assert "mix" in a.audio and a.split == "test"


def test_parent_present_type_not_sure(tmp_path):
    _write(tmp_path, "c", audio_filename="c.mp3", artist="Band", title="Three", listened_fully=True,
           labels={"guitar.electric": {"state": "present", "intervals": []},
                   "keys.organ": {"state": "present", "intervals": []},
                   "keys.organ.drawbar": {"state": "present", "intervals": []}})
    r = load_dataset("golden", tmp_path).records[0]
    assert {"guitar", "guitar.electric"} <= r.positive
    assert "guitar.electric.clean" not in r.observed and "guitar.electric.distorted" not in r.observed
    assert "guitar.acoustic.nylon" in r.negative                    # other branches still absent
    assert "keys.organ.pipe" in r.negative                          # subtype named -> siblings absent
    html = build_page(tmp_path / "page").read_text()
    assert "Electric guitar (type not sure)" in html


def test_page_embeds_song_list(tmp_path):
    (tmp_path / "songs.json").write_text(json.dumps([{"file": "A - B.mp3", "artist": "A", "title": "B", "genre": "rock"}]))
    html = build_page(tmp_path).read_text()
    assert "/*__SONGS__*/" not in html and '"file": "A - B.mp3"' in html


def test_clips_follow_the_moisesdb_window_protocol(tmp_path):
    import numpy as np
    import soundfile as sf

    from disstruments.ml.datasets.golden import cut_clips
    from disstruments.ml.models.__main__ import _pred_dataset

    (tmp_path / "labels").mkdir(); (tmp_path / "audio").mkdir()
    sr = 22050
    sf.write(str(tmp_path / "audio" / "a.wav"), np.zeros(int(sr * 25.5), np.float32), sr)   # 25.5 s -> 2 full windows
    (tmp_path / "labels" / "a.labels.json").write_text(json.dumps(dict(
        audio_filename="a.wav", artist="Band", title="Song", listened_fully=True,
        labels={"guitar.electric.distorted": {"state": "present", "intervals": []}})))
    paths = cut_clips(tmp_path, 10.0)
    assert [p.name for p in paths] == ["a_w0.flac", "a_w10.flac"]                  # tail < 10 s dropped
    y, s = sf.read(str(paths[1])); assert s == sr and len(y) == sr * 10
    assert cut_clips(tmp_path, 10.0) == paths                                      # idempotent
    song = load_dataset("golden", tmp_path)
    assert len(song.records) == 1 and song.config.get("window_start") is None      # default unchanged
    pooled = load_dataset("golden", tmp_path, window_start="all")
    assert [r.item_id for r in pooled.records] == ["Band - Song@w0", "Band - Song@w10"]
    r = pooled.records[1]
    assert r.positive == song.records[0].positive and r.observed == song.records[0].observed
    assert r.artist == "band" and r.audio["mix"] == paths[1] and r.extra["window_start"] == 10.0
    one = load_dataset("golden", tmp_path, window_start=10.0)
    assert [r.item_id for r in one.records] == ["Band - Song@w10"] and one.config["window_start"] == 10.0
    assert _pred_dataset("golden_all") == "golden" and _pred_dataset("golden") == "golden"
