import json
import platform
import sys

import pytest

from cli.transcripts.align import read_transcript, save_alignment, validate_alignment


def sample():
    original = {
        "segments": [{"text": "Hej!  Tack.", "start": 0, "end": 3}],
        "language": "sv",
        "sommar_i_parquet": {"episode_id": 1, "engine": "whispermlx"},
    }
    words = [
        {"word": "Hej!", "start": 0.2, "end": 1.1},
        {"word": "Tack.", "start": 1.2, "end": 2.3},
    ]
    aligned = {
        "segments": [
            {"text": word["word"], "start": word["start"], "end": word["end"], "words": [word]}
            for word in words
        ],
        "word_segments": words,
    }
    return original, aligned


def test_alignment_preserves_original_and_metadata(tmp_path):
    original, aligned = sample()
    path = tmp_path / "1.json"
    source = json.dumps(original).encode()
    path.write_bytes(source)
    save_alignment(path, source, aligned, "test-model")
    assert (tmp_path / "before-alignment/1.json").read_bytes() == source
    result = json.loads(path.read_bytes())
    assert result["sommar_i_parquet"]["engine"] == "whispermlx"
    assert result["sommar_i_parquet"]["force_align_words"]
    assert result["language"] == "sv"
    assert result["word_segments"] == aligned["word_segments"]


def test_missing_log_probability_is_not_written_as_nan(tmp_path):
    original, aligned = sample()
    original["segments"][0]["avg_logprob"] = float("nan")
    source = json.dumps(original).encode()
    assert read_transcript(source)["segments"][0]["avg_logprob"] is None
    path = tmp_path / "1.json"
    path.write_bytes(source)
    save_alignment(path, source, aligned, "test-model")
    assert b"NaN" not in path.read_bytes()
    assert (tmp_path / "before-alignment/1.json").read_bytes() == source


def test_alignment_rejects_dropped_words_or_overlapping_times():
    original, aligned = sample()
    aligned["word_segments"][1]["start"] = 1.0
    with pytest.raises(ValueError, match="timing"):
        validate_alignment(original, aligned)
    aligned["word_segments"].pop()
    with pytest.raises(ValueError, match="Word list"):
        validate_alignment(original, aligned)
    aligned["segments"].pop()
    with pytest.raises(ValueError, match="transcript text"):
        validate_alignment(original, aligned)


def test_alignment_does_not_overwrite_edits(tmp_path):
    original, aligned = sample()
    path = tmp_path / "1.json"
    path.write_text("newer version")
    with pytest.raises(ValueError, match="changed during alignment"):
        save_alignment(path, json.dumps(original).encode(), aligned, "test-model")
    assert path.read_text() == "newer version"


@pytest.mark.macos
@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="WhisperMLX requires Apple Silicon",
)
def test_alignment_restores_punctuation_after_punkt_split(monkeypatch):
    from types import SimpleNamespace

    import nltk.data
    import whispermlx

    from cli.transcripts.align import align_segments

    original = [{"text": "En ljusblixt.!", "start": 0.0, "end": 1.5}]
    splitter = SimpleNamespace(span_tokenize=lambda text: [(0, 13), (13, 14)])
    monkeypatch.setattr(nltk.data, "load", lambda path: splitter)

    def fake_align(segments, *args, **kwargs):
        assert segments[0]["text"] == "En ljusblixt¤!"
        words = [
            {"word": "En", "start": 0.1, "end": 0.3},
            {"word": "ljusblixt¤!", "start": 0.4, "end": 1.4},
        ]
        return {"segments": [{**segments[0], "words": words}], "word_segments": words}

    monkeypatch.setattr(whispermlx, "align", fake_align)
    result = align_segments(original, None, {}, "test.mp3", None)
    assert result["segments"][0]["text"] == "En ljusblixt.!"
    assert result["word_segments"][1]["word"] == "ljusblixt.!"
    validate_alignment({"segments": original}, result)
