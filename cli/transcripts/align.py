"""Add word timestamps to existing Swedish transcripts using their local audio."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .transcribe import DEFAULT_ALIGNMENT_MODEL_DIR, DEFAULT_TRANSCRIPTS_DIR


def read_transcript(source: bytes) -> dict:
    # WhisperMLX sometimes emits NaN for an unavailable segment log probability.
    return json.loads(source, parse_constant=lambda _: None)


def align_segments(segments, model, info, audio, progress):
    import whispermlx
    from nltk.data import load
    from whispermlx.schema import SingleSegment

    splitter = load("tokenizers/punkt_tab/swedish.pickle")
    prepared: list[SingleSegment] = []
    for segment in segments:
        text = segment["text"]
        # Punkt can split a token between adjacent punctuation marks. All
        # these symbols map to the same wildcard in Swedish wav2vec2.
        if any(text[end : end + 1].strip() for _, end in splitter.span_tokenize(text)):
            text = re.sub(r"[.!?](?=[^\w\s])", "¤", text)
        prepared.append({**segment, "text": text})

    aligned = whispermlx.align(
        prepared, model, info, str(audio), device="cpu", progress_callback=progress
    )
    if prepared != segments:
        # Check the masked words before restoring the exact original tokens.
        validate_alignment({"segments": prepared}, aligned)
        tokens = iter(w for s in segments for w in s["text"].split())
        for sentence in aligned["segments"]:
            for word in sentence["words"]:
                word["word"] = next(tokens)
            if sentence["words"]:
                sentence["text"] = " ".join(w["word"] for w in sentence["words"])
        aligned["word_segments"] = [w for s in aligned["segments"] for w in s["words"]]
    return aligned


def mps_aligner(model):
    """Reuse one GPU input shape to bound MPS graph caching on long episodes."""
    import torch
    from whispermlx.audio import SAMPLE_RATE

    model.half().to("mps")
    window = 30 * SAMPLE_RATE

    def predict(audio):
        length = audio.shape[-1]
        if length > window:
            raise ValueError("For segments longer than 30 seconds, use --device cpu")
        padded = torch.zeros((1, window), dtype=torch.float16)
        padded[:, :length] = audio
        mask = torch.arange(window)[None, :] < length
        output = model(padded.to("mps"), attention_mask=mask.to("mps"))
        frames = model._get_feat_extract_output_lengths(length)
        output.logits = output.logits.cpu().float()[:, :frames]
        return output

    return predict


def validate_alignment(original: dict, aligned: Mapping[str, Any]) -> None:
    """Reject dropped text, missing words and inconsistent or out-of-order times."""
    tokens = [w for s in original["segments"] for w in s["text"].split()]
    segments = aligned["segments"]
    words = aligned["word_segments"]
    if not tokens or tokens != [w for s in segments for w in s["text"].split()]:
        raise ValueError("Alignment changed the transcript text")
    if tokens != [w["word"] for w in words] or words != [w for s in segments for w in s["words"]]:
        raise ValueError("Word list does not match the original transcript")

    previous = 0
    for word in words:
        if not previous <= word["start"] < word["end"] <= original["segments"][-1]["end"]:
            raise ValueError(f"Invalid word timing near {previous} seconds")
        previous = word["end"]


def save_alignment(path: Path, source: bytes, aligned: Mapping[str, Any], model_name: str) -> None:
    transcript = read_transcript(source)
    validate_alignment(transcript, aligned)
    transcript.update(aligned)
    transcript["sommar_i_parquet"].update(
        force_align_words=True,
        alignment_model=model_name,
        alignment_engine="whispermlx",
    )
    payload = json.dumps(transcript, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    backup = path.parent / "before-alignment" / path.name
    backup.parent.mkdir(exist_ok=True)
    if backup.exists():
        if backup.read_bytes() != source:
            raise ValueError(f"Different backup already exists at {backup}")
    else:
        with backup.open("xb") as f:
            f.write(source)
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(payload.encode())
        tmp.chmod(path.stat().st_mode & 0o777)
        if path.read_bytes() != source:
            raise ValueError(f"Transcript changed during alignment: {path}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--transcripts-dir", type=Path, default=DEFAULT_TRANSCRIPTS_DIR)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    episodes = json.loads(args.manifest.read_bytes())["episodes"]
    model = None
    for index, item in enumerate(episodes, 1):
        episode_id = int(item["episode_id"])
        path = args.transcripts_dir / f"{episode_id}.json"
        source = path.read_bytes()
        transcript = read_transcript(source)
        metadata = transcript["sommar_i_parquet"]
        if int(metadata["episode_id"]) != episode_id or transcript.get("language", "sv") != "sv":
            raise ValueError(f"Unexpected episode or language in {path}")
        if transcript.get("word_segments"):
            print(f"Skipping aligned transcript {path}")
            continue
        audio = args.transcripts_dir / "audio" / f"{episode_id}.mp3"
        if not audio.is_file():
            raise FileNotFoundError(audio)
        if model is None:
            tokenizer_dir = DEFAULT_ALIGNMENT_MODEL_DIR.parent / "nltk_data"
            tokenizer_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("NLTK_DATA", str(tokenizer_dir.resolve()))
            import nltk
            import whispermlx
            from whispermlx.alignment import DEFAULT_ALIGN_MODELS_HF

            try:
                nltk.data.find("tokenizers/punkt_tab/swedish/")
            except LookupError:
                nltk.download("punkt_tab", download_dir=str(tokenizer_dir), raise_on_error=True)
                nltk.data.path.append(str(tokenizer_dir))

            model, info = whispermlx.load_align_model(
                "sv", device="cpu", model_dir=str(DEFAULT_ALIGNMENT_MODEL_DIR)
            )
            if args.device == "mps":
                model = mps_aligner(model)

        print(f"[{index}/{len(episodes)}] Aligning {path}", flush=True)
        last_percent = 0

        def progress(percent: float) -> None:
            nonlocal last_percent
            if percent >= last_percent + 10:
                last_percent += 10
                print(f"  {episode_id}: {last_percent}%", flush=True)

        result = align_segments(transcript["segments"], model, info, audio, progress)
        save_alignment(path, source, result, DEFAULT_ALIGN_MODELS_HF["sv"])
        print(f"Saved {len(result['word_segments'])} words", flush=True)


if __name__ == "__main__":
    main()
