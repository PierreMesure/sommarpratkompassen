# Transcription and word alignment

Requires Apple Silicon, FFmpeg and [episodes.parquet](archive.md).

## One episode

Use the SR episode ID. Add `--force-align-words` for word timestamps.

```sh
uv run python -m cli.transcripts.transcribe 2550211
```

## Multiple episodes

Save the selected IDs in `selection.json`.

```json
{"episodes": [{"episode_id": 2550211}, {"episode_id": 2887039}]}
```

```sh
uv run python -m cli.transcripts.batch --manifest selection.json
uv run python -m cli.transcripts.align --manifest selection.json
```

Omit `--manifest` from `batch` to transcribe all missing episodes.
To align existing transcripts, keep the matching MP3s in
`data/transcripts/audio/` and run only `align`. Originals are backed up
in `data/transcripts/before-alignment/`.

## Quality check

```sh
uv run python -m cli.transcripts.audit
```

Review `data/transcripts/audit-report.json` before using `--apply` to edit files.
