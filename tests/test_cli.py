import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from cli.export_csv import export_table
from cli.transcripts import batch


def test_export_csv_preserves_episode_and_speaker_formats(tmp_path: Path) -> None:
    episodes = tmp_path / "episodes.parquet"
    speakers = tmp_path / "speakers.parquet"
    pq.write_table(pa.table({"speaker_ages": [[27, None]]}), episodes)
    pq.write_table(pa.table({"speaker": ["Özz Nûjen"], "ages_at_episodes": [[27, None]]}), speakers)

    export_table(episodes, tmp_path / "episodes.csv")
    export_table(speakers, tmp_path / "speakers.csv")

    assert (tmp_path / "episodes.csv").read_bytes() == b'speaker_ages\r\n"[27,null]"\r\n'
    assert (tmp_path / "speakers.csv").read_text() == (
        'speaker,ages_at_episodes\nÖzz Nûjen,"[27.0, NaN]"\n'
    )


def test_batch_launches_worker_module(tmp_path: Path, monkeypatch) -> None:
    episodes = tmp_path / "episodes.parquet"
    pq.write_table(pa.table({"sr_episode_id": [1, 2]}), episodes)
    manifest = tmp_path / "selection.json"
    manifest.write_text('{"episodes": [{"episode_id": 2}]}')
    monkeypatch.setattr(batch, "DEFAULT_TRANSCRIPTS_DIR", tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["batch", "--episodes-path", str(episodes), "--manifest", str(manifest)]
    )
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))

    batch.main()

    (cmd,) = calls
    assert cmd[:3] == [sys.executable, "-m", "cli.transcripts.batch"]
    assert cmd[cmd.index("--manifest") + 1] == str(manifest)
    assert cmd[-4:] == ["--worker-start", "0", "--worker-end", "1"]
