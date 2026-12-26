# Archive and CSV exports

```sh
uv run python -m cli.archive --refresh-wikidata
uv run python -m cli.export_csv
```

This refreshes SR and Wikidata metadata and writes the [Parquet tables](../src/utils/write.py),
`episodes.json`, `episodes.csv`, `speakers.csv` and `music.csv` under `data/`.

Omit `--refresh-wikidata` to reuse cached speaker data. Playlists start in
2011 by default. Use `--music-from-year` to change the start year.

To preview the CSVs without replacing the published files, pass
`--output-dir data/cache/csv` to `cli.export_csv`.
