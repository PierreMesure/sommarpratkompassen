# Sommarpratkompassen

## Run the site

Requires Node.js 26. The repository includes the published data.

```sh
cd frontend
npm ci
npm run dev
```

Run `npm run build` to generate `frontend/dist/`.

## Rebuild the data

From the repository root, install the Python dependencies with [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --python 3.13
```

1. [Fetch the archive and export CSV](archive.md)
2. [Transcribe and align episodes](transcripts.md)
3. [Rebuild the topic catalogue](topics.md)
