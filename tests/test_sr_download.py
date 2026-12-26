import httpx

from src.sr.download import PROGRAM_URL, download_episode_portraits


def test_download_episode_portraits_replaces_program_artwork(monkeypatch) -> None:
    wide = "https://example.test/wide.jpg"
    square = "https://example.test/square.jpg"
    portrait = "https://example.test/portrait.jpg"

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == httpx.URL(PROGRAM_URL).path:
            program = {"programimagetemplate": square, "programimagetemplatewide": wide}
            return httpx.Response(200, json={"program": program})
        assert request.url.params["id"] in {"1", "2"}
        image = portrait if request.url.params["id"] == "1" else wide
        return httpx.Response(200, json={"item": {"imageSrc": image}})

    monkeypatch.setattr(
        "src.sr.download.httpx.HTTPTransport", lambda **kwargs: httpx.MockTransport(respond)
    )
    result = download_episode_portraits(
        [
            {"id": 1, "imageurltemplate": wide},
            {"id": 2, "imageurl": square + "?preset=api-default-square"},
            {"id": 3, "imageurltemplate": portrait},
        ]
    )

    assert result[0]["imageurltemplate"] == result[0]["imageurl"] == portrait
    assert result[1]["imageurltemplate"] is result[1]["imageurl"] is None
    assert result[2] == {"id": 3, "imageurltemplate": portrait}
