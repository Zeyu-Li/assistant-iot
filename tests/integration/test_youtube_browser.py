"""The YouTube player in a real headless Chrome, against fake YouTube pages served locally.

Checks the parts that only a browser can: reading ytInitialData, skipping ads, and
driving the page's player API (start, volume, pause, resume, stop). Nothing goes over
the network: the fake pages replace www.youtube.com, and the player's allowlist blocks
everything else. Skipped unless Google Chrome is installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from assistant.adapters.music.youtube import YouTubePlayer, YouTubeSettings

CHROME = YouTubeSettings(browser="chrome").executable
pytestmark = pytest.mark.skipif(not Path(CHROME).exists(), reason="Google Chrome not installed")

# Entry kinds as YouTube uses them: ads and Shorts come before the real result.
SEARCH_DATA = {
    "contents": {
        "twoColumnSearchResultsRenderer": {
            "primaryContents": {
                "sectionListRenderer": {
                    "contents": [
                        {
                            "itemSectionRenderer": {
                                "contents": [
                                    {"adSlotRenderer": {}},
                                    {"searchPyvRenderer": {"videoId": "promo", "title": {"simpleText": "Sponsored"}}},
                                    {
                                        "videoRenderer": {
                                            "videoId": "short",
                                            "title": {"runs": [{"text": "A Short"}]},
                                            "navigationEndpoint": {"reelWatchEndpoint": {}},
                                        }
                                    },
                                    {"videoRenderer": {"videoId": "real", "title": {"runs": [{"text": "The Killers - Mr. Brightside"}]}}},
                                ]
                            }
                        }
                    ]
                }
            }
        }
    }
}
RESULTS_PAGE = f"<html><body><script>var ytInitialData = {json.dumps(SEARCH_DATA)};</script></body></html>"
# Stands in for YouTube's player element and the parts of its API the adapter calls.
WATCH_PAGE = """<html><body><div id="movie_player"></div><script>
const p = document.getElementById('movie_player');
Object.assign(p, {
  state: -1, volume: 100, muted: true, videoId: new URLSearchParams(location.search).get('v'),
  playVideo() { this.state = 1; }, pauseVideo() { this.state = 2; }, stopVideo() { this.state = 0; },
  setVolume(v) { this.volume = v; }, unMute() { this.muted = false; },
});
</script></body></html>"""
PLAYER_STATE_JS = "() => { const p = document.getElementById('movie_player'); return {video: p.videoId, state: p.state, volume: p.volume, muted: p.muted}; }"


async def fake_youtube(route: Any) -> None:
    path = urlsplit(route.request.url).path
    pages = {"/results": RESULTS_PAGE, "/watch": WATCH_PAGE}
    if path not in pages:
        await route.abort()
        return
    await route.fulfill(status=200, content_type="text/html", body=pages[path])


async def test_plays_first_real_result_and_controls_it(tmp_path: Path) -> None:
    player = YouTubePlayer(
        YouTubeSettings(browser="chrome", headless=True, profile_dir=tmp_path, initial_volume=30, timeout_seconds=15)
    )
    try:
        page = await player._ensure_page()  # private: the fake pages must be routed before the first search
        await page.context.route("https://www.youtube.com/**", fake_youtube)

        assert await player.find("mr brightside") == "The Killers - Mr. Brightside"
        assert page.url.startswith("https://www.youtube.com/results")  # find never opens the video

        assert await player.play("mr brightside") == "The Killers - Mr. Brightside"
        await player.wait_until_started()
        assert await page.evaluate(PLAYER_STATE_JS) == {"video": "real", "state": 1, "volume": 30, "muted": False}

        await player.pause()
        assert (await page.evaluate(PLAYER_STATE_JS))["state"] == 2
        await player.resume()
        assert (await page.evaluate(PLAYER_STATE_JS))["state"] == 1
        assert await player.adjust_volume(10) == 40
        assert (await page.evaluate(PLAYER_STATE_JS))["volume"] == 40

        await player.stop()
        assert page.url == "about:blank"
    finally:
        await player.close()
