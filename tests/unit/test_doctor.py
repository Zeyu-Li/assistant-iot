from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Union

import httpx
import pytest

from assistant.adapters.music.youtube import YouTubeSettings
from assistant.config import Profile
from assistant.doctor import (
    AudioBackend,
    Finding,
    Status,
    diagnose,
    format_findings,
    has_failures,
    llm,
    memory,
    music,
    speech_models,
)

Handler = Callable[[httpx.Request], httpx.Response]


def make_profile(tmp_path: Path, **overrides: Any) -> Profile:
    data: dict[str, Any] = {
        "assistant": {"home_location": "Mountain View"},
        "decision": {"adapter": "fake"},
        "llm": {"adapter": "fake"},
        "weather": {"adapter": "fake"},
        "music": {"adapter": "fake"},
        "voice": {
            "wake": {"adapter": "sherpa_kws", "dir": str(tmp_path / "kws")},
            "vad": {"adapter": "silero", "model": str(tmp_path / "vad" / "silero_vad.onnx")},
            "stt": {"adapter": "moonshine", "dir": str(tmp_path / "asr")},
            "tts": {"adapter": "piper", "dir": str(tmp_path / "tts"), "model_file": "voice.onnx"},
            "output_device": "USB",
        },
    }
    data.update(overrides)
    return Profile.model_validate(data)


class FakeAudio:
    def __init__(self, devices: Mapping[str, str]) -> None:
        self._devices = devices  # kind -> name of the one device of that kind

    def query_devices(self, device: Optional[Union[int, str]] = None, kind: Optional[str] = None) -> Mapping[str, object]:
        name = self._devices.get(kind or "")
        if name is None or (isinstance(device, str) and device not in name):
            raise ValueError(f"No {kind} device matching {device!r}")
        return {"name": name}


def no_portaudio() -> AudioBackend:
    raise OSError("PortAudio library not found")


def by_check(findings: list[Finding]) -> dict[str, Finding]:
    return {f.check: f for f in findings}


async def test_missing_portaudio_fails_with_install_fix(tmp_path: Path) -> None:
    findings = by_check(await diagnose(make_profile(tmp_path), load_audio=no_portaudio, meminfo=tmp_path / "none"))

    assert findings["PortAudio"].status is Status.FAIL
    assert "portaudio" in findings["PortAudio"].fix.lower()
    assert "microphone" not in findings  # devices can't be queried without PortAudio


async def test_devices_report_names_and_missing_ones(tmp_path: Path) -> None:
    audio = FakeAudio({"output": "USB Speaker"})
    findings = by_check(await diagnose(make_profile(tmp_path), load_audio=lambda: audio, meminfo=tmp_path / "none"))

    assert findings["speaker"].status is Status.OK and "USB Speaker" in findings["speaker"].detail
    assert findings["microphone"].status is Status.FAIL
    assert "python -m sounddevice" in findings["microphone"].fix


def test_speech_models_missing_then_present(tmp_path: Path) -> None:
    pytest.importorskip("sherpa_onnx")
    voice = make_profile(tmp_path).voice
    assert voice is not None

    missing = by_check(speech_models(voice))
    assert missing["tts model"].status is Status.FAIL and "fetch_models.py" in missing["tts model"].fix

    for d in ("kws", "vad", "asr", "tts"):
        (tmp_path / d).mkdir()
    (tmp_path / "vad" / "silero_vad.onnx").touch()
    (tmp_path / "tts" / "voice.onnx").touch()
    present = speech_models(voice)
    assert all(f.status is Status.OK for f in present), format_findings(present)


def decision_profile(tmp_path: Path) -> Profile:
    return make_profile(
        tmp_path, voice=None, decision={"adapter": "systemone_http", "base_url": "http://127.0.0.1:8092", "model": "openjev"}
    )


async def test_decision_server_answering_is_ok(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/systemone"
        return httpx.Response(200, json={"answers": {"check": {"type": "choice", "probabilities": {"yes": 0.9, "no": 0.1}}}})

    findings = await diagnose(decision_profile(tmp_path), transport=httpx.MockTransport(handler), meminfo=tmp_path / "none")

    assert [(f.check, f.status) for f in findings] == [("decision", Status.OK)]


async def test_decision_server_down_names_the_start_script(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    findings = await diagnose(decision_profile(tmp_path), transport=httpx.MockTransport(handler), meminfo=tmp_path / "none")

    assert findings[0].status is Status.FAIL and "run_openjev.sh" in findings[0].fix
    assert has_failures(findings)


def models_server(*ids: str) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": i} for i in ids]})

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    ("adapter", "served", "status", "fix"),
    [
        ("ollama", ("gemma3:4b",), Status.FAIL, "ollama pull gemma3:12b"),
        ("ollama", ("gemma3:12b",), Status.OK, ""),
        ("openai_compat", ("whatever.gguf",), Status.WARN, "check llm.model matches the loaded model"),
    ],
)
async def test_llm_model_must_be_served(tmp_path: Path, adapter: str, served: tuple[str, ...], status: Status, fix: str) -> None:
    profile = make_profile(tmp_path, llm={"adapter": adapter, "base_url": "http://127.0.0.1:11434/v1", "model": "gemma3:12b"})

    [finding] = await llm(profile, models_server(*served))

    assert (finding.status, finding.fix) == (status, fix)


async def test_untagged_ollama_model_matches_latest(tmp_path: Path) -> None:
    profile = make_profile(tmp_path, llm={"adapter": "ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "gemma3"})

    [finding] = await llm(profile, models_server("gemma3:latest"))

    assert finding.status is Status.OK


def test_low_memory_warns(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        7665000 kB\nMemFree:          100000 kB\nMemAvailable:     524288 kB\n")

    [finding] = memory(meminfo)

    assert finding.status is Status.WARN and finding.detail.startswith("0.5 of 7.3 GiB available")
    assert memory(tmp_path / "missing") == []  # not Linux: no check


def youtube_profile(tmp_path: Path) -> Profile:
    return make_profile(tmp_path, music={"adapter": "youtube", "browser": "brave", "browser_path": str(tmp_path / "brave")})


async def found(settings: YouTubeSettings) -> Optional[str]:
    return "Lofi Girl - beats to relax to"


class PlaywrightTimeout(Exception):
    """Playwright's TimeoutError is its own class, not the built-in one asyncio uses."""


async def stalled(settings: YouTubeSettings) -> Optional[str]:
    raise PlaywrightTimeout("Page.wait_for_function: Timeout 30000ms exceeded.")


async def test_music_browser_must_be_installed_before_youtube_is_tried(tmp_path: Path) -> None:
    async def must_not_run(settings: YouTubeSettings) -> Optional[str]:
        raise AssertionError("probed YouTube without a browser")

    [missing] = await music(youtube_profile(tmp_path).music, must_not_run)

    assert missing.status is Status.FAIL and "browser_path" in missing.fix


async def test_music_youtube_search_found_slow_or_stalled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "brave").touch()
    settings = youtube_profile(tmp_path).music

    ok = by_check(await music(settings, found))
    assert ok["browser"].status is Status.OK
    assert ok["youtube"].status is Status.OK and "Lofi Girl" in ok["youtube"].detail

    clock = [0.0]

    async def slow(settings: YouTubeSettings) -> Optional[str]:
        clock[0] += 20
        return "Lofi Girl - beats to relax to"

    with monkeypatch.context() as patch:
        patch.setattr("assistant.doctor.time.monotonic", lambda: clock[0])
        slowed = by_check(await music(settings, slow))
    assert slowed["youtube"].status is Status.WARN and "20.0 s" in slowed["youtube"].detail

    failed = by_check(await music(settings, stalled))
    assert failed["youtube"].status is Status.FAIL and "Timeout 30000ms" in failed["youtube"].detail
    assert "youtube.com" in failed["youtube"].fix


async def test_music_fake_is_not_checked(tmp_path: Path) -> None:
    assert await music(make_profile(tmp_path).music, stalled) == []
