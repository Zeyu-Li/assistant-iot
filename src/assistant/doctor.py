"""``assistant doctor``: check this machine has what the profile needs, and say how to fix what's missing.

Each check reports ok, warn or FAIL with a one-line fix. Only what the profile uses is
checked: a profile without ``voice`` skips audio and speech models, a fake decision model
skips the server check, and so on.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Awaitable, Callable, Mapping, Optional, Protocol, Union

import httpx

from assistant.adapters.decision.systemone_http import SystemOneDecisionModel, SystemOneSettings
from assistant.adapters.llm.ollama import OllamaSettings
from assistant.adapters.llm.openai_compat import OpenAICompatSettings
from assistant.adapters.net.allowlist import EgressBlocked
from assistant.adapters.music.youtube import YouTubePlayer, YouTubeSettings
from assistant.app import http_client
from assistant.config import AdapterSettings, Profile, VoiceSettings
from assistant.ports.decision import ChoiceQuestion

LOW_MEMORY_GIB = 1.0
MEMINFO = Path("/proc/meminfo")
JETSON_MARKER = Path("/etc/nv_tegra_release")
FETCH_MODELS = "poetry run python scripts/fetch_models.py"
DECIDER_SCRIPTS = "scripts/run_openjev.sh (port 8092) or scripts/run_decider.sh (port 8090)"
YOUTUBE_PROBE_QUERY = "lofi hip hop"
YOUTUBE_PROBE_SECONDS = 30.0
YOUTUBE_SLOW_SECONDS = 10.0
BROWSER_INSTALL = {
    ("brave", "darwin"): "brew install --cask brave-browser",
    ("brave", "linux"): "install Brave from its apt repository (https://brave.com/linux/)",
    ("chrome", "darwin"): "brew install --cask google-chrome",
    ("chrome", "linux"): "install Google Chrome (x86-64 only; on a Jetson use browser: brave)",
}


class Status(Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Finding:
    check: str
    status: Status
    detail: str
    fix: str = ""


class AudioBackend(Protocol):
    """The part of the ``sounddevice`` module the checks use."""

    def query_devices(self, device: Optional[Union[int, str]] = None, kind: Optional[str] = None) -> Mapping[str, object]: ...


def import_sounddevice() -> AudioBackend:
    import sounddevice  # raises OSError when the PortAudio shared library is missing

    return sounddevice  # type: ignore[return-value]


YouTubeProbe = Callable[[YouTubeSettings], Awaitable[Optional[str]]]


async def probe_youtube(settings: YouTubeSettings) -> Optional[str]:
    """Search YouTube in the profile's browser, headless and in a throwaway browser profile
    (the assistant may hold the real one); returns the title it would play."""
    with tempfile.TemporaryDirectory(prefix="assistant-doctor-") as profile_dir:
        probe = settings.model_copy(
            update={"headless": True, "profile_dir": Path(profile_dir), "timeout_seconds": YOUTUBE_PROBE_SECONDS}
        )
        player = YouTubePlayer(probe)
        try:
            return await player.find(YOUTUBE_PROBE_QUERY)
        finally:
            await player.close()


async def diagnose(
    profile: Profile,
    *,
    load_audio: Callable[[], AudioBackend] = import_sounddevice,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    meminfo: Path = MEMINFO,
    youtube: YouTubeProbe = probe_youtube,
) -> list[Finding]:
    findings = memory(meminfo)
    if profile.voice is not None:
        findings += audio(profile.voice, load_audio)
        findings += speech_models(profile.voice)
    findings += await decision(profile, transport)
    findings += await llm(profile, transport)
    findings += await music(profile.music, youtube)
    return findings


def has_failures(findings: list[Finding]) -> bool:
    return any(f.status is Status.FAIL for f in findings)


def format_findings(findings: list[Finding]) -> str:
    if not findings:
        return "  nothing to check: this profile uses no models, devices or servers"
    lines = []
    for f in findings:
        lines.append(f"  {f.status.value:<5} {f.check:<14} {f.detail}")
        if f.fix:
            lines.append(f"  {'':<5} {'':<14} fix: {f.fix}")
    return "\n".join(lines)


# --- system ----------------------------------------------------------------------------


def memory(meminfo: Path) -> list[Finding]:
    """Linux only. On a Jetson the GPU shares this RAM, so model servers compete for it."""
    if not meminfo.exists():
        return []
    fields = {key: value for key, _, value in (line.partition(":") for line in meminfo.read_text().splitlines())}
    total, available = (int(fields[k].split()[0]) / 2**20 for k in ("MemTotal", "MemAvailable"))
    shared = " (shared by CPU and GPU)" if JETSON_MARKER.exists() else ""
    detail = f"{available:.1f} of {total:.1f} GiB available{shared}"
    if available >= LOW_MEMORY_GIB:
        return [Finding("memory", Status.OK, detail)]
    fix = "unload other models (`ollama ps`, then `ollama stop <model>`) or boot without the desktop"
    return [Finding("memory", Status.WARN, detail, fix)]


# --- audio and speech ------------------------------------------------------------------


def audio(voice: VoiceSettings, load_audio: Callable[[], AudioBackend]) -> list[Finding]:
    try:
        backend = load_audio()
    except OSError as error:
        return [Finding("PortAudio", Status.FAIL, str(error), _portaudio_fix())]
    findings = [Finding("PortAudio", Status.OK, "loaded")]
    for kind, device in (("input", voice.input_device), ("output", voice.output_device)):
        findings.append(_device(backend, kind, device))
    return findings


def _portaudio_fix() -> str:
    if sys.platform == "darwin":
        return "brew install portaudio"
    return "sudo apt install libportaudio2"


def _device(backend: AudioBackend, kind: str, device: Optional[Union[int, str]]) -> Finding:
    check = "microphone" if kind == "input" else "speaker"
    wanted = "system default" if device is None else repr(device)
    try:
        info = backend.query_devices(device, kind=kind)
    except Exception as error:  # sounddevice raises ValueError or PortAudioError; report either
        fix = f"list devices with `poetry run python -m sounddevice` and set voice.{kind}_device in the profile"
        return Finding(check, Status.FAIL, f"{wanted}: {error}", fix)
    return Finding(check, Status.OK, f"{info['name']} ({wanted})")


def speech_models(voice: VoiceSettings) -> list[Finding]:
    try:
        import sherpa_onnx
    except ImportError as error:
        return [Finding("sherpa-onnx", Status.FAIL, str(error), "poetry install")]
    findings = [Finding("sherpa-onnx", Status.OK, f"version {sherpa_onnx.__version__}")]
    for stage, settings in (("wake", voice.wake), ("vad", voice.vad), ("stt", voice.stt), ("tts", voice.tts)):
        paths = _model_paths(settings)
        if not paths:
            continue
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            findings.append(Finding(f"{stage} model", Status.FAIL, f"missing {', '.join(missing)}", FETCH_MODELS))
        else:
            findings.append(Finding(f"{stage} model", Status.OK, f"{settings.adapter}: {paths[-1]}"))
    return findings


def _model_paths(settings: AdapterSettings) -> list[Path]:
    options = settings.options
    paths = [Path(str(options[key])).expanduser() for key in ("dir", "model") if key in options]
    if "dir" in options and "model_file" in options:
        paths.append(paths[0] / str(options["model_file"]))
    return paths


# --- model servers ---------------------------------------------------------------------


async def decision(profile: Profile, transport: Optional[httpx.AsyncBaseTransport]) -> list[Finding]:
    """Asks the server one real question, which also proves the model name is right."""
    if profile.decision.adapter != "systemone_http":
        return []
    s = SystemOneSettings.model_validate(profile.decision.options)
    where = f"{s.model} at {s.base_url}"
    start = time.monotonic()
    try:
        async with http_client(
            profile, base_url=s.base_url, timeout=s.timeout_seconds, api_key_env=s.api_key_env, transport=transport
        ) as client:
            question = ChoiceQuestion("Is this a test?", {"yes": "It is a test.", "no": "It is not."})
            await SystemOneDecisionModel(client, s.model, s.yes_no_as).decide("This is a test.", {"check": question})
    except httpx.ConnectError:
        uv = "" if shutil.which("uvx") else "; install uv first (https://docs.astral.sh/uv/)"
        return [Finding("decision", Status.FAIL, f"nothing listening for {where}", f"start {DECIDER_SCRIPTS}{uv}")]
    except httpx.TimeoutException:
        fix = "wait for the model to finish loading, or raise decision.timeout_seconds"
        return [Finding("decision", Status.FAIL, f"{where} timed out after {s.timeout_seconds:g} s", fix)]
    except httpx.HTTPStatusError as error:
        return [Finding("decision", Status.FAIL, f"{where}: {error}", "check decision.model matches the server")]
    except (httpx.HTTPError, ValueError, EgressBlocked) as error:
        return [Finding("decision", Status.FAIL, f"{where}: {error}")]
    elapsed_ms = (time.monotonic() - start) * 1000
    return [Finding("decision", Status.OK, f"{where} answered in {elapsed_ms:.0f} ms")]


async def llm(profile: Profile, transport: Optional[httpx.AsyncBaseTransport]) -> list[Finding]:
    adapter = profile.llm.adapter
    if adapter not in ("ollama", "openai_compat"):
        return []
    settings_type: type[OpenAICompatSettings] = OllamaSettings if adapter == "ollama" else OpenAICompatSettings
    s = settings_type.model_validate(profile.llm.options)
    try:
        async with http_client(
            profile, base_url=s.base_url, timeout=10.0, api_key_env=s.api_key_env, transport=transport
        ) as client:
            response = await client.get("/models")
            response.raise_for_status()
            served = {str(m.get("id")) for m in response.json().get("data", [])}
    except httpx.ConnectError:
        fix = "start Ollama (`ollama serve`)" if adapter == "ollama" else f"start the server at {s.base_url}"
        return [Finding("llm", Status.FAIL, f"nothing listening at {s.base_url}", fix)]
    except (httpx.HTTPError, ValueError, EgressBlocked) as error:
        return [Finding("llm", Status.FAIL, f"{s.base_url}: {error}", "check llm.base_url ends in /v1")]
    if s.model in served or f"{s.model}:latest" in served:
        return [Finding("llm", Status.OK, f"{s.model} at {s.base_url}")]
    detail = f"{s.model} not served at {s.base_url} (has: {', '.join(sorted(served)) or 'none'})"
    if adapter == "ollama":
        return [Finding("llm", Status.FAIL, detail, f"ollama pull {s.model}")]
    # Servers such as llama-server answer with whatever model they loaded, under any name.
    return [Finding("llm", Status.WARN, detail, "check llm.model matches the loaded model")]


# --- other -----------------------------------------------------------------------------


async def music(settings: AdapterSettings, youtube: YouTubeProbe = probe_youtube) -> list[Finding]:
    """The browser is installed, and it can load a YouTube search: a network filter can
    let the page start and then stall it, which only a real browser shows."""
    if settings.adapter != "youtube":
        return []
    s = YouTubeSettings.model_validate(settings.options)
    if not (Path(s.executable).exists() or shutil.which(s.executable)):
        install = BROWSER_INSTALL.get((s.browser, sys.platform), f"install {s.browser.title()}")
        fix = f"{install}, or point music.browser_path at another Chromium browser"
        return [Finding("browser", Status.FAIL, f"{s.browser}: {s.executable} not found", fix)]
    findings = [Finding("browser", Status.OK, f"{s.browser}: {s.executable}")]
    network_fix = "check the browser can open youtube.com quickly on this network (filters such as Zscaler slow or stall it)"
    start = time.monotonic()
    try:
        title = await asyncio.wait_for(youtube(s), YOUTUBE_PROBE_SECONDS * 2)
    except asyncio.TimeoutError:
        detail = f"search did not load within {YOUTUBE_PROBE_SECONDS * 2:.0f} s"
        return findings + [Finding("youtube", Status.FAIL, detail, network_fix)]
    except Exception as error:  # a failed launch or a page that never loads; either is the finding
        reason = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        return findings + [Finding("youtube", Status.FAIL, f"search did not load: {reason}", network_fix)]
    elapsed = time.monotonic() - start
    if title is None:
        return findings + [Finding("youtube", Status.WARN, f"search loaded but found nothing playable for {YOUTUBE_PROBE_QUERY!r}")]
    detail = f"search found {title!r} in {elapsed:.1f} s"
    if elapsed > YOUTUBE_SLOW_SECONDS:  # includes starting the browser, which play pays only once
        return findings + [Finding("youtube", Status.WARN, f"{detail}; play requests will feel slow", network_fix)]
    return findings + [Finding("youtube", Status.OK, detail)]
