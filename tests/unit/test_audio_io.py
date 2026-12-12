"""The sounddevice adapter converts to the device's rate when the device refuses ours."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import numpy as np
import pytest
import sounddevice as sd

from assistant.adapters.audio.sounddevice_io import SoundDeviceMicrophone, SoundDeviceSpeaker, device_rate
from assistant.ports.speech import CAPTURE_RATE, Audio

DEVICE_RATE = 48_000


class FakePortAudio:
    """Stands in for the sounddevice calls the adapter makes; a device that runs at one rate."""

    def __init__(self, supported: Optional[int]) -> None:
        self.supported = supported
        self.played: list[tuple[np.ndarray, int]] = []
        self.opened: list[dict[str, Any]] = []

    def check(self, device: Any = None, samplerate: Optional[float] = None, **_: Any) -> None:
        if self.supported is not None and samplerate != self.supported:
            raise sd.PortAudioError("Invalid sample rate", -9997)

    def query_devices(self, device: Any = None, kind: Optional[str] = None) -> dict[str, Any]:
        return {"name": "fake", "default_samplerate": float(DEVICE_RATE)}

    def play(self, samples: np.ndarray, samplerate: int, device: Any = None) -> None:
        self.played.append((samples, samplerate))

    def input_stream(self, **kwargs: Any) -> "FakeStream":
        self.opened.append(kwargs)
        return FakeStream()


class FakeStream:
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


@pytest.fixture
def portaudio(monkeypatch: pytest.MonkeyPatch) -> FakePortAudio:
    fake = FakePortAudio(supported=DEVICE_RATE)
    monkeypatch.setattr(sd, "check_input_settings", fake.check)
    monkeypatch.setattr(sd, "check_output_settings", fake.check)
    monkeypatch.setattr(sd, "query_devices", fake.query_devices)
    monkeypatch.setattr(sd, "play", fake.play)
    monkeypatch.setattr(sd, "wait", lambda: None)
    monkeypatch.setattr(sd, "InputStream", fake.input_stream)
    return fake


def tone(rate: int, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def test_device_rate_keeps_a_supported_rate(portaudio: FakePortAudio) -> None:
    assert device_rate(None, "output", DEVICE_RATE) == DEVICE_RATE


def test_device_rate_falls_back_to_the_device_default(portaudio: FakePortAudio) -> None:
    assert device_rate("USB Audio", "output", 22_050) == DEVICE_RATE


async def test_speaker_plays_a_supported_rate_unchanged(portaudio: FakePortAudio) -> None:
    samples = tone(DEVICE_RATE)
    await SoundDeviceSpeaker().play(Audio(samples, DEVICE_RATE))
    [(played, rate)] = portaudio.played
    assert rate == DEVICE_RATE
    assert played is samples


async def test_speaker_resamples_to_the_device_rate(portaudio: FakePortAudio) -> None:
    await SoundDeviceSpeaker().play(Audio(tone(22_050), 22_050))
    [(played, rate)] = portaudio.played
    assert rate == DEVICE_RATE
    assert len(played) == DEVICE_RATE  # one second either way
    assert played.dtype == np.float32
    assert np.abs(played).max() == pytest.approx(0.5, abs=0.02)


async def test_microphone_resamples_device_audio_to_the_capture_rate(portaudio: FakePortAudio) -> None:
    mic = SoundDeviceMicrophone(frame_ms=100)
    mic._loop = asyncio.get_running_loop()
    mic.set_active(True)
    [opened] = portaudio.opened
    assert opened["samplerate"] == DEVICE_RATE
    assert opened["blocksize"] == DEVICE_RATE // 10

    device_audio = tone(DEVICE_RATE)
    for block in np.split(device_audio, 10):
        mic._on_audio(block[:, None], len(block), None, sd.CallbackFlags())
    await asyncio.sleep(0)
    frames = [mic._queue.get_nowait() for _ in range(mic._queue.qsize())]
    captured = np.concatenate(frames)
    assert captured.dtype == np.float32
    assert CAPTURE_RATE - CAPTURE_RATE // 20 < len(captured) <= CAPTURE_RATE  # the filter holds back ~20 ms


async def test_microphone_opens_at_the_capture_rate_when_supported(portaudio: FakePortAudio) -> None:
    portaudio.supported = CAPTURE_RATE
    mic = SoundDeviceMicrophone(frame_ms=100)
    mic._loop = asyncio.get_running_loop()
    mic.set_active(True)
    [opened] = portaudio.opened
    assert opened["samplerate"] == CAPTURE_RATE
    assert opened["blocksize"] == CAPTURE_RATE // 10
