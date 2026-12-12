# Configuration

A profile is one YAML file in `config/profiles/` that says which adapter and model each
part of the assistant uses on one machine. Pick it with `--profile <name>` (the default is
`mac-dev`) or pass a path to any `.yaml` file.

```bash
poetry run assistant --profile jetson listen
```

Profiles are checked when the assistant starts: an unknown key, a misspelt option or a
value out of range stops it with an error that names the key. Sections marked *optional*
can be left out; everything else is required.

The ready-made profiles are worth reading next to this page:
[mac-dev](../config/profiles/mac-dev.yaml), [jetson](../config/profiles/jetson.yaml) and
[fake](../config/profiles/fake.yaml) (no models, for dialogue work).

Paths may start with `~`. Capabilities themselves (what the assistant can do, their
arguments and prompts) are configured separately in
[config/capabilities.yaml](../config/capabilities.yaml).

## Sections that choose an adapter

`decision`, `llm`, `weather`, `music`, `storage`, each `mcp_servers` entry and the four
speech parts of `voice` all have the same shape: `adapter` names the implementation, and
the other keys are that adapter's options.

```yaml
llm:
  adapter: ollama
  base_url: http://127.0.0.1:11434/v1
  model: qwen3:4b
```

Every one of these except `storage` and the speech parts also accepts `adapter: fake`,
which needs no model, account or network.

## assistant

| Key | Default | |
|---|---|---|
| `home_location` | required | Place name used when a request names no place ("will it rain tomorrow"). |
| `home_coordinates` | none | `[latitude, longitude]` of home, so the name is never geocoded to the wrong place. |
| `units` | `fahrenheit` | `celsius` or `fahrenheit`. |
| `timezone` | system time zone | IANA name, for example `America/Toronto`. Timers, alarms and "what day is it" use it. |

## decision

The model that picks a capability and reads yes/no answers.

**`systemone_http`**: a server with the Jev `/v1/systemone` API (OpenJev through
`scripts/run_openjev.sh`, Laya through `scripts/run_decider.sh`, llama.cpp decision
models, hosted Jev).

| Key | Default | |
|---|---|---|
| `base_url` | required | For example `http://127.0.0.1:8092` (OpenJev) or `:8090` (Laya). |
| `model` | required | The server's model name: `openjev`, or `english` for Laya. |
| `yes_no_as` | `noul` | How confirmations are asked: `noul` (native yes/no) or `choice` (a two-way choice; use it for Laya). |
| `timeout_seconds` | `10` | |
| `api_key_env` | none | Name of an environment variable holding a bearer token, for hosted servers. |

## llm

The small model that fills in a capability's arguments and summarises results. It never
chooses what to do.

**`openai_compat`**: any OpenAI-style server (llama-server, vLLM, LM Studio).
**`ollama`**: the same options plus `keep_alive`; it loads the model when the assistant
starts and keeps it loaded.

| Key | Default | |
|---|---|---|
| `base_url` | required | Up to and including `/v1`, for example `http://127.0.0.1:11434/v1`. |
| `model` | required | As the server names it (`ollama list` for Ollama). |
| `system_suffix` | empty | Appended to every system prompt. `/no_think` stops Qwen3 thinking before it answers. |
| `temperature` | `0.0` | |
| `max_tokens` | `400` | |
| `timeout_seconds` | `60` | |
| `extra_body` | `{}` | Server-specific fields merged into every request. |
| `api_key_env` | none | Name of an environment variable holding a bearer token. |
| `keep_alive` | `-1` | `ollama` only: `-1` keeps the model loaded, `0` unloads it at once, or a duration such as `"30m"`. |

## weather

**`open_meteo`**: no account needed. Its hosts (`geocoding-api.open-meteo.com`,
`api.open-meteo.com`) must be in `network.allowed_hosts`.

| Key | Default | |
|---|---|---|
| `timeout_seconds` | `10` | |

## music

**`youtube`**: plays YouTube in a Chromium browser driven by Playwright. The browser may
only reach YouTube's own hosts, whatever `network.allowed_hosts` says.

| Key | Default | |
|---|---|---|
| `browser` | `brave` | `brave` or `chrome`. Chrome has no Linux arm64 build, so use Brave on a Jetson. |
| `browser_path` | where `browser` installs | Path to the browser's executable; also how to use any other Chromium. |
| `profile_dir` | `~/.local/share/assistant-iot/<browser>-profile` | The browser profile the player uses. |
| `headless` | `false` | Run with no window. Needed on a machine without a display. |
| `initial_volume` | `60` | 0 to 100. |
| `timeout_seconds` | `30` | How long to wait for YouTube pages. |
| `extra_args` | `[]` | Extra browser command-line flags. |

## storage *(optional)*

Where timers, alarms, lists and remembered notes are kept.

| Adapter | Options | |
|---|---|---|
| `json_file` (default) | `dir`, default `~/.local/share/assistant-iot` | One JSON file per kind, readable only by you. |
| `memory` | none | Forgotten when the assistant exits. |

## mcp_servers *(optional)*

Named MCP servers that `kind: mcp` capabilities call. The names (`gmail`, `calendar`)
are the ones `config/capabilities.yaml` refers to.

**`mcp_http`**: Streamable HTTP. Add the server's host to `network.allowed_hosts`.

| Key | Default | |
|---|---|---|
| `url` | required | |
| `auth` | none | `google` sends a Google OAuth token (see `google_oauth`); leave it out for servers without auth. |
| `timeout_seconds` | `30` | |

**`fake`** takes a `tools` map of canned responses; see the
[fake profile](../config/profiles/fake.yaml).

## google_oauth *(optional)*

Used by `auth: google` servers and by `assistant google-login`. The README's Gmail and
Calendar section has the setup steps.

| Key | Default | |
|---|---|---|
| `client_secrets` | `~/.config/assistant-iot/google-client-secret.json` | The Desktop-app OAuth client JSON from Google Cloud Console. |
| `token_store` | `keyring` | `keyring` (the OS keychain) or `file`. Use `file` on a machine with no desktop session, where a keyring may be unavailable. |
| `token_file` | `~/.config/assistant-iot/google-token.json` | Used when `token_store: file`. |
| `scopes` | `gmail.readonly` and `calendar.events` | OAuth scopes to ask for. |

## router *(optional)*

How sure the decision model must be. All values are probabilities from 0 to 1.

| Key | Default | |
|---|---|---|
| `route_threshold` | `0.5` | Below this, the request is treated as nothing the assistant can do. Lower routes more requests but makes more wrong routes. |
| `addressed_threshold` | `0.7` | Open-mic mode only: how sure it must be that speech was meant for the assistant. |
| `confirm_threshold` | `0.6` | How sure it must be that an answer to "should I go ahead?" means yes. |
| `follow_up_threshold` | `0.6` | How sure it must be that "what about Saturday?" continues the previous request. |
| `include_examples` | `false` | Show each capability's example phrasings to the decision model. Leave off for OpenJev and Laya; LLM-based deciders benefit. |

`poetry run assistant eval-router` scores a profile's routing, with a threshold sweep.

## dialogue *(optional)*

| Key | Default | |
|---|---|---|
| `initial_mode` | `wake_word` | Listening mode at start: `muted`, `wake_word` or `open_mic`. |
| `follow_up_seconds` | `8` | After a reply, how long it keeps listening without the wake phrase. |
| `context_seconds` | `60` | How long a request stays available for follow-ups. |
| `max_reprompts` | `2` | How many times it asks again for the same missing argument before giving up. |

## network *(optional)*

| Key | Default | |
|---|---|---|
| `allowed_hosts` | none | Remote hosts the adapters may call. Loopback (`127.0.0.1`, `localhost`) is always allowed; every other host is blocked. |

## voice *(optional)*

Microphone, speaker and speech models. `assistant listen` and `assistant say` need it;
`assistant chat` does not. The models come from `poetry run python scripts/fetch_models.py`.

| Key | Default | |
|---|---|---|
| `wake_phrases` | `["hey super"]` | Plain English text, no training. Two or more words wake less by accident. |
| `input_device` | system default | Microphone: part of its name or its index from `poetry run python -m sounddevice`. A name survives replugging; an index may not. |
| `output_device` | system default | Speaker, chosen the same way. |
| `earcon` | `true` | Play a short tone when the wake phrase is heard. |
| `control_socket` | `~/.local/state/assistant-iot/control.sock` | Where `assistant mode` reaches a running `listen`. |
| `wake`, `vad`, `stt`, `tts` | required | The four speech models, below. |

All four run on sherpa-onnx. Every one except `vad` takes these common options:

| Key | Default | |
|---|---|---|
| `dir` | required | The model's folder under `models/`. |
| `threads` | `2` | CPU threads. |
| `provider` | `cpu` | `cpu`, `cuda` (needs a CUDA build of sherpa-onnx) or `coreml` (macOS). |

### wake: `sherpa_kws`

| Key | Default | |
|---|---|---|
| `threshold` | `0.25` | Lower wakes more readily; raise it if it wakes on its own. |
| `score` | `1.0` | Boost for the wake phrase during decoding. |

### vad: `silero`

| Key | Default | |
|---|---|---|
| `model` | required | Path to `silero_vad.onnx`. |
| `min_silence_seconds` | `0.6` | Pause that ends what you said. Shorter replies sooner but cuts off slow speakers. |
| `threshold` | `0.5` | Speech probability that counts as speech. |
| `min_speech_seconds` | `0.25` | Shorter sounds are ignored. |
| `max_speech_seconds` | `15` | Longer speech is cut off. |

### stt: `moonshine` or `parakeet`

No options beyond the common ones. Parakeet is larger and more accurate than Moonshine.

### tts: `piper` or `kokoro`

| Adapter | Key | Default | |
|---|---|---|---|
| `piper` | `model_file` | required | The voice's `.onnx` file inside `dir`, for example `en_US-lessac-medium.onnx`. |
| `piper` | `speed` | `1.0` | |
| `kokoro` | `speaker_id` | `0` | Which voice. |
| `kokoro` | `speed` | `1.0` | |

Kokoro sounds better but is about ten times slower on a CPU.

## disabled_capabilities *(optional)*

Capability ids from `config/capabilities.yaml` to turn off: `weather`, `timer`, `alarm`,
`lists`, `memory`, `date_time`, `unit_conversion`, `math`, `play_music`, `music_control`,
`listening_mode`, `read_email`, `read_calendar`, `create_calendar_event`,
`update_calendar_event`, `chat`.
