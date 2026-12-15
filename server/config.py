"""Settings, read from environment variables and the project's .env file."""

from __future__ import annotations

import secrets
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # empty values (e.g. `TTS_PROVIDER=` in an older .env) mean "use the default"
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", env_ignore_empty=True)

    app_host: str = "127.0.0.1"
    app_port: int = 8000
    # listen on this Unix socket instead of host:port (benchmark jobs: no TCP port, no clash with the dev server)
    app_uds: str = ""
    # Shared secret for /ws. Empty means "generate a random one at startup".
    app_token: str = ""

    # transport
    stall_timeout_s: float = 5.0  # no message from the client for this long = dead connection
    resume_grace_s: float = 30.0  # how long a detached session waits for the client to reconnect

    # VAD (Silero v6, ONNX on CPU); tuned in bench/vad_eval.py, see docs/REPORT.md
    vad_model_path: Path = ROOT / ".cache/models/silero_vad_v6.3.onnx"
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 64
    vad_min_silence_ms: int = 200
    vad_speech_pad_ms: int = 30

    # visual buffering (Phase 2); tuned in bench/visual_eval.py, see docs/REPORT.md
    frame_change_thr: float = 0.06  # fraction of a 64x48 thumbnail that must change for a new keyframe
    frame_heartbeat_s: float = 10.0  # keep a frame at least this often even without change
    keyframe_buffer: int = 8  # keyframes kept per session
    frame_budget: int = 4  # images per turn sent to the VLM, including the latest frame (3 missed the previous card too often)
    frame_max_age_s: float = 60.0  # older keyframes are not sent

    # reply pipeline (Phase 3): ASR -> VLM -> clause chunker -> TTS
    pipeline: bool = True
    asr_provider: str = "parakeet"  # parakeet (ONNX, CPU) | fake
    # auto: the GPU worker (scripts/speech_worker.py) if its socket exists, else Kokoro ONNX on CPU
    tts_provider: str = "auto"  # auto | kokoro_gpu | kokoro | fake
    tts_socket: str = f"{ROOT}/.cache/run/tts.sock"
    tts_voice: str = "af_heart"
    vlm_provider: str = "openai"  # openai (any OpenAI-compatible endpoint) | fake
    # local vLLM on a Unix socket (no TCP port on the shared host), or e.g.
    # https://generativelanguage.googleapis.com/v1beta/openai for Gemini
    vlm_base_url: str = f"unix:{ROOT}/.cache/run/vllm.sock"
    vlm_model: str = "Qwen/Qwen3-VL-2B-Instruct"
    vlm_api_key: str = ""
    gemini_api_key: str = ""  # used for the VLM only when VLM_BASE_URL is Google's endpoint
    vlm_max_tokens: int = 120
    # extra fields for the chat request as JSON, e.g. {"reasoning_effort": "minimal"} for Gemini
    vlm_extra_body: str = ""
    cpu_threads: int = 16  # per CPU model (ASR, TTS)
    speculative: bool = True  # start the reply at the first pause, commit at end of speech
    play_before_commit: bool = False  # play speculative audio before the end of speech is confirmed
    barge_in: bool = True
    first_clause_words: int = 6  # first piece for TTS: cut after this many words or at the first clause mark
    echo_guard_db: float | None = -12.0  # barge-in needs mic level within this of the reply's (None: off)

    # outputs
    clips_dir: Path = ROOT / "data/clips"
    session_log_dir: Path | None = ROOT / "results/raw/sessions"

    def vlm_key(self) -> str:
        """The key for the VLM endpoint: VLM_API_KEY, or GEMINI_API_KEY for Google's endpoint only."""
        if self.vlm_api_key:
            return self.vlm_api_key
        if self.vlm_base_url.startswith("https://generativelanguage.googleapis.com/"):
            return self.gemini_api_key
        return ""

    def ensure_token(self) -> str:
        if not self.app_token:
            self.app_token = secrets.token_urlsafe(18)
        return self.app_token
