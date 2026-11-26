# Clipper

Automated Twitch live-stream clipping and multi-platform social media reposting.

Watches one or more Twitch streams, detects "clip-worthy" moments in real time (chat hype, audio spikes, on-GPU speech transcription, and bitrate surges), renders vertical 1080x1920 (9:16) clips with burned-in captions, and auto-uploads approved clips to TikTok, YouTube Shorts, and Instagram Reels.

## Features

- **Real-time moment detection** scoring four signals: Twitch chat hype, audio loudness spikes, GPU speech transcription (hype phrases), and video bitrate spikes.
- **Game filtering** — optionally only clip a specific game (default: GTA 6).
- **Vertical clip rendering** with ffmpeg: gameplay, webcam detection (Haar cascade), blurred intro hook, and kinetic burned-in ASS captions.
- **Dynamic title & hashtag generation** (no external LLM).
- **Desktop reviewer GUI** (`review_clips.py`) for playback, waveform trimming, caption editing, and approval.
- **Auto-upload** to TikTok, YouTube Shorts, and Instagram Reels with per-platform state tracking and rate limiting.

## Requirements

### System dependencies

- Python 3.10+
- `ffmpeg`
- `streamlink`
- Google Chrome / Chromium (for Playwright-based uploads)
- NVIDIA CUDA GPU (for Whisper transcription) — optional, CPU fallback works

### Python packages

```bash
pip install -r requirements.txt
```

For the desktop reviewer GUI on a workstation (requires a full OpenCV build and audio playback), additionally install:

```bash
pip install opencv-python pygame
```

## Setup

1. Clone the repository and install dependencies.
2. Install Playwright's Chromium browser:

   ```bash
   python -m playwright install --with-deps chromium
   ```

3. Configure the stream(s) to watch and detection thresholds via environment variables (see below).
4. (Optional) Set up platform credentials:
   - YouTube: `python generate_yt_token.py`
   - Instagram: `python save_ig_session.py`
   - TikTok: `python save_tiktok_cookies.py`

Credentials are stored under `data/auth/` (gitignored).

## Running

### Docker (recommended)

```bash
docker compose up --build
```

This runs two services: `clipper` (stream watcher / clip generator) and `uploader` (auto-uploader). The reviewer GUI is intended to run on the host against the shared `data/` volumes.

### Manual

```bash
python clipper.py        # watch streams and generate clips
python uploader.py       # auto-upload approved clips
python review_clips.py   # desktop GUI for reviewing/approving clips
```

## Configuration

Configuration is done via environment variables.

### `clipper.py`

| Variable | Default | Description |
|---|---|---|
| `STREAM_URLS` | — | Comma-separated Twitch stream URLs to watch (or `STREAM_URL` for a single stream) |
| `WHISPER_MODEL` | `base.en` | faster-whisper model name |
| `BURN_SUBTITLES` | — | Burn subtitles into clips |
| `ONLY_GTA6` | — | Restrict clipping to GTA 6 streams |
| `GAME_FILTER_REGEX` | — | Regex to filter by game category |
| `SCORE_THRESHOLD` | `65` | Minimum score to trigger a clip |
| `AUTO_ENQUEUE` | — | Auto-enqueue clips to upload without review |
| `CLIP_PRE_SECONDS` | `30` | Seconds of buffer before the detected moment |
| `CLIP_POST_SECONDS` | `0` | Seconds after the detected moment |

### `uploader.py`

| Variable | Default | Description |
|---|---|---|
| `ENABLE_UPLOAD` | — | Master switch for uploading |
| `AUTO_ENQUEUE` | — | Auto-upload without review |
| `UPLOAD_TIKTOK` | — | Enable TikTok uploads |
| `UPLOAD_YOUTUBE` | — | Enable YouTube Shorts uploads |
| `UPLOAD_INSTAGRAM` | — | Enable Instagram Reels uploads |
| `YT_PRIVACY` | `public` | YouTube upload privacy |
| `UPLOAD_MIN_MINUTES` | `25` | Min interval between uploads |
| `UPLOAD_MAX_MINUTES` | `35` | Max interval between uploads |
| `IG_USERNAME` | — | Instagram username |
| `IG_PASSWORD` | — | Instagram password |
| `IG_SESSIONID` | — | Instagram session id |

## Project structure

```
clipper.py              # main stream watcher / clip generator
uploader.py             # multi-platform auto-uploader
review_clips.py         # Tkinter clip reviewer GUI
generate_yt_token.py    # YouTube OAuth setup helper
save_ig_session.py      # Instagram session capture helper
save_tiktok_cookies.py  # TikTok cookies capture helper
data/                   # runtime artifacts (gitignored): clips, upload queue, credentials, model cache
```

## Contributing

Contributions are welcome. To get started:

1. Fork the repository and create a feature branch from `main`.
2. Make your changes, keeping the existing code style (no external AI/LLM dependencies unless explicitly added).
3. Validate your changes with `docker compose config` and a local `docker compose up --build` run.
4. Open a pull request with a clear description of what changed and why.

If you find a bug, please open an issue with steps to reproduce, expected vs. actual behavior, and relevant logs (`[INIT]`, `[BUFFER]`, `[CHAT]`, `[ANALYZER]`, `[TRIGGER]`, etc.).

## Notes

- The Whisper model downloads from Hugging Face on first run and is cached under `data/hf_cache`.
- This project is intended for personal use against publicly available streams. Ensure you have the right to reuse and republish any content you clip.
