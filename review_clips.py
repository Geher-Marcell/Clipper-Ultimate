from collections import deque
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
import wave

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    import pygame
    HAS_PYGAME = True
except ImportError:
    HAS_PYGAME = False

if os.name == "nt":
    try:
        import winsound
        HAS_WINSOUND = True
    except ImportError:
        HAS_WINSOUND = False
else:
    HAS_WINSOUND = False


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CLIPS_DIR = DATA_DIR / "clips"
TRASH_DIR = CLIPS_DIR / ".trash"
BACKUP_DIR = CLIPS_DIR / ".approved_backup"
UPLOAD_DIR = DATA_DIR / "upload"
STATE_DIR = UPLOAD_DIR / ".state"
TEMP_AUDIO_DIR = Path(tempfile.gettempdir()) / "my_live_clipper_review_audio"

for d in (CLIPS_DIR, TRASH_DIR, BACKUP_DIR, UPLOAD_DIR, STATE_DIR, TEMP_AUDIO_DIR):
    d.mkdir(parents=True, exist_ok=True)


# Dark UI Palette
BG_MAIN = "#0f1117"
BG_PANEL = "#161922"
BG_CARD = "#1e222f"
BG_INPUT = "#262b3b"
BG_HOVER = "#2f3549"
BORDER_COLOR = "#2e3446"
TEXT_PRIMARY = "#f1f5f9"
TEXT_SECONDARY = "#94a3b8"
TEXT_MUTED = "#64748b"

ACCENT_BLUE = "#3b82f6"
ACCENT_GREEN = "#10b981"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
ACCENT_PURPLE = "#8b5cf6"

QUICK_HASHTAGS = [
    "#twitchclips",
    "#gamingclips",
    "#fyp",
    "#viral",
    "#streamhighlights",
    "#leagueoflegends",
    "#gta6",
    "#gamingfails",
    "#funny",
    "#outplay",
]

HASHTAG_RULES = [
    (
        r"\b(?:gta\s*(?:6|six|vi)|gtavi|vice\s*city|leonida|rockstar)\b",
        ["#gta6", "#gtavi", "#rockstargames", "#vicecity", "#gaming"],
    ),
    (
        r"\b(?:pentakill|quadra|triple|1v\d|league|velja|baron|dragon|challenger)\b",
        ["#leagueoflegends", "#lol", "#lolclips", "#outplay", "#gaming"],
    ),
    (
        r"\b(?:cooked|fail|int|died|throw|no\s+way|icant|kekw)\b",
        ["#gamingfails", "#funny", "#twitchfails", "#viral"],
    ),
]


def find_ffmpeg() -> str | None:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


FFMPEG_BIN = find_ffmpeg()


def parse_stem_info(stem: str) -> tuple[str, int]:
    m = re.match(r"^(.+?)_(\d{8}_\d{6})_score(\d+)$", stem)
    if m:
        return m.group(1), int(m.group(3))
    parts = stem.split("_")
    channel = parts[0] if parts else "unknown"
    score = 0
    for p in parts:
        if p.startswith("score") and p[5:].isdigit():
            score = int(p[5:])
    return channel, score


def build_caption_preview(channel: str, title: str, transcript: str, saved_tags: list[str]) -> tuple[str, str]:
    clean_creator_tag = re.sub(r"[^a-zA-Z0-9]", "", channel).lower()
    combined = f"{title} {transcript}".lower()

    tags = [f"#{clean_creator_tag}", "#twitch", "#twitchclips", "#gamingclips"]
    if saved_tags:
        tags.extend(saved_tags)

    for pattern, topic_tags in HASHTAG_RULES:
        if re.search(pattern, combined):
            tags.extend(topic_tags)
            break
    else:
        tags.extend(["#streamhighlights", "#fyp", "#viral"])

    seen = set()
    unique_tags = []
    for t in tags:
        t_low = t.lower().strip()
        if t_low and not t_low.startswith("#"):
            t_low = f"#{t_low}"
        if t_low and t_low not in seen:
            seen.add(t_low)
            unique_tags.append(t_low)

    hashtag_str = " ".join(unique_tags[:8])
    yt_title = f"{title} | Twitch: {channel} #Shorts"
    if len(yt_title) > 100:
        yt_title = f"{title} #Shorts"[:100]

    social_caption = (
        f"{title} 🔥\n\n"
        f"Twitch: {channel}\n"
        f".\n"
        f"{hashtag_str}"
    )[:2100]

    return yt_title, social_caption


class VideoDecoder:
    """Decodes and resizes video frames on a background thread into an 8-frame lookahead buffer."""

    def __init__(self, buffer_size: int = 8):
        self.buffer_size = buffer_size
        self.state_lock = threading.Lock()
        self.cap_lock = threading.Lock()
        self.wake_event = threading.Event()

        self.cap: cv2.VideoCapture | None = None
        self.buffer: deque[tuple[int, np.ndarray]] = deque()
        self.gen: int = 0
        self.decode_cursor: int = 0
        self.cap_pos: int = 0

        self.fps: float = 30.0
        self.total_frames: int = 0
        self.vid_w: int = 1080
        self.vid_h: int = 1920
        self.target_size: tuple[int, int] = (420, 746)
        self.running: bool = True

        threading.Thread(target=self._worker, daemon=True).start()

    def open(self, path: Path, box_w: int, box_h: int) -> tuple[bool, float, int]:
        with self.state_lock:
            self.gen += 1
            self.buffer.clear()

        with self.cap_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                return False, 30.0, 0

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            vid_w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            vid_h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

            with self.state_lock:
                self.cap = cap
                self.fps = fps
                self.total_frames = total_frames
                self.vid_w = vid_w
                self.vid_h = vid_h
                self.decode_cursor = 0
                self.cap_pos = 0
                self.target_size = self._compute_scaled_size(vid_w, vid_h, box_w, box_h)

        self.wake_event.set()
        return True, fps, total_frames

    def close(self):
        with self.state_lock:
            self.gen += 1
            self.buffer.clear()
        with self.cap_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def shutdown(self):
        self.running = False
        self.wake_event.set()
        self.close()

    @staticmethod
    def _compute_scaled_size(vid_w: int, vid_h: int, box_w: int, box_h: int) -> tuple[int, int]:
        bw = max(200, box_w - 12)
        bh = max(280, box_h - 12)
        scale = min(bw / vid_w, bh / vid_h)
        return max(1, int(vid_w * scale)), max(1, int(vid_h * scale))

    def update_box_size(self, box_w: int, box_h: int, current_frame: int) -> bool:
        with self.state_lock:
            if self.cap is None:
                return False
            new_size = self._compute_scaled_size(self.vid_w, self.vid_h, box_w, box_h)
            if new_size == self.target_size:
                return False
            self.target_size = new_size
            self.gen += 1
            self.buffer.clear()
            self.decode_cursor = max(0, min(self.total_frames - 1, current_frame))
        self.wake_event.set()
        return True

    def seek(self, frame_idx: int):
        with self.state_lock:
            if self.cap is None:
                return
            target = max(0, min(self.total_frames - 1, frame_idx))
            while self.buffer and self.buffer[0][0] < target:
                self.buffer.popleft()
            if self.buffer and self.buffer[0][0] == target:
                self.wake_event.set()
                return
            self.gen += 1
            self.buffer.clear()
            self.decode_cursor = target
        self.wake_event.set()

    def pop_frame(self, target_idx: int) -> tuple[int, np.ndarray] | None:
        with self.state_lock:
            if self.cap is None:
                return None

            while len(self.buffer) > 1 and self.buffer[0][0] < target_idx:
                self.buffer.popleft()

            if self.buffer:
                head_idx, head_rgb = self.buffer[0]
                if head_idx == target_idx or (head_idx < target_idx and len(self.buffer) == 1):
                    self.buffer.popleft()
                    self.wake_event.set()
                    return head_idx, head_rgb

                if head_idx - target_idx > 20:
                    self.gen += 1
                    self.buffer.clear()
                    self.decode_cursor = target_idx
                    self.wake_event.set()
                return None

            if abs(self.decode_cursor - target_idx) > 20:
                self.gen += 1
                self.decode_cursor = target_idx
            self.wake_event.set()
            return None

    def _worker(self):
        while self.running:
            with self.state_lock:
                should_decode = (
                    self.cap is not None
                    and len(self.buffer) < self.buffer_size
                    and self.decode_cursor < self.total_frames
                )
                if not should_decode:
                    self.wake_event.clear()
                else:
                    gen = self.gen
                    wanted_idx = self.decode_cursor
                    tw, th = self.target_size

            if not should_decode:
                self.wake_event.wait(timeout=0.05)
                continue

            with self.cap_lock:
                if self.cap is None or self.gen != gen:
                    continue

                if wanted_idx != self.cap_pos:
                    gap = wanted_idx - self.cap_pos
                    if 0 < gap <= 24:
                        for _ in range(gap):
                            self.cap.grab()
                    else:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, wanted_idx)
                    self.cap_pos = wanted_idx

                ok, frame = self.cap.read()
                self.cap_pos += 1

            if not ok:
                with self.state_lock:
                    if self.gen == gen:
                        self.decode_cursor = self.total_frames
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)

            with self.state_lock:
                if self.gen == gen:
                    self.buffer.append((wanted_idx, resized))
                    self.decode_cursor = wanted_idx + 1


class AudioEngine:
    """Handles background WAV extraction, waveform peak generation, and low-latency playback."""

    def __init__(self):
        self.wav_cache: dict[str, Path] = {}
        self.wave_cache: dict[str, list[float]] = {}
        self.lock = threading.Lock()
        self.current_wav: Path | None = None
        self.current_sound = None
        self.current_channel = None
        self.is_playing = False
        self.volume = 0.85
        self.pygame_ready = False

        if HAS_PYGAME:
            try:
                pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=1024)
                pygame.mixer.init()
                self.pygame_ready = bool(pygame.mixer.get_init())
            except Exception:
                self.pygame_ready = False

    def prepare_async(self, mp4_path: Path, callback=None):
        key = f"{mp4_path.stem}_{int(mp4_path.stat().st_mtime)}"
        with self.lock:
            if key in self.wav_cache and self.wav_cache[key].exists() and key in self.wave_cache:
                if callback:
                    callback(self.wav_cache[key], self.wave_cache[key])
                return

        def worker():
            wav_path = TEMP_AUDIO_DIR / f"{key}.wav"
            if not wav_path.exists() or wav_path.stat().st_size == 0:
                if FFMPEG_BIN:
                    subprocess.run(
                        [
                            FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(mp4_path),
                            "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
                            str(wav_path),
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
            peaks = self._compute_waveform(wav_path, bins=140)
            with self.lock:
                if wav_path.exists():
                    self.wav_cache[key] = wav_path
                self.wave_cache[key] = peaks
            if callback:
                callback(wav_path if wav_path.exists() else None, peaks)

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _compute_waveform(wav_path: Path, bins: int = 140) -> list[float]:
        if not wav_path.exists() or wav_path.stat().st_size < 100:
            return [0.15] * bins
        try:
            with wave.open(str(wav_path), "rb") as wf:
                n_frames = wf.getnframes()
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                if n_frames == 0 or sampwidth != 2:
                    return [0.15] * bins
                raw = wf.readframes(n_frames)
            samples = np.frombuffer(raw, dtype=np.int16)
            if n_channels > 1:
                samples = samples[::n_channels]
            if len(samples) < bins:
                return [0.2] * bins
            chunks = np.array_split(np.abs(samples.astype(np.float32)), bins)
            peaks = [float(np.percentile(c, 92)) if len(c) else 0.0 for c in chunks]
            max_val = max(peaks) or 1.0
            return [max(0.06, min(1.0, p / max_val)) for p in peaks]
        except Exception:
            return [0.15] * bins

    @staticmethod
    def _slice_wav_bytes(wav_path: Path, start_sec: float) -> bytes | None:
        try:
            if start_sec <= 0.05:
                return wav_path.read_bytes()
            with wave.open(str(wav_path), "rb") as wf:
                params = wf.getparams()
                start_frame = min(params.nframes, max(0, int(start_sec * params.framerate)))
                wf.setpos(start_frame)
                frames = wf.readframes(params.nframes - start_frame)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as out_wf:
                out_wf.setparams(params)
                out_wf.writeframes(frames)
            return buf.getvalue()
        except Exception:
            return None

    def _apply_winmm_volume(self):
        if os.name != "nt":
            return
        try:
            import ctypes
            level = int(round(self.volume * 0xFFFF))
            dw_vol = (level << 16) | level
            ctypes.windll.winmm.waveOutSetVolume(0, dw_vol)
        except Exception:
            pass

    def load(self, wav_path: Path | None):
        self.stop()
        self.current_wav = wav_path
        self.current_sound = None

    def play(self, start_sec: float = 0.0):
        if not self.current_wav or not self.current_wav.exists():
            return

        if self.pygame_ready:
            try:
                if self.current_channel:
                    self.current_channel.stop()
                wav_bytes = self._slice_wav_bytes(self.current_wav, start_sec)
                if wav_bytes:
                    snd = pygame.mixer.Sound(file=io.BytesIO(wav_bytes))
                    snd.set_volume(self.volume)
                    ch = snd.play()
                    if ch:
                        ch.set_volume(self.volume)
                    self.current_sound = snd
                    self.current_channel = ch
                    self.is_playing = True
                    return
            except Exception:
                pass

        if HAS_WINSOUND:
            try:
                self._apply_winmm_volume()
                target_path = self.current_wav
                if start_sec > 0.05:
                    wav_bytes = self._slice_wav_bytes(self.current_wav, start_sec)
                    if wav_bytes:
                        seek_wav = TEMP_AUDIO_DIR / "_winsound_seek.wav"
                        seek_wav.write_bytes(wav_bytes)
                        target_path = seek_wav
                winsound.PlaySound(
                    str(target_path),
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
                self.is_playing = True
            except Exception:
                pass

    def pause(self):
        if self.pygame_ready and self.current_channel:
            try:
                self.current_channel.pause()
            except Exception:
                pass
        elif HAS_WINSOUND:
            try:
                winsound.PlaySound(None, 0)
            except Exception:
                pass
        self.is_playing = False

    def resume(self, pos_sec: float):
        self.play(pos_sec)

    def stop(self):
        if self.pygame_ready and self.current_channel:
            try:
                self.current_channel.stop()
            except Exception:
                pass
        elif HAS_WINSOUND:
            try:
                winsound.PlaySound(None, 0)
            except Exception:
                pass
        self.current_channel = None
        self.is_playing = False

    def set_volume(self, vol: float):
        self.volume = max(0.0, min(1.0, vol))
        if self.pygame_ready:
            try:
                if self.current_sound:
                    self.current_sound.set_volume(self.volume)
                if self.current_channel:
                    self.current_channel.set_volume(self.volume)
            except Exception:
                pass
        else:
            self._apply_winmm_volume()


class ClipReviewerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("my-live-clipper — Studio Clip Reviewer")
        self.root.geometry("1460x900")
        self.root.minsize(1220, 780)
        self.root.configure(bg=BG_MAIN)

        self.audio = AudioEngine()
        self.decoder = VideoDecoder(buffer_size=8)

        # Clip state
        self.all_clips: list[dict] = []
        self.filtered_clips: list[dict] = []
        self.current_idx: int = -1
        self.current_clip: dict | None = None
        self.undo_stack: list[dict] = []

        # Video playback state
        self.has_video: bool = False
        self.fps: float = 30.0
        self.total_frames: int = 0
        self.duration_sec: float = 0.0
        self.current_frame_idx: int = 0
        self.pending_display_frame: int | None = None
        self.playing: bool = False
        self.playback_speed: float = 1.0
        self.play_anchor_ts: float = 0.0
        self.play_anchor_frame: int = 0
        self.photo_image: ImageTk.PhotoImage | None = None

        # Trim & waveform state
        self.trim_in_sec: float = 0.0
        self.trim_out_sec: float = 0.0
        self.preview_trim_only: bool = False
        self.waveform_peaks: list[float] = [0.15] * 140
        self.wave_bar_ids: list[int] = []
        self.wave_bar_states: list[int] = []
        self.playhead_id: int | None = None
        self.dragging_timeline: bool = False

        # UI Variables
        self.filter_channel_var = tk.StringVar(value="All Channels")
        self.sort_mode_var = tk.StringVar(value="Highest Score")
        self.title_var = tk.StringVar()
        self.custom_tag_var = tk.StringVar()
        self.volume_var = tk.DoubleVar(value=85.0)
        self.speed_var = tk.StringVar(value="1.0x")
        self.status_banner_var = tk.StringVar(value="Ready")

        self.active_tags: list[str] = []
        self.tag_chip_buttons: dict[str, tk.Button] = {}

        self._setup_styles()
        self._build_ui()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.refresh_clip_list(select_first=True)
        self._schedule_tick()
        self._poll_uploader_queue()

    def _on_close(self):
        self.playing = False
        self.audio.stop()
        self.decoder.shutdown()
        self.root.destroy()

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_INPUT,
            foreground=TEXT_PRIMARY,
            bordercolor=BORDER_COLOR,
            arrowcolor=TEXT_PRIMARY,
        )

    def _build_ui(self):
        # Top Header Bar
        header = tk.Frame(self.root, bg=BG_PANEL, height=48, highlightthickness=1, highlightbackground=BORDER_COLOR)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        tk.Label(
            header,
            text="⚡ MY-LIVE-CLIPPER STUDIO",
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
        ).pack(side=tk.LEFT, padx=16)

        self.queue_counter_lbl = tk.Label(
            header,
            text="0 clips pending review",
            bg=BG_CARD,
            fg=ACCENT_BLUE,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
        )
        self.queue_counter_lbl.pack(side=tk.LEFT, padx=8)

        tk.Label(
            header,
            textvariable=self.status_banner_var,
            bg=BG_PANEL,
            fg=ACCENT_GREEN,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT, padx=16)

        # Main 3-Column Body
        body = tk.Frame(self.root, bg=BG_MAIN)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ---------------- LEFT SIDEBAR (Queue + Uploader Status) ----------------
        left_col = tk.Frame(body, bg=BG_PANEL, width=290, highlightthickness=1, highlightbackground=BORDER_COLOR)
        left_col.pack(side=tk.LEFT, fill=tk.Y)
        left_col.pack_propagate(False)

        filter_box = tk.Frame(left_col, bg=BG_PANEL)
        filter_box.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(filter_box, text="CHANNEL FILTER", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
        self.channel_combo = ttk.Combobox(
            filter_box, textvariable=self.filter_channel_var, state="readonly", style="Dark.TCombobox"
        )
        self.channel_combo.pack(fill=tk.X, pady=(2, 8))
        self.channel_combo.bind("<<ComboboxSelected>>", lambda e: self._apply_filters(select_first=True))

        sort_row = tk.Frame(filter_box, bg=BG_PANEL)
        sort_row.pack(fill=tk.X)
        tk.Label(sort_row, text="SORT BY", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        tk.Button(
            sort_row,
            text="↻ Refresh",
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            activebackground=BG_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 8),
            padx=8,
            command=lambda: self.refresh_clip_list(keep_current=True),
        ).pack(side=tk.RIGHT)

        self.sort_combo = ttk.Combobox(
            filter_box,
            textvariable=self.sort_mode_var,
            values=["Highest Score", "Newest First", "Oldest First"],
            state="readonly",
            style="Dark.TCombobox",
        )
        self.sort_combo.pack(fill=tk.X, pady=(2, 4))
        self.sort_combo.bind("<<ComboboxSelected>>", lambda e: self._apply_filters(select_first=True))

        # Scrollable Clip Listbox
        list_frame = tk.Frame(left_col, bg=BG_PANEL)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        self.clip_listbox = tk.Listbox(
            list_frame,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            selectbackground=ACCENT_BLUE,
            selectforeground="#ffffff",
            highlightthickness=0,
            bd=0,
            font=("Consolas", 9),
            activestyle="none",
        )
        scrollbar = tk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.clip_listbox.yview)
        self.clip_listbox.configure(yscrollcommand=scrollbar.set)
        self.clip_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.clip_listbox.bind("<<ListboxSelect>>", self._on_listbox_select)

        # Live Uploader Queue Monitor Card
        up_card = tk.Frame(left_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        up_card.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)

        up_hdr = tk.Frame(up_card, bg=BG_CARD)
        up_hdr.pack(fill=tk.X, padx=8, pady=(6, 2))
        tk.Label(
            up_hdr,
            text="📤 LIVE-UPLOADER QUEUE",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        self.debug_img_btn = tk.Button(
            up_hdr,
            text="Debug PNG",
            bg=ACCENT_RED,
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 7, "bold"),
            padx=6,
            command=self._open_tiktok_debug,
        )

        self.uploader_status_lbl = tk.Label(
            up_card,
            text="Queue empty",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Consolas", 8),
            justify=tk.LEFT,
            anchor="w",
        )
        self.uploader_status_lbl.pack(fill=tk.X, padx=8, pady=(2, 8))

        # ---------------- CENTER STAGE (Video + Waveform Timeline + Controls) ----------------
        center_col = tk.Frame(body, bg=BG_MAIN)
        center_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

        video_wrap = tk.Frame(center_col, bg="#07080b", highlightthickness=1, highlightbackground=BORDER_COLOR)
        video_wrap.pack(fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(video_wrap, bg="#07080b", text="No clips in data/clips", fg=TEXT_MUTED, font=("Segoe UI", 12))
        self.video_label.pack(fill=tk.BOTH, expand=True)
        self.video_label.bind("<Configure>", self._on_video_box_resize)

        # Waveform + Trim Timeline Canvas
        timeline_card = tk.Frame(center_col, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER_COLOR)
        timeline_card.pack(fill=tk.X, pady=(8, 0))

        time_top = tk.Frame(timeline_card, bg=BG_PANEL)
        time_top.pack(fill=tk.X, padx=12, pady=(6, 2))

        self.time_readout_lbl = tk.Label(
            time_top,
            text="00:00.0 / 00:00.0",
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            font=("Consolas", 9, "bold"),
        )
        self.time_readout_lbl.pack(side=tk.LEFT)

        self.trim_readout_lbl = tk.Label(
            time_top,
            text="Trim: 0.0s → 0.0s (Full Clip)",
            bg=BG_PANEL,
            fg=ACCENT_AMBER,
            font=("Consolas", 9, "bold"),
        )
        self.trim_readout_lbl.pack(side=tk.RIGHT)

        self.timeline_canvas = tk.Canvas(
            timeline_card,
            height=64,
            bg=BG_CARD,
            highlightthickness=0,
            cursor="hand2",
        )
        self.timeline_canvas.pack(fill=tk.X, padx=12, pady=(2, 8))
        self.timeline_canvas.bind("<Button-1>", self._on_timeline_click)
        self.timeline_canvas.bind("<B1-Motion>", self._on_timeline_drag)
        self.timeline_canvas.bind("<ButtonRelease-1>", self._on_timeline_release)
        self.timeline_canvas.bind("<Configure>", lambda e: self._rebuild_timeline_static())

        # Transport & Trim Toolbar
        ctrl_bar = tk.Frame(timeline_card, bg=BG_PANEL)
        ctrl_bar.pack(fill=tk.X, padx=12, pady=(0, 10))

        self.play_btn = self._make_btn(ctrl_bar, "▶ Play", ACCENT_BLUE, self.toggle_play, width=9)
        self.play_btn.pack(side=tk.LEFT, padx=(0, 4))

        self._make_btn(ctrl_bar, "◀ -1f", BG_INPUT, lambda: self.step_frames(-1)).pack(side=tk.LEFT, padx=2)
        self._make_btn(ctrl_bar, "+1f ▶", BG_INPUT, lambda: self.step_frames(1)).pack(side=tk.LEFT, padx=2)

        tk.Frame(ctrl_bar, bg=BORDER_COLOR, width=1, height=22).pack(side=tk.LEFT, padx=8)

        self._make_btn(ctrl_bar, "[ Set In", BG_INPUT, self.set_trim_in, fg=ACCENT_GREEN).pack(side=tk.LEFT, padx=2)
        self._make_btn(ctrl_bar, "] Set Out", BG_INPUT, self.set_trim_out, fg=ACCENT_RED).pack(side=tk.LEFT, padx=2)
        self.preview_trim_btn = self._make_btn(ctrl_bar, "Loop Trim (P)", BG_INPUT, self.toggle_trim_preview)
        self.preview_trim_btn.pack(side=tk.LEFT, padx=2)
        self._make_btn(ctrl_bar, "Reset", BG_INPUT, self.reset_trim).pack(side=tk.LEFT, padx=2)

        # Right side of transport: Speed & Volume
        self.vol_pct_lbl = tk.Label(
            ctrl_bar, text="85%", bg=BG_PANEL, fg=TEXT_SECONDARY, font=("Consolas", 8), width=4
        )
        self.vol_pct_lbl.pack(side=tk.RIGHT, padx=(2, 0))

        vol_scale = tk.Scale(
            ctrl_bar,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.volume_var,
            showvalue=False,
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            troughcolor=BG_INPUT,
            highlightthickness=0,
            length=80,
            command=self._on_volume_change,
        )
        vol_scale.pack(side=tk.RIGHT, padx=(4, 0))
        tk.Label(ctrl_bar, text="🔊", bg=BG_PANEL, fg=TEXT_SECONDARY, font=("Segoe UI", 9)).pack(side=tk.RIGHT)

        speed_menu = ttk.Combobox(
            ctrl_bar,
            textvariable=self.speed_var,
            values=["0.5x", "0.75x", "1.0x", "1.25x", "1.5x", "2.0x"],
            width=5,
            state="readonly",
            style="Dark.TCombobox",
        )
        speed_menu.pack(side=tk.RIGHT, padx=8)
        speed_menu.bind("<<ComboboxSelected>>", self._on_speed_change)

        # ---------------- RIGHT INSPECTOR (Metadata, Hashtags, Preview, Actions) ----------------
        right_col = tk.Frame(body, bg=BG_PANEL, width=385, highlightthickness=1, highlightbackground=BORDER_COLOR)
        right_col.pack(side=tk.RIGHT, fill=tk.Y)
        right_col.pack_propagate(False)

        # Score & Streamer Header
        meta_hdr = tk.Frame(right_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        meta_hdr.pack(fill=tk.X, padx=12, pady=(12, 8))

        self.clip_title_header = tk.Label(
            meta_hdr,
            text="No Clip Selected",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.clip_title_header.pack(fill=tk.X, padx=10, pady=(8, 2))

        self.score_pills_lbl = tk.Label(
            meta_hdr,
            text="Score: -- | Chat: -- | Audio: -- | Speech: --",
            bg=BG_CARD,
            fg=ACCENT_AMBER,
            font=("Consolas", 8, "bold"),
            anchor="w",
        )
        self.score_pills_lbl.pack(fill=tk.X, padx=10, pady=(0, 8))

        # Hook Title Editor
        title_sec = tk.Frame(right_col, bg=BG_PANEL)
        title_sec.pack(fill=tk.X, padx=12, pady=4)

        t_lbl_row = tk.Frame(title_sec, bg=BG_PANEL)
        t_lbl_row.pack(fill=tk.X)
        tk.Label(t_lbl_row, text="HOOK TITLE", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT)
        self.char_count_lbl = tk.Label(
            t_lbl_row, text="0 / 100 YT chars", bg=BG_PANEL, fg=TEXT_SECONDARY, font=("Consolas", 8)
        )
        self.char_count_lbl.pack(side=tk.RIGHT)

        self.title_entry = tk.Entry(
            title_sec,
            textvariable=self.title_var,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 10, "bold"),
        )
        self.title_entry.pack(fill=tk.X, ipady=6, pady=(3, 4))
        self.title_var.trace_add("write", lambda *_: self._update_live_preview())

        # Quick Title Transform Buttons
        t_btns = tk.Frame(title_sec, bg=BG_PANEL)
        t_btns.pack(fill=tk.X)
        for label, fn in (
            ("UPPER", lambda: self.title_var.set(self.title_var.get().upper())),
            ("Title Case", lambda: self.title_var.set(self.title_var.get().title())),
            ("+ 🔥", lambda: self.title_var.set(f"{self.title_var.get().strip()} 🔥")),
            ("+ 💀", lambda: self.title_var.set(f"{self.title_var.get().strip()} 💀")),
            ("Clean", self._clean_title_text),
        ):
            tk.Button(
                t_btns,
                text=label,
                bg=BG_INPUT,
                fg=TEXT_SECONDARY,
                activebackground=BG_HOVER,
                activeforeground=TEXT_PRIMARY,
                relief=tk.FLAT,
                font=("Segoe UI", 8),
                padx=7,
                pady=2,
                command=fn,
            ).pack(side=tk.LEFT, padx=(0, 4))

        # Hashtag Manager
        tag_sec = tk.Frame(right_col, bg=BG_PANEL)
        tag_sec.pack(fill=tk.X, padx=12, pady=(10, 4))

        tk.Label(tag_sec, text="HASHTAGS (CLICK TO TOGGLE)", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")

        chips_wrap = tk.Frame(tag_sec, bg=BG_PANEL)
        chips_wrap.pack(fill=tk.X, pady=(4, 4))
        for idx, tag in enumerate(QUICK_HASHTAGS):
            btn = tk.Button(
                chips_wrap,
                text=tag,
                bg=BG_INPUT,
                fg=TEXT_SECONDARY,
                relief=tk.FLAT,
                font=("Consolas", 8),
                padx=6,
                pady=2,
                command=lambda t=tag: self._toggle_hashtag(t),
            )
            btn.grid(row=idx // 3, column=idx % 3, sticky="ew", padx=2, pady=2)
            self.tag_chip_buttons[tag] = btn
        for c in range(3):
            chips_wrap.columnconfigure(c, weight=1)

        add_tag_row = tk.Frame(tag_sec, bg=BG_PANEL)
        add_tag_row.pack(fill=tk.X, pady=(2, 0))
        self.tag_entry = tk.Entry(
            add_tag_row,
            textvariable=self.custom_tag_var,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Consolas", 9),
        )
        self.tag_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
        self.tag_entry.bind("<Return>", lambda e: self._add_custom_hashtag())
        tk.Button(
            add_tag_row,
            text="+ Add Tag",
            bg=ACCENT_PURPLE,
            fg="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            command=self._add_custom_hashtag,
        ).pack(side=tk.RIGHT, padx=(6, 0))

        # Live Social Caption Preview
        prev_sec = tk.Frame(right_col, bg=BG_PANEL)
        prev_sec.pack(fill=tk.X, padx=12, pady=(8, 4))
        tk.Label(prev_sec, text="SOCIAL CAPTION PREVIEW (YT / TIKTOK / IG)", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")

        self.preview_text = tk.Text(
            prev_sec,
            height=6,
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            relief=tk.FLAT,
            font=("Consolas", 8),
            wrap=tk.WORD,
            padx=8,
            pady=6,
        )
        self.preview_text.pack(fill=tk.X, pady=(3, 0))
        self.preview_text.configure(state=tk.DISABLED)

        # Transcript Box
        trans_sec = tk.Frame(right_col, bg=BG_PANEL)
        trans_sec.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 4))
        tk.Label(trans_sec, text="WHISPER TRANSCRIPT", bg=BG_PANEL, fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")

        self.transcript_text = tk.Text(
            trans_sec,
            height=4,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            wrap=tk.WORD,
            padx=8,
            pady=6,
        )
        self.transcript_text.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self.transcript_text.configure(state=tk.DISABLED)

        # Primary Triage Action Buttons
        action_box = tk.Frame(right_col, bg=BG_PANEL)
        action_box.pack(side=tk.BOTTOM, fill=tk.X, padx=12, pady=12)

        self.approve_btn = tk.Button(
            action_box,
            text="✓ APPROVE & QUEUE (Space)",
            bg=ACCENT_GREEN,
            fg="#ffffff",
            activebackground="#059669",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 10, "bold"),
            pady=9,
            command=self.approve_current_clip,
        )
        self.approve_btn.pack(fill=tk.X, pady=(0, 6))

        sub_actions = tk.Frame(action_box, bg=BG_PANEL)
        sub_actions.pack(fill=tk.X)

        self.reject_btn = tk.Button(
            sub_actions,
            text="✕ Reject (Del)",
            bg=ACCENT_RED,
            fg="#ffffff",
            activebackground="#dc2626",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            pady=7,
            command=self.reject_current_clip,
        )
        self.reject_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.undo_btn = tk.Button(
            sub_actions,
            text="↶ Undo (Ctrl+Z)",
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            activebackground=BG_HOVER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            pady=7,
            command=self.undo_last_action,
        )
        self.undo_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

    @staticmethod
    def _make_btn(parent, text: str, bg: str, cmd, fg: str = TEXT_PRIMARY, width: int | None = None):
        kwargs = {
            "text": text,
            "bg": bg,
            "fg": fg,
            "activebackground": BG_HOVER,
            "activeforeground": TEXT_PRIMARY,
            "relief": tk.FLAT,
            "font": ("Segoe UI", 8, "bold"),
            "padx": 8,
            "pady": 4,
            "command": cmd,
        }
        if width:
            kwargs["width"] = width
        return tk.Button(parent, **kwargs)

    def _bind_shortcuts(self):
        def guard(fn):
            def handler(event):
                if isinstance(event.widget, (tk.Entry, tk.Text, ttk.Combobox)):
                    return
                fn()
                return "break"
            return handler

        self.root.bind("<space>", guard(self.approve_current_clip))
        self.root.bind("<Delete>", guard(self.reject_current_clip))
        self.root.bind("<k>", guard(self.toggle_play))
        self.root.bind("<p>", guard(self.toggle_trim_preview))
        self.root.bind("<bracketleft>", guard(self.set_trim_in))
        self.root.bind("<bracketright>", guard(self.set_trim_out))
        self.root.bind("<comma>", guard(lambda: self.step_frames(-1)))
        self.root.bind("<period>", guard(lambda: self.step_frames(1)))
        self.root.bind("<Left>", guard(lambda: self.seek_relative(-2.0)))
        self.root.bind("<Right>", guard(lambda: self.seek_relative(2.0)))
        self.root.bind("<Up>", guard(lambda: self.select_offset(-1)))
        self.root.bind("<Down>", guard(lambda: self.select_offset(1)))
        self.root.bind("<Control-z>", lambda e: self.undo_last_action())
        self.root.bind("<Escape>", lambda e: self.root.focus_set())

    # ---------------- CLIP DISCOVERY & FILTERING ----------------

    def refresh_clip_list(self, select_first: bool = False, keep_current: bool = False):
        prev_stem = self.current_clip["stem"] if (keep_current and self.current_clip) else None
        clips = []
        channels = set()

        for mp4 in CLIPS_DIR.glob("*.mp4"):
            if mp4.name.startswith(".") or "_trimmed_tmp" in mp4.name:
                continue
            stem = mp4.stem
            json_path = CLIPS_DIR / f"{stem}.json"
            meta = {}
            if json_path.exists():
                try:
                    meta = json.loads(json_path.read_text(encoding="utf-8"))
                except Exception:
                    pass

            parsed_ch, parsed_score = parse_stem_info(stem)
            channel = meta.get("channel") or parsed_ch
            score = float(meta.get("score", parsed_score))
            channels.add(channel)

            clips.append({
                "stem": stem,
                "mp4": mp4,
                "json": json_path,
                "ass": CLIPS_DIR / f"{stem}.ass",
                "channel": channel,
                "score": score,
                "mtime": mp4.stat().st_mtime,
                "meta": meta,
            })

        self.all_clips = clips
        channel_options = ["All Channels"] + sorted(channels, key=str.lower)
        self.channel_combo["values"] = channel_options
        if self.filter_channel_var.get() not in channel_options:
            self.filter_channel_var.set("All Channels")

        self._apply_filters(select_first=select_first, target_stem=prev_stem)

        for item in self.filtered_clips[:3]:
            self.audio.prepare_async(item["mp4"])

    def _apply_filters(self, select_first: bool = False, target_stem: str | None = None):
        ch_filter = self.filter_channel_var.get()
        sort_mode = self.sort_mode_var.get()

        items = [
            c for c in self.all_clips
            if ch_filter == "All Channels" or c["channel"].lower() == ch_filter.lower()
        ]

        if sort_mode == "Highest Score":
            items.sort(key=lambda x: (x["score"], x["mtime"]), reverse=True)
        elif sort_mode == "Newest First":
            items.sort(key=lambda x: x["mtime"], reverse=True)
        else:
            items.sort(key=lambda x: x["mtime"])

        self.filtered_clips = items
        self.queue_counter_lbl.configure(text=f"{len(items)} clip(s) pending review")

        self.clip_listbox.delete(0, tk.END)
        for c in items:
            title_snip = (c["meta"].get("generated_title") or c["stem"])[:24]
            self.clip_listbox.insert(
                tk.END, f"[{int(c['score']):02d}] {c['channel'][:10]:<10} | {title_snip}"
            )

        if not items:
            self._unload_video()
            return

        new_idx = 0
        if target_stem:
            for i, c in enumerate(items):
                if c["stem"] == target_stem:
                    new_idx = i
                    break
        elif not select_first and 0 <= self.current_idx < len(items):
            new_idx = self.current_idx

        self.load_clip_by_index(new_idx)

    def _on_listbox_select(self, event):
        sel = self.clip_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx != self.current_idx:
            self.load_clip_by_index(idx)

    def select_offset(self, delta: int):
        if not self.filtered_clips:
            return
        nxt = max(0, min(len(self.filtered_clips) - 1, self.current_idx + delta))
        if nxt != self.current_idx:
            self.load_clip_by_index(nxt)

    # ---------------- VIDEO & AUDIO LOADING ----------------

    def _unload_video(self):
        self.playing = False
        self.has_video = False
        self.pending_display_frame = None
        self.audio.stop()
        self.decoder.close()
        self.current_clip = None
        self.current_idx = -1
        self.video_label.configure(image="", text="All clips reviewed! Waiting for new clips in data/clips...")
        self.clip_title_header.configure(text="No Clip Selected")
        self.score_pills_lbl.configure(text="Score: -- | Chat: -- | Audio: -- | Speech: --")

    def _on_video_box_resize(self, event):
        if not self.has_video:
            return
        if self.decoder.update_box_size(event.width, event.height, self.current_frame_idx):
            if not self.playing:
                self.pending_display_frame = self.current_frame_idx

    def load_clip_by_index(self, idx: int):
        if idx < 0 or idx >= len(self.filtered_clips):
            self._unload_video()
            return

        self.playing = False
        self.audio.stop()

        self.current_idx = idx
        clip = self.filtered_clips[idx]
        self.current_clip = clip

        self.clip_listbox.selection_clear(0, tk.END)
        self.clip_listbox.selection_set(idx)
        self.clip_listbox.see(idx)

        box_w = self.video_label.winfo_width() or 460
        box_h = self.video_label.winfo_height() or 760
        ok, fps, total_frames = self.decoder.open(clip["mp4"], box_w, box_h)
        if not ok:
            self.has_video = False
            self.status_banner_var.set(f"Error opening {clip['mp4'].name}")
            return

        self.has_video = True
        self.fps = fps
        self.total_frames = total_frames
        self.duration_sec = self.total_frames / self.fps
        self.current_frame_idx = 0
        self.pending_display_frame = 0
        self.trim_in_sec = 0.0
        self.trim_out_sec = self.duration_sec
        self.preview_trim_only = False
        self.preview_trim_btn.configure(bg=BG_INPUT, fg=TEXT_PRIMARY)

        # Populate Metadata Inspector
        meta = clip["meta"]
        channel = clip["channel"]
        score = clip["score"]
        c_score = meta.get("chat_score", 0)
        a_score = meta.get("audio_score", 0)
        s_score = meta.get("speech_score", 0)

        self.clip_title_header.configure(text=f"📺 {channel}  •  {clip['mp4'].name}")
        self.score_pills_lbl.configure(
            text=f"Total: {score:.1f}  |  Chat: {c_score:.1f}  |  Audio: {a_score:.1f}  |  Speech: {s_score:.1f}"
        )

        raw_title = (meta.get("generated_title") or f"{channel} insane moment!").strip().strip('"')
        self.title_var.set(raw_title)

        saved_tags = meta.get("hashtags") or []
        self.active_tags = [t.lower() for t in saved_tags]
        self._refresh_hashtag_chips()

        transcript = (meta.get("full_transcript") or "(No speech transcript recorded)").strip()
        self.transcript_text.configure(state=tk.NORMAL)
        self.transcript_text.delete("1.0", tk.END)
        self.transcript_text.insert("1.0", transcript)
        self.transcript_text.configure(state=tk.DISABLED)

        self._update_live_preview()
        self._rebuild_timeline_static()

        # Load audio & waveform asynchronously, then auto-play
        def on_audio_ready(wav_path, peaks):
            def apply_ui():
                if not self.current_clip or self.current_clip["stem"] != clip["stem"]:
                    return
                self.waveform_peaks = peaks
                self._rebuild_timeline_static()
                self.audio.load(wav_path)
                self.playing = True
                self.play_anchor_ts = time.perf_counter()
                self.play_anchor_frame = 0
                self.play_btn.configure(text="⏸ Pause", bg=ACCENT_AMBER)
                self.audio.play(0.0)
            self.root.after(0, apply_ui)

        self.audio.prepare_async(clip["mp4"], callback=on_audio_ready)

        if idx + 1 < len(self.filtered_clips):
            self.audio.prepare_async(self.filtered_clips[idx + 1]["mp4"])

    # ---------------- PLAYBACK LOOP & SEEKING ----------------

    def _schedule_tick(self):
        self.root.after(12, self._on_tick)

    def _on_tick(self):
        try:
            if not self.has_video:
                return

            # Render single pending seek/initial frame while paused
            if self.pending_display_frame is not None and not self.playing:
                res = self.decoder.pop_frame(self.pending_display_frame)
                if res is not None:
                    f_idx, rgb = res
                    self.pending_display_frame = None
                    self._blit_frame(f_idx, rgb)

            if self.playing and not self.dragging_timeline:
                elapsed = time.perf_counter() - self.play_anchor_ts
                target_frame = self.play_anchor_frame + int(elapsed * self.fps * self.playback_speed)

                start_f = int(self.trim_in_sec * self.fps) if self.preview_trim_only else 0
                end_f = int(self.trim_out_sec * self.fps) if self.preview_trim_only else (self.total_frames - 1)
                end_f = max(start_f + 1, min(self.total_frames - 1, end_f))

                if target_frame > end_f:
                    self.play_anchor_ts = time.perf_counter()
                    self.play_anchor_frame = start_f
                    target_frame = start_f
                    self.decoder.seek(start_f)
                    self.audio.play(start_f / self.fps)

                if target_frame > self.current_frame_idx or target_frame == start_f:
                    res = self.decoder.pop_frame(target_frame)
                    if res is not None:
                        f_idx, rgb = res
                        self._blit_frame(f_idx, rgb)
        finally:
            self._schedule_tick()

    def _blit_frame(self, frame_idx: int, rgb: np.ndarray):
        self.current_frame_idx = frame_idx
        img = Image.fromarray(rgb)
        self.photo_image = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=self.photo_image, text="")

        cur_sec = self.current_frame_idx / self.fps
        self.time_readout_lbl.configure(text=f"{cur_sec:05.2f}s / {self.duration_sec:05.2f}s")
        self._update_timeline_playhead()

    def toggle_play(self):
        if not self.has_video:
            return
        if self.playing:
            self.playing = False
            self.audio.pause()
            self.play_btn.configure(text="▶ Play", bg=ACCENT_BLUE)
        else:
            self.playing = True
            self.play_anchor_ts = time.perf_counter()
            self.play_anchor_frame = self.current_frame_idx
            self.play_btn.configure(text="⏸ Pause", bg=ACCENT_AMBER)
            self.audio.resume(self.current_frame_idx / self.fps)

    def step_frames(self, delta: int):
        if not self.has_video:
            return
        if self.playing:
            self.toggle_play()
        target = max(0, min(self.total_frames - 1, self.current_frame_idx + delta))
        self.current_frame_idx = target
        self.pending_display_frame = target
        self.decoder.seek(target)
        self._update_timeline_playhead()

    def seek_relative(self, delta_sec: float):
        if not self.has_video:
            return
        target_sec = max(0.0, min(self.duration_sec, (self.current_frame_idx / self.fps) + delta_sec))
        self.seek_to_sec(target_sec)

    def seek_to_sec(self, target_sec: float):
        if not self.has_video:
            return
        target_sec = max(0.0, min(self.duration_sec, target_sec))
        target_frame = max(0, min(self.total_frames - 1, int(target_sec * self.fps)))
        self.current_frame_idx = target_frame
        self.pending_display_frame = target_frame
        self.decoder.seek(target_frame)
        self._update_timeline_playhead()
        if self.playing:
            self.play_anchor_ts = time.perf_counter()
            self.play_anchor_frame = target_frame
            self.audio.play(target_sec)

    def _on_volume_change(self, val):
        v = float(val)
        self.audio.set_volume(v / 100.0)
        if hasattr(self, "vol_pct_lbl"):
            self.vol_pct_lbl.configure(text=f"{int(round(v))}%")

    def _on_speed_change(self, event=None):
        raw = self.speed_var.get().replace("x", "")
        try:
            self.playback_speed = float(raw)
        except ValueError:
            self.playback_speed = 1.0
        if self.playing:
            self.play_anchor_ts = time.perf_counter()
            self.play_anchor_frame = self.current_frame_idx

    # ---------------- WAVEFORM TIMELINE & TRIMMING ----------------

    def _rebuild_timeline_static(self):
        c = self.timeline_canvas
        c.delete("all")
        self.wave_bar_ids.clear()
        self.wave_bar_states.clear()
        self.playhead_id = None

        w = max(100, c.winfo_width())
        h = max(40, c.winfo_height())

        if self.duration_sec <= 0:
            return

        in_x = int((self.trim_in_sec / self.duration_sec) * w)
        out_x = int((self.trim_out_sec / self.duration_sec) * w)
        cur_x = int(((self.current_frame_idx / self.fps) / self.duration_sec) * w)

        if in_x > 0:
            c.create_rectangle(0, 0, in_x, h, fill="#0b0d12", outline="")
        if out_x < w:
            c.create_rectangle(out_x, 0, w, h, fill="#0b0d12", outline="")

        n_bins = len(self.waveform_peaks)
        bar_w = max(1.0, w / n_bins)
        mid_y = h / 2.0
        for i, amp in enumerate(self.waveform_peaks):
            x0 = i * bar_w
            x1 = max(x0 + 1, x0 + bar_w - 1)
            bar_h = amp * (h * 0.78)
            in_range = in_x <= x0 <= out_x
            if not in_range:
                state = 0
                color = "#1e293b"
            elif x0 <= cur_x:
                state = 2
                color = ACCENT_BLUE
            else:
                state = 1
                color = "#475569"
            bid = c.create_rectangle(x0, mid_y - bar_h / 2, x1, mid_y + bar_h / 2, fill=color, outline="")
            self.wave_bar_ids.append(bid)
            self.wave_bar_states.append(state)

        c.create_line(in_x, 0, in_x, h, fill=ACCENT_GREEN, width=2)
        c.create_polygon(in_x, 0, in_x + 9, 0, in_x, 10, fill=ACCENT_GREEN, outline="")

        c.create_line(out_x, 0, out_x, h, fill=ACCENT_RED, width=2)
        c.create_polygon(out_x, 0, out_x - 9, 0, out_x, 10, fill=ACCENT_RED, outline="")

        self.playhead_id = c.create_line(cur_x, 0, cur_x, h, fill="#ffffff", width=2)

        trimmed_len = max(0.0, self.trim_out_sec - self.trim_in_sec)
        is_trimmed = self.trim_in_sec > 0.1 or (self.duration_sec - self.trim_out_sec) > 0.1
        label = (
            f"Trim: {self.trim_in_sec:.1f}s → {self.trim_out_sec:.1f}s ({trimmed_len:.1f}s)"
            if is_trimmed
            else f"Full Clip ({self.duration_sec:.1f}s)"
        )
        self.trim_readout_lbl.configure(text=label)

    def _update_timeline_playhead(self):
        if self.duration_sec <= 0 or self.playhead_id is None:
            return
        c = self.timeline_canvas
        w = max(100, c.winfo_width())
        h = max(40, c.winfo_height())

        in_x = int((self.trim_in_sec / self.duration_sec) * w)
        out_x = int((self.trim_out_sec / self.duration_sec) * w)
        cur_x = int(((self.current_frame_idx / self.fps) / self.duration_sec) * w)

        c.coords(self.playhead_id, cur_x, 0, cur_x, h)

        n_bins = len(self.wave_bar_ids)
        if n_bins > 0:
            bar_w = max(1.0, w / n_bins)
            for i, bid in enumerate(self.wave_bar_ids):
                x0 = i * bar_w
                if not (in_x <= x0 <= out_x):
                    new_state = 0
                elif x0 <= cur_x:
                    new_state = 2
                else:
                    new_state = 1

                if new_state != self.wave_bar_states[i]:
                    self.wave_bar_states[i] = new_state
                    color = ACCENT_BLUE if new_state == 2 else ("#475569" if new_state == 1 else "#1e293b")
                    c.itemconfig(bid, fill=color)

    def _on_timeline_click(self, event):
        self.dragging_timeline = True
        w = max(1, self.timeline_canvas.winfo_width())
        ratio = max(0.0, min(1.0, event.x / w))
        self.seek_to_sec(ratio * self.duration_sec)

    def _on_timeline_drag(self, event):
        if not self.dragging_timeline or not self.has_video:
            return
        w = max(1, self.timeline_canvas.winfo_width())
        ratio = max(0.0, min(1.0, event.x / w))
        target_frame = max(0, min(self.total_frames - 1, int(ratio * self.duration_sec * self.fps)))
        self.current_frame_idx = target_frame
        self.pending_display_frame = target_frame
        self.decoder.seek(target_frame)
        self._update_timeline_playhead()

    def _on_timeline_release(self, event):
        if self.dragging_timeline:
            self.dragging_timeline = False
            if self.playing:
                self.play_anchor_ts = time.perf_counter()
                self.play_anchor_frame = self.current_frame_idx
                self.audio.play(self.current_frame_idx / self.fps)

    def set_trim_in(self):
        if not self.has_video:
            return
        cur = self.current_frame_idx / self.fps
        if cur >= self.trim_out_sec - 0.5:
            self.trim_out_sec = self.duration_sec
        self.trim_in_sec = max(0.0, cur)
        self._rebuild_timeline_static()

    def set_trim_out(self):
        if not self.has_video:
            return
        cur = self.current_frame_idx / self.fps
        if cur <= self.trim_in_sec + 0.5:
            self.trim_in_sec = 0.0
        self.trim_out_sec = min(self.duration_sec, cur)
        self._rebuild_timeline_static()

    def reset_trim(self):
        self.trim_in_sec = 0.0
        self.trim_out_sec = self.duration_sec
        self.preview_trim_only = False
        self.preview_trim_btn.configure(bg=BG_INPUT, fg=TEXT_PRIMARY)
        self._rebuild_timeline_static()

    def toggle_trim_preview(self):
        self.preview_trim_only = not self.preview_trim_only
        if self.preview_trim_only:
            self.preview_trim_btn.configure(bg=ACCENT_AMBER, fg="#000000")
            self.seek_to_sec(self.trim_in_sec)
        else:
            self.preview_trim_btn.configure(bg=BG_INPUT, fg=TEXT_PRIMARY)

    # ---------------- TITLE & HASHTAG STUDIO ----------------

    def _clean_title_text(self):
        txt = re.sub(r"\s+", " ", self.title_var.get()).strip().strip('"')
        self.title_var.set(txt)

    def _toggle_hashtag(self, tag: str):
        tag_low = tag.lower()
        if tag_low in self.active_tags:
            self.active_tags.remove(tag_low)
        else:
            self.active_tags.append(tag_low)
        self._refresh_hashtag_chips()
        self._update_live_preview()

    def _add_custom_hashtag(self):
        raw = self.custom_tag_var.get().strip().replace(" ", "")
        if not raw:
            return
        if not raw.startswith("#"):
            raw = f"#{raw}"
        tag_low = raw.lower()
        if tag_low not in self.active_tags:
            self.active_tags.append(tag_low)
        self.custom_tag_var.set("")
        self._refresh_hashtag_chips()
        self._update_live_preview()

    def _refresh_hashtag_chips(self):
        for tag, btn in self.tag_chip_buttons.items():
            if tag.lower() in self.active_tags:
                btn.configure(bg=ACCENT_BLUE, fg="#ffffff")
            else:
                btn.configure(bg=BG_INPUT, fg=TEXT_SECONDARY)

    def _update_live_preview(self):
        if not self.current_clip:
            return
        channel = self.current_clip["channel"]
        title = self.title_var.get().strip()
        transcript = self.current_clip["meta"].get("full_transcript", "")

        yt_title, social_caption = build_caption_preview(channel, title, transcript, self.active_tags)
        yt_len = len(f"{title} | Twitch: {channel} #Shorts")
        color = ACCENT_RED if yt_len > 100 else (ACCENT_AMBER if yt_len > 88 else ACCENT_GREEN)
        self.char_count_lbl.configure(text=f"{yt_len} / 100 YT chars", fg=color)

        full_preview = f"[YT Title]: {yt_title}\n{'-' * 36}\n{social_caption}"
        self.preview_text.configure(state=tk.NORMAL)
        self.preview_text.delete("1.0", tk.END)
        self.preview_text.insert("1.0", full_preview)
        self.preview_text.configure(state=tk.DISABLED)

    # ---------------- APPROVE / REJECT / UNDO ----------------

    def approve_current_clip(self):
        if not self.current_clip:
            return

        clip = self.current_clip
        stem = clip["stem"]
        mp4_src: Path = clip["mp4"]
        json_path: Path = clip["json"]

        self.playing = False
        self.has_video = False
        self.audio.stop()
        self.decoder.close()

        meta = dict(clip["meta"])
        meta["channel"] = clip["channel"]
        meta["generated_title"] = self.title_var.get().strip() or meta.get("generated_title", "")
        meta["hashtags"] = list(self.active_tags)
        json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        backup_mp4 = BACKUP_DIR / mp4_src.name
        shutil.copy2(mp4_src, backup_mp4)

        upload_dest = UPLOAD_DIR / mp4_src.name
        is_trimmed = self.trim_in_sec > 0.1 or (self.duration_sec - self.trim_out_sec) > 0.1

        if is_trimmed and FFMPEG_BIN:
            trim_dur = max(1.0, self.trim_out_sec - self.trim_in_sec)
            tmp_out = UPLOAD_DIR / f"{stem}_trim.part.mp4"
            res = subprocess.run(
                [
                    FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{self.trim_in_sec:.3f}",
                    "-i", str(mp4_src),
                    "-t", f"{trim_dur:.3f}",
                    "-c", "copy",
                    "-avoid_negative_ts", "make_zero",
                    str(tmp_out),
                ],
                check=False,
            )
            if res.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
                tmp_out.replace(upload_dest)
                mp4_src.unlink(missing_ok=True)
            else:
                tmp_out.unlink(missing_ok=True)
                shutil.move(str(mp4_src), str(upload_dest))
        else:
            shutil.move(str(mp4_src), str(upload_dest))

        self.undo_stack.append({
            "action": "approve",
            "stem": stem,
            "mp4_name": mp4_src.name,
            "backup_mp4": backup_mp4,
            "upload_dest": upload_dest,
        })

        self.status_banner_var.set(f"✓ Queued '{mp4_src.name}' for upload")
        self.refresh_clip_list(select_first=False)

    def reject_current_clip(self):
        if not self.current_clip:
            return

        clip = self.current_clip
        stem = clip["stem"]
        self.playing = False
        self.has_video = False
        self.audio.stop()
        self.decoder.close()

        moved_files = []
        for p in (clip["mp4"], clip["json"], clip["ass"]):
            if p.exists():
                dest = TRASH_DIR / p.name
                shutil.move(str(p), str(dest))
                moved_files.append((dest, p))

        self.undo_stack.append({
            "action": "reject",
            "stem": stem,
            "moved_files": moved_files,
        })

        self.status_banner_var.set(f"✕ Moved '{stem}' to .trash (Ctrl+Z to undo)")
        self.refresh_clip_list(select_first=False)

    def undo_last_action(self):
        if not self.undo_stack:
            self.status_banner_var.set("Nothing to undo")
            return

        entry = self.undo_stack.pop()
        stem = entry["stem"]

        if entry["action"] == "reject":
            for trashed_path, orig_path in entry["moved_files"]:
                if trashed_path.exists():
                    shutil.move(str(trashed_path), str(orig_path))
            self.status_banner_var.set(f"↶ Restored rejected clip '{stem}'")
            self.refresh_clip_list(target_stem=stem)

        elif entry["action"] == "approve":
            upload_dest: Path = entry["upload_dest"]
            backup_mp4: Path = entry["backup_mp4"]
            state_file = STATE_DIR / f"{stem}.json"

            if upload_dest.exists():
                upload_dest.unlink(missing_ok=True)
            state_file.unlink(missing_ok=True)

            if backup_mp4.exists():
                shutil.move(str(backup_mp4), str(CLIPS_DIR / entry["mp4_name"]))
            self.status_banner_var.set(f"↶ Pulled '{stem}' back from upload queue")
            self.refresh_clip_list(target_stem=stem)

    # ---------------- LIVE-UPLOADER MONITOR ----------------

    def _poll_uploader_queue(self):
        try:
            queued = sorted(UPLOAD_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
            debug_png = UPLOAD_DIR / "tiktok_debug.png"

            if debug_png.exists():
                self.debug_img_btn.pack(side=tk.RIGHT)
            else:
                self.debug_img_btn.pack_forget()

            if not queued:
                self.uploader_status_lbl.configure(text="Queue empty — idle", fg=TEXT_MUTED)
            else:
                lines = [f"Pending: {len(queued)} video(s)"]
                for idx, vid in enumerate(queued[:3]):
                    st_file = STATE_DIR / f"{vid.stem}.json"
                    st = {}
                    if st_file.exists():
                        try:
                            st = json.loads(st_file.read_text(encoding="utf-8"))
                        except Exception:
                            pass
                    tt = "✓" if st.get("tiktok") else "…"
                    yt = "✓" if st.get("youtube") else "…"
                    ig = "✓" if st.get("instagram") else "…"
                    prefix = "▶" if idx == 0 else "•"
                    lines.append(f"{prefix} {vid.stem[:18]} [TT:{tt} YT:{yt} IG:{ig}]")
                self.uploader_status_lbl.configure(text="\n".join(lines), fg=TEXT_PRIMARY)
        except Exception:
            pass
        finally:
            self.root.after(4000, self._poll_uploader_queue)

    def _open_tiktok_debug(self):
        debug_png = UPLOAD_DIR / "tiktok_debug.png"
        if debug_png.exists():
            os.startfile(str(debug_png))
        else:
            messagebox.showinfo("Debug Image", "No tiktok_debug.png found in data/upload.")


if __name__ == "__main__":
    root = tk.Tk()
    app = ClipReviewerApp(root)
    root.mainloop()