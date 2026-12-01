"""Prompt/mood-driven multi-track music composition engine exporting MIDI, 24-bit WAV, SVG, and manifest."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from tools.music.midi_smf import MidiFile
from tools.music.synth_wav import (
    BIT_DEPTH,
    CHANNELS,
    SAMPLE_RATE,
    SynthPatch,
    mix_into_buffer,
    peak_normalize,
    render_drum_hit,
    render_synth_note,
    soft_clip_limiter,
    stereo_chorus,
    tempo_sync_delay,
    write_wav_24bit_stereo,
)


NOTE_TO_SEMITONE = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}

SEMITONE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "pentatonic": (0, 3, 5, 7, 10),
}

# General MIDI drum map pitches (Channel 9)
GM_DRUM_PITCH = {
    "kick": 36,
    "snare": 38,
    "clap": 39,
    "closed_hihat": 42,
    "open_hihat": 46,
}

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "synthwave": {
        "default_bpm": 112.0,
        "default_key": "Am",
        "scale": "minor",
        "progressions": [(0, 5, 2, 6), (0, 3, 6, 2), (0, 5, 3, 4)],
        "chords_patch": SynthPatch("supersaw", 0.22, 0.08, 0.35, 0.72, 0.35, 1650.0, 1100.0, 1.3, 16.0, 0.30),
        "bass_patch": SynthPatch("saw", 0.45, 0.005, 0.14, 0.62, 0.09, 620.0, 1450.0, 2.2, 8.0, 0.56),
        "arp_patch": SynthPatch("square", 0.10, 0.004, 0.14, 0.25, 0.12, 1800.0, 2600.0, 1.8, 10.0, 0.26),
        "lead_patch": SynthPatch("saw", 0.15, 0.015, 0.18, 0.68, 0.22, 2400.0, 2200.0, 1.5, 12.0, 0.34),
        "programs": {"chords": 89, "bass": 38, "arp": 80, "lead": 81},
        "bass_pattern": "eighth_drive",
        "drum_style": "synthwave",
    },
    "ambient": {
        "default_bpm": 78.0,
        "default_key": "D lydian",
        "scale": "lydian",
        "progressions": [(0, 1, 4, 3), (0, 4, 5, 3)],
        "chords_patch": SynthPatch("supersaw", 0.35, 0.32, 0.60, 0.80, 0.65, 1150.0, 650.0, 0.9, 18.0, 0.28),
        "bass_patch": SynthPatch("triangle", 0.55, 0.05, 0.30, 0.80, 0.35, 420.0, 320.0, 0.9, 4.0, 0.46),
        "arp_patch": SynthPatch("sine", 0.05, 0.01, 0.26, 0.20, 0.30, 2600.0, 1200.0, 1.0, 6.0, 0.24),
        "lead_patch": SynthPatch("triangle", 0.20, 0.06, 0.28, 0.72, 0.42, 1950.0, 900.0, 1.1, 8.0, 0.30),
        "programs": {"chords": 91, "bass": 39, "arp": 98, "lead": 88},
        "bass_pattern": "sustained",
        "drum_style": "minimal",
    },
    "lofi": {
        "default_bpm": 84.0,
        "default_key": "F dorian",
        "scale": "dorian",
        "progressions": [(1, 4, 0, 5), (0, 3, 1, 4)],
        "chords_patch": SynthPatch("triangle", 0.18, 0.03, 0.35, 0.62, 0.28, 1250.0, 750.0, 1.0, 12.0, 0.36),
        "bass_patch": SynthPatch("sine", 0.35, 0.01, 0.24, 0.72, 0.18, 520.0, 420.0, 1.1, 4.0, 0.55),
        "arp_patch": SynthPatch("triangle", 0.0, 0.008, 0.18, 0.22, 0.18, 1750.0, 1100.0, 1.2, 6.0, 0.24),
        "lead_patch": SynthPatch("sine", 0.12, 0.025, 0.22, 0.65, 0.28, 2100.0, 900.0, 1.0, 8.0, 0.34),
        "programs": {"chords": 4, "bass": 32, "arp": 11, "lead": 73},
        "bass_pattern": "groove",
        "drum_style": "lofi",
    },
    "techno": {
        "default_bpm": 130.0,
        "default_key": "E phrygian",
        "scale": "phrygian",
        "progressions": [(0, 1, 0, 6), (0, 0, 3, 1)],
        "chords_patch": SynthPatch("saw", 0.25, 0.02, 0.24, 0.55, 0.20, 1400.0, 1900.0, 2.5, 16.0, 0.28),
        "bass_patch": SynthPatch("saw", 0.50, 0.003, 0.11, 0.45, 0.06, 480.0, 2100.0, 3.1, 6.0, 0.56),
        "arp_patch": SynthPatch("square", 0.15, 0.003, 0.10, 0.20, 0.08, 1500.0, 3000.0, 2.8, 8.0, 0.26),
        "lead_patch": SynthPatch("saw", 0.20, 0.008, 0.16, 0.60, 0.15, 2200.0, 2500.0, 2.2, 14.0, 0.32),
        "programs": {"chords": 90, "bass": 38, "arp": 81, "lead": 82},
        "bass_pattern": "rolling_16th",
        "drum_style": "four_on_floor",
    },
    "cinematic": {
        "default_bpm": 102.0,
        "default_key": "Cm",
        "scale": "minor",
        "progressions": [(0, 5, 2, 6), (0, 3, 5, 4)],
        "chords_patch": SynthPatch("supersaw", 0.35, 0.16, 0.45, 0.78, 0.45, 1750.0, 1400.0, 1.2, 18.0, 0.32),
        "bass_patch": SynthPatch("saw", 0.55, 0.015, 0.20, 0.76, 0.20, 550.0, 1200.0, 1.6, 8.0, 0.54),
        "arp_patch": SynthPatch("triangle", 0.15, 0.006, 0.16, 0.30, 0.18, 2200.0, 1800.0, 1.3, 6.0, 0.25),
        "lead_patch": SynthPatch("supersaw", 0.25, 0.04, 0.24, 0.75, 0.30, 2400.0, 1800.0, 1.3, 12.0, 0.34),
        "programs": {"chords": 49, "bass": 39, "arp": 46, "lead": 62},
        "bass_pattern": "eighth_drive",
        "drum_style": "cinematic",
    },
    "chiptune": {
        "default_bpm": 136.0,
        "default_key": "C major",
        "scale": "major",
        "progressions": [(0, 4, 5, 3), (0, 3, 4, 0)],
        "chords_patch": SynthPatch("square", 0.0, 0.003, 0.14, 0.50, 0.08, 3600.0, 1500.0, 1.1, 4.0, 0.24),
        "bass_patch": SynthPatch("triangle", 0.25, 0.003, 0.12, 0.65, 0.06, 1800.0, 900.0, 1.0, 0.0, 0.52),
        "arp_patch": SynthPatch("square", 0.0, 0.002, 0.09, 0.25, 0.05, 4200.0, 1800.0, 1.2, 0.0, 0.25),
        "lead_patch": SynthPatch("square", 0.0, 0.004, 0.14, 0.70, 0.10, 4000.0, 1800.0, 1.2, 0.0, 0.32),
        "programs": {"chords": 80, "bass": 38, "arp": 80, "lead": 80},
        "bass_pattern": "groove",
        "drum_style": "synthwave",
    },
}


@dataclass(frozen=True)
class NoteEvent:
    """Internal musical event shared across MIDI, WAV, and SVG exporters."""

    track: str
    pitch: int
    start_beat: float
    duration_beats: float
    velocity: int
    pan: float = 0.0
    drum_type: str | None = None


def infer_style_from_prompt(prompt: str, requested_style: str = "auto") -> str:
    """Select a musical style preset from explicit request or prompt mood keywords."""
    req = requested_style.lower().strip()
    if req and req != "auto":
        if req in STYLE_PRESETS:
            return req
        # Allow partial match like "cyberpunk" -> "techno"
        if "cyber" in req or "dark" in req:
            return "techno"
        if "chill" in req or "lo-fi" in req:
            return "lofi"
        if "retro" in req or "8bit" in req:
            return "chiptune"

    text = prompt.lower()
    keyword_rules = [
        ("ambient", ("ambient", "dream", "space", "cosmos", "calm", "ethereal", "meditat", "float")),
        ("lofi", ("lofi", "lo-fi", "chill", "rain", "coffee", "study", "warm", "nostalg")),
        ("techno", ("techno", "rave", "club", "acid", "industrial", "cyber", "dark", "pulse", "bassline")),
        ("cinematic", ("cinematic", "epic", "trailer", "hero", "orchestr", "dramatic", "battle")),
        ("chiptune", ("chiptune", "8-bit", "8bit", "arcade", "pixel", "gameboy", "nes")),
        ("synthwave", ("synthwave", "neon", "midnight", "drive", "horizon", "retro", "laser")),
    ]
    for style_name, words in keyword_rules:
        if any(w in text for w in words):
            return style_name
    return "synthwave"


def parse_musical_key(key_str: str) -> tuple[int, str, str]:
    """Parse key string like `'Am'`, `'F# minor'`, `'D lydian'`, `'C'` -> `(root_pc, scale_name, label)`."""
    cleaned = key_str.strip()
    match = re.match(r"^([A-Ga-g][#b]?)\s*(.*)$", cleaned)
    if not match:
        raise ValueError(f"Cannot parse musical key: {key_str!r}")
    root_raw = match.group(1).upper()
    rest = match.group(2).strip().lower()
    if root_raw not in NOTE_TO_SEMITONE:
        raise ValueError(f"Unknown key root note: {root_raw!r}")
    root_pc = NOTE_TO_SEMITONE[root_raw]

    if rest in {"", "maj", "major"}:
        scale_name = "major"
    elif rest in {"m", "min", "minor"}:
        scale_name = "minor"
    elif rest in SCALES:
        scale_name = rest
    else:
        raise ValueError(f"Unsupported scale quality {rest!r} in key {key_str!r}")

    display_root = root_raw[0] + (root_raw[1].lower() if len(root_raw) == 2 and root_raw[1] == "B" else root_raw[1:])
    if scale_name == "minor":
        label = f"{display_root} minor"
    elif scale_name == "major":
        label = f"{display_root} major"
    else:
        label = f"{display_root} {scale_name}"
    return root_pc, scale_name, label


def _scale_pitch(root_pc: int, scale: tuple[int, ...], degree: int, octave: int) -> int:
    deg_len = len(scale)
    oct_shift, idx = divmod(degree, deg_len)
    return 12 * (octave + 1 + oct_shift) + root_pc + scale[idx]


def _prompt_rng(prompt: str, style: str, bpm: float, key_label: str, bars: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{prompt}|{style}|{bpm:.2f}|{key_label}|{bars}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed)


def _build_arrangement_events(
    prompt: str,
    style: str,
    bpm: float,
    root_pc: int,
    scale_name: str,
    bars: int,
    rng: np.random.Generator,
) -> list[NoteEvent]:
    preset = STYLE_PRESETS[style]
    scale = SCALES[scale_name]
    prog_choices = preset["progressions"]
    progression = prog_choices[int(rng.integers(0, len(prog_choices)))]

    events: list[NoteEvent] = []
    # 2-bar lead motif template so melody has memorable structure.
    motif_steps = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    motif_degrees: list[int | None] = []
    cur_deg = int(rng.choice([0, 2, 4]))
    for step_idx in range(len(motif_steps) * 2):
        # Leave tasteful breathing room on ~30% of subdivisions.
        if step_idx > 0 and rng.random() < (0.45 if style == "ambient" else 0.28):
            motif_degrees.append(None)
            continue
        jump = int(rng.choice([-2, -1, -1, 0, 1, 1, 2]))
        cur_deg = max(-2, min(9, cur_deg + jump))
        motif_degrees.append(cur_deg)
    # Resolve end of 2-bar phrase onto chord-friendly degree.
    motif_degrees[-1] = int(rng.choice([0, 2, 4]))

    for bar in range(bars):
        bar_beat = float(bar * 4)
        degree = progression[bar % len(progression)]
        use_seventh = style in {"lofi", "ambient", "cinematic"}

        # 1. Chords / Pad (spread smoothly in octave 3-4)
        chord_tones = [
            _scale_pitch(root_pc, scale, degree, 3),
            _scale_pitch(root_pc, scale, degree + 2, 3),
            _scale_pitch(root_pc, scale, degree + 4, 3),
        ]
        if use_seventh:
            chord_tones.append(_scale_pitch(root_pc, scale, degree + 6, 3))
        # Keep voicings compact around C4 (60).
        voiced = [p + 12 if p < 53 else (p - 12 if p > 76 else p) for p in chord_tones]

        if style == "lofi":
            # Two gentle chord hits per bar.
            for sub_start, sub_dur in ((0.0, 1.85), (2.0, 1.85)):
                for idx, pitch in enumerate(voiced):
                    events.append(
                        NoteEvent("chords", pitch, bar_beat + sub_start, sub_dur, 72 - idx * 3, pan=-0.18 + idx * 0.12)
                    )
        else:
            for idx, pitch in enumerate(voiced):
                events.append(
                    NoteEvent("chords", pitch, bar_beat, 3.85, 76 - idx * 3, pan=-0.2 + idx * 0.13)
                )

        # 2. Bassline (octave 1-2, MIDI ~28..48)
        bass_root = _scale_pitch(root_pc, scale, degree, 1)
        if bass_root < 28:
            bass_root += 12
        bass_fifth = bass_root + 7
        bass_oct = bass_root + 12
        bass_pattern = preset["bass_pattern"]

        if bass_pattern == "sustained":
            events.append(NoteEvent("bass", bass_root, bar_beat, 3.9, 92, pan=0.0))
        elif bass_pattern == "eighth_drive":
            for i in range(8):
                p = bass_oct if i in (3, 7) else (bass_fifth if i == 5 else bass_root)
                vel = 100 if i % 2 == 0 else 84
                events.append(NoteEvent("bass", p, bar_beat + i * 0.5, 0.42, vel, pan=0.0))
        elif bass_pattern == "rolling_16th":
            for i in range(16):
                if i % 4 == 0:
                    continue  # Leave pocket for kick punch
                p = bass_oct if i % 4 == 2 else bass_root
                events.append(NoteEvent("bass", p, bar_beat + i * 0.25, 0.20, 96 if i % 2 == 0 else 78, pan=0.0))
        else:  # groove
            groove_hits = [
                (0.0, 0.85, bass_root, 98),
                (1.5, 0.45, bass_root, 86),
                (2.0, 0.85, bass_fifth, 92),
                (3.25, 0.55, bass_oct if bar % 2 == 1 else bass_root, 88),
            ]
            for off, dur, p, vel in groove_hits:
                events.append(NoteEvent("bass", p, bar_beat + off, dur, vel, pan=0.0))

        # 3. Arpeggio (16th notes or 8th notes for ambient/lofi)
        arp_pool = [
            _scale_pitch(root_pc, scale, degree, 4),
            _scale_pitch(root_pc, scale, degree + 2, 4),
            _scale_pitch(root_pc, scale, degree + 4, 4),
            _scale_pitch(root_pc, scale, degree + 7, 4),
        ]
        arp_step = 0.5 if style in {"ambient", "lofi"} else 0.25
        num_arp = int(round(4.0 / arp_step))
        arp_order = [0, 1, 2, 3, 2, 1, 2, 3]
        for s in range(num_arp):
            # Subtle rhythmic variation in bar 4/8
            if style == "ambient" and s % 2 == 1 and rng.random() < 0.35:
                continue
            p = arp_pool[arp_order[s % len(arp_order)]]
            vel = 78 if s % 4 == 0 else 64
            pan = -0.32 if s % 2 == 0 else 0.32
            events.append(NoteEvent("arp", p, bar_beat + s * arp_step, arp_step * 0.82, vel, pan=pan))

        # 4. Lead Melody (2-bar motif + subtle variation on even/odd phrases)
        phrase_half = bar % 2
        for idx_step, step_off in enumerate(motif_steps):
            deg_val = motif_degrees[phrase_half * len(motif_steps) + idx_step]
            if deg_val is None:
                continue
            # Slight melodic answer on second half of 4-bar phrase
            var_shift = 1 if (bar % 4 == 3 and idx_step >= 5) else 0
            lead_pitch = _scale_pitch(root_pc, scale, degree + deg_val + var_shift, 4)
            # Keep lead comfortably above chords (MIDI 64..86).
            while lead_pitch < 64:
                lead_pitch += 12
            while lead_pitch > 86:
                lead_pitch -= 12
            dur = 0.75 if (idx_step + 1 < len(motif_steps) and motif_degrees[phrase_half * len(motif_steps) + idx_step + 1] is None) else 0.42
            vel = 98 if step_off in (0.0, 2.0) else 84
            events.append(NoteEvent("lead", lead_pitch, bar_beat + step_off, dur, vel, pan=0.08))

        # 5. Drums
        drum_style = preset["drum_style"]
        is_fill_bar = (bar % 4 == 3)
        if drum_style == "minimal":
            events.append(NoteEvent("drums", GM_DRUM_PITCH["kick"], bar_beat + 0.0, 0.25, 86, drum_type="kick"))
            events.append(NoteEvent("drums", GM_DRUM_PITCH["kick"], bar_beat + 2.5, 0.25, 72, drum_type="kick"))
            events.append(NoteEvent("drums", GM_DRUM_PITCH["closed_hihat"], bar_beat + 1.0, 0.15, 58, drum_type="closed_hihat"))
            events.append(NoteEvent("drums", GM_DRUM_PITCH["closed_hihat"], bar_beat + 3.0, 0.15, 62, drum_type="closed_hihat"))
        elif drum_style == "four_on_floor":
            for beat in range(4):
                events.append(NoteEvent("drums", GM_DRUM_PITCH["kick"], bar_beat + beat, 0.25, 114, drum_type="kick"))
                events.append(NoteEvent("drums", GM_DRUM_PITCH["open_hihat"], bar_beat + beat + 0.5, 0.22, 82, drum_type="open_hihat"))
            for sub in range(16):
                if sub % 4 != 2:
                    events.append(NoteEvent("drums", GM_DRUM_PITCH["closed_hihat"], bar_beat + sub * 0.25, 0.12, 62 if sub % 2 else 74, drum_type="closed_hihat"))
            events.append(NoteEvent("drums", GM_DRUM_PITCH["clap"], bar_beat + 1.0, 0.25, 96, drum_type="clap"))
            events.append(NoteEvent("drums", GM_DRUM_PITCH["clap"], bar_beat + 3.0, 0.25, 98, drum_type="clap"))
        elif drum_style == "lofi":
            for off, vel in ((0.0, 102), (1.75, 78), (2.5, 92)):
                events.append(NoteEvent("drums", GM_DRUM_PITCH["kick"], bar_beat + off, 0.25, vel, drum_type="kick"))
            for off in (1.0, 3.0):
                events.append(NoteEvent("drums", GM_DRUM_PITCH["snare"], bar_beat + off, 0.25, 92, drum_type="snare"))
            for sub in range(8):
                swing = 0.04 if (sub % 2 == 1) else 0.0
                events.append(NoteEvent("drums", GM_DRUM_PITCH["closed_hihat"], bar_beat + sub * 0.5 + swing, 0.15, 68 if sub % 2 == 0 else 52, drum_type="closed_hihat"))
        else:  # synthwave / cinematic
            for beat in range(4):
                events.append(NoteEvent("drums", GM_DRUM_PITCH["kick"], bar_beat + beat, 0.25, 110, drum_type="kick"))
            for off in (1.0, 3.0):
                events.append(NoteEvent("drums", GM_DRUM_PITCH["snare"], bar_beat + off, 0.25, 104, drum_type="snare"))
                events.append(NoteEvent("drums", GM_DRUM_PITCH["clap"], bar_beat + off, 0.25, 78, drum_type="clap"))
            for sub in range(8):
                dtype = "open_hihat" if (sub == 7 and bar % 2 == 1) else "closed_hihat"
                events.append(NoteEvent("drums", GM_DRUM_PITCH[dtype], bar_beat + sub * 0.5, 0.18, 76 if sub % 2 == 0 else 58, drum_type=dtype))

        if is_fill_bar:
            for fill_off in (3.25, 3.5, 3.75):
                events.append(NoteEvent("drums", GM_DRUM_PITCH["snare"], bar_beat + fill_off, 0.18, 86, drum_type="snare"))

    return events


def _export_midi(
    events: list[NoteEvent],
    bpm: float,
    style: str,
    title: str,
    out_path: Path,
) -> Path:
    preset = STYLE_PRESETS[style]
    programs = preset["programs"]
    midi = MidiFile(bpm=bpm, time_signature=(4, 4), title=title)
    track_defs = [
        ("Chords", "chords", 0, programs["chords"]),
        ("Bass", "bass", 1, programs["bass"]),
        ("Arpeggio", "arp", 2, programs["arp"]),
        ("Lead", "lead", 3, programs["lead"]),
        ("Drums", "drums", 9, None),
    ]
    tracks = {
        key: midi.add_track(name=label, channel=ch, program=prog)
        for label, key, ch, prog in track_defs
    }

    for ev in events:
        tr = tracks[ev.track]
        start_tick = midi.beats_to_ticks(ev.start_beat)
        dur_tick = max(1, midi.beats_to_ticks(ev.duration_beats))
        tr.add_note(
            pitch=ev.pitch,
            start_tick=start_tick,
            duration_tick=dur_tick,
            velocity=ev.velocity,
        )

    return midi.write(out_path)


def _render_stems_and_mix(
    events: list[NoteEvent],
    bpm: float,
    style: str,
    bars: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    preset = STYLE_PRESETS[style]
    sec_per_beat = 60.0 / float(bpm)
    total_beats = float(bars * 4)
    duration_s = total_beats * sec_per_beat
    num_frames = int(round(duration_s * SAMPLE_RATE))

    stem_names = ("chords", "bass", "arp", "lead", "drums")
    stems: dict[str, np.ndarray] = {
        name: np.zeros((num_frames, CHANNELS), dtype=np.float64) for name in stem_names
    }

    drum_cache: dict[str, np.ndarray] = {}
    for ev in events:
        start_samp = int(round(ev.start_beat * sec_per_beat * SAMPLE_RATE))
        if ev.track == "drums":
            dtype = ev.drum_type or "kick"
            if dtype not in drum_cache:
                drum_cache[dtype] = render_drum_hit(dtype, velocity=1.0, sample_rate=SAMPLE_RATE, rng=rng)
            clip = drum_cache[dtype] * (ev.velocity / 127.0)
            mix_into_buffer(stems["drums"], clip, start_samp)
        else:
            patch = preset[f"{ev.track}_patch"]
            dur_s = ev.duration_beats * sec_per_beat
            clip = render_synth_note(
                midi_note=ev.pitch,
                duration_s=dur_s,
                velocity=ev.velocity / 127.0,
                patch=patch,
                pan=ev.pan,
                sample_rate=SAMPLE_RATE,
                rng=rng,
            )
            mix_into_buffer(stems[ev.track], clip, start_samp)

    # Apply musical bus FX per stem.
    stems["chords"] = stereo_chorus(stems["chords"], sample_rate=SAMPLE_RATE, rate_hz=0.38, depth_ms=3.6, mix=0.40)
    stems["arp"] = tempo_sync_delay(stems["arp"], bpm=bpm, sample_rate=SAMPLE_RATE, subdivision=0.75, feedback=0.34, mix=0.28)
    stems["lead"] = stereo_chorus(stems["lead"], sample_rate=SAMPLE_RATE, rate_hz=0.55, depth_ms=2.2, mix=0.22)
    stems["lead"] = tempo_sync_delay(stems["lead"], bpm=bpm, sample_rate=SAMPLE_RATE, subdivision=0.75, feedback=0.28, mix=0.22)

    mix = np.zeros((num_frames, CHANNELS), dtype=np.float64)
    for stem_buf in stems.values():
        mix += stem_buf

    mix = soft_clip_limiter(mix, drive=1.18, ceiling=0.96)
    mix = peak_normalize(mix, target_db=-1.0)

    # Short 12ms fade-out at tail to guarantee click-free loop/ending.
    fade_n = min(num_frames, int(0.012 * SAMPLE_RATE))
    if fade_n > 1:
        fade = np.linspace(1.0, 0.0, fade_n, dtype=np.float64)[:, None]
        mix[-fade_n:] *= fade

    exact_duration_s = float(num_frames) / float(SAMPLE_RATE)
    return mix, stems, exact_duration_s


def _render_svg_visualization(
    events: list[NoteEvent],
    audio: np.ndarray,
    title: str,
    prompt: str,
    style: str,
    key_label: str,
    bpm: float,
    bars: int,
    duration_s: float,
    out_path: Path,
) -> Path:
    width = 1200
    height = 700
    pad_x = 76
    roll_top = 86
    roll_h = 370
    roll_w = width - pad_x - 36
    wave_top = 500
    wave_h = 138
    total_beats = float(bars * 4)

    track_colors = {
        "chords": ("#38bdf8", "Chords"),
        "bass": ("#a855f7", "Bass"),
        "arp": ("#22d3ee", "Arp"),
        "lead": ("#f472b6", "Lead"),
        "drums": ("#fb923c", "Drums"),
    }

    pitches = [ev.pitch for ev in events if ev.track != "drums"] or [48, 72]
    min_pitch = max(24, min(pitches) - 4)
    max_pitch = min(96, max(pitches) + 4)
    pitch_span = max(12, max_pitch - min_pitch + 1)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<defs>',
        '  <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#0b1020"/>',
        '    <stop offset="100%" stop-color="#111827"/>',
        '  </linearGradient>',
        '  <linearGradient id="waveGrad" x1="0" y1="0" x2="1" y2="0">',
        '    <stop offset="0%" stop-color="#38bdf8"/>',
        '    <stop offset="50%" stop-color="#818cf8"/>',
        '    <stop offset="100%" stop-color="#f472b6"/>',
        '  </linearGradient>',
        '</defs>',
        f'<rect width="{width}" height="{height}" fill="url(#bgGrad)"/>',
        # Header
        f'<text x="36" y="38" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700">{html.escape(title)}</text>',
        f'<text x="36" y="60" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="13">{html.escape(prompt[:92])}  •  Style: {html.escape(style)}  •  Key: {html.escape(key_label)}  •  {bpm:.1f} BPM  •  {bars} Bars ({duration_s:.2f}s)</text>',
    ]

    # Legend in top-right
    lx = 760
    for key_name in ("chords", "bass", "arp", "lead", "drums"):
        color, label = track_colors[key_name]
        lines.append(f'<rect x="{lx}" y="24" width="12" height="12" rx="3" fill="{color}"/>')
        lines.append(f'<text x="{lx + 17}" y="34" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="12">{label}</text>')
        lx += 82

    # Piano roll panel background
    lines.append(f'<rect x="{pad_x}" y="{roll_top}" width="{roll_w}" height="{roll_h}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')

    # Horizontal octave guides & pitch labels
    for p in range(min_pitch, max_pitch + 1):
        if p % 12 == 0:
            y = roll_top + roll_h - ((p - min_pitch) / pitch_span) * roll_h
            oct_num = (p // 12) - 1
            lines.append(f'<line x1="{pad_x}" y1="{y:.1f}" x2="{pad_x + roll_w}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
            lines.append(f'<text x="{pad_x - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="11">C{oct_num}</text>')

    # Vertical bar grid lines
    for bar in range(bars + 1):
        x = pad_x + (bar * 4.0 / total_beats) * roll_w
        lines.append(f'<line x1="{x:.1f}" y1="{roll_top}" x2="{x:.1f}" y2="{roll_top + roll_h}" stroke="#1e293b" stroke-width="1.2"/>')
        if bar < bars:
            lines.append(f'<text x="{x + 6:.1f}" y="{roll_top + 16}" fill="#64748b" font-family="Consolas, monospace" font-size="11">Bar {bar + 1}</text>')

    # Drum lane divider at bottom of piano roll
    drum_lane_top = roll_top + roll_h - 46
    lines.append(f'<line x1="{pad_x}" y1="{drum_lane_top}" x2="{pad_x + roll_w}" y2="{drum_lane_top}" stroke="#334155" stroke-dasharray="4 4" stroke-width="1"/>')
    lines.append(f'<text x="{pad_x - 10}" y="{drum_lane_top + 26}" text-anchor="end" fill="#fb923c" font-family="Consolas, monospace" font-size="11">DRUM</text>')

    note_h = max(4.0, min(11.0, (roll_h - 52) / pitch_span))
    drum_lane_offsets = {"kick": 34, "snare": 24, "clap": 18, "closed_hihat": 10, "open_hihat": 6}

    for ev in events:
        x = pad_x + (ev.start_beat / total_beats) * roll_w
        color, _ = track_colors[ev.track]
        opacity = 0.45 + 0.55 * (ev.velocity / 127.0)
        if ev.track == "drums":
            dy = drum_lane_top + drum_lane_offsets.get(ev.drum_type or "kick", 20)
            w = max(4.0, (0.14 / total_beats) * roll_w)
            lines.append(f'<rect x="{x:.1f}" y="{dy:.1f}" width="{w:.1f}" height="6" rx="2" fill="{color}" fill-opacity="{opacity:.2f}"/>')
        else:
            y = roll_top + (roll_h - 50) - ((ev.pitch - min_pitch) / pitch_span) * (roll_h - 56)
            w = max(4.0, (ev.duration_beats / total_beats) * roll_w)
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{note_h:.1f}" rx="2.5" fill="{color}" fill-opacity="{opacity:.2f}"/>')

    # Waveform panel
    lines.append(f'<text x="{pad_x}" y="{wave_top - 12}" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600">Stereo Mixdown Waveform (24-bit / 44.1 kHz)</text>')
    lines.append(f'<rect x="{pad_x}" y="{wave_top}" width="{roll_w}" height="{wave_h}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>')
    mid_y = wave_top + wave_h / 2.0
    lines.append(f'<line x1="{pad_x}" y1="{mid_y:.1f}" x2="{pad_x + roll_w}" y2="{mid_y:.1f}" stroke="#1e293b" stroke-width="1"/>')

    mono = np.mean(audio, axis=1) if audio.size else np.zeros(1, dtype=np.float64)
    bins = 360
    chunk = max(1, len(mono) // bins)
    usable = (len(mono) // chunk) * chunk
    if usable > 0:
        reshaped = mono[:usable].reshape(-1, chunk)
        maxs = np.max(reshaped, axis=1)
        mins = np.min(reshaped, axis=1)
    else:
        maxs = np.zeros(bins)
        mins = np.zeros(bins)

    amp_scale = (wave_h * 0.44)
    top_pts: list[str] = []
    bot_pts: list[str] = []
    n_pts = len(maxs)
    for i in range(n_pts):
        px = pad_x + (i / max(1, n_pts - 1)) * roll_w
        py_top = mid_y - float(maxs[i]) * amp_scale
        py_bot = mid_y - float(mins[i]) * amp_scale
        top_pts.append(f"{px:.1f},{py_top:.1f}")
        bot_pts.append(f"{px:.1f},{py_bot:.1f}")

    poly_points = " ".join(top_pts + list(reversed(bot_pts)))
    lines.append(f'<polygon points="{poly_points}" fill="url(#waveGrad)" fill-opacity="0.78" stroke="#38bdf8" stroke-width="0.8"/>')
    lines.append(f'<text x="{pad_x}" y="{height - 22}" fill="#64748b" font-family="Consolas, monospace" font-size="11">Generated by ExyNova Music Engine (Pure Python + NumPy, Zero-GPL)</text>')
    lines.append("</svg>")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (slug[:max_len].strip("_")) or "exynova_track"


def compose_track(
    prompt: str,
    style: str = "auto",
    bpm: float | None = None,
    key: str | None = None,
    bars: int = 8,
    out_dir: str | Path = "output/music",
    stems: bool = False,
) -> dict[str, Any]:
    """Compose a multi-track piece from a prompt/mood and export `.mid`, `.wav`, `.svg`, and `manifest.json`."""
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if bars < 1 or bars > 64:
        raise ValueError(f"bars must be in 1..64, got {bars}")

    chosen_style = infer_style_from_prompt(prompt, requested_style=style)
    preset = STYLE_PRESETS[chosen_style]
    chosen_bpm = float(bpm if bpm is not None else preset["default_bpm"])
    if chosen_bpm < 40.0 or chosen_bpm > 240.0:
        raise ValueError(f"bpm must be in 40..240, got {chosen_bpm}")

    key_input = key if key is not None else preset["default_key"]
    root_pc, scale_name, key_label = parse_musical_key(key_input)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    slug = _slugify(prompt)
    title = f"ExyNova - {slug.replace('_', ' ').title()}"

    rng = _prompt_rng(prompt, chosen_style, chosen_bpm, key_label, bars)
    events = _build_arrangement_events(
        prompt=prompt,
        style=chosen_style,
        bpm=chosen_bpm,
        root_pc=root_pc,
        scale_name=scale_name,
        bars=bars,
        rng=rng,
    )

    midi_path = _export_midi(events, bpm=chosen_bpm, style=chosen_style, title=title, out_path=out_path / f"{slug}.mid")
    mix, stem_buffers, duration_s = _render_stems_and_mix(
        events=events,
        bpm=chosen_bpm,
        style=chosen_style,
        bars=bars,
        rng=rng,
    )
    wav_path = write_wav_24bit_stereo(out_path / f"{slug}.wav", mix, sample_rate=SAMPLE_RATE)
    svg_path = _render_svg_visualization(
        events=events,
        audio=mix,
        title=title,
        prompt=prompt,
        style=chosen_style,
        key_label=key_label,
        bpm=chosen_bpm,
        bars=bars,
        duration_s=duration_s,
        out_path=out_path / f"{slug}.svg",
    )

    stem_paths: dict[str, Path] = {}
    if stems:
        stems_dir = out_path / "stems"
        for stem_name, buf in stem_buffers.items():
            norm_stem = peak_normalize(soft_clip_limiter(buf, drive=1.05), target_db=-3.0)
            stem_paths[stem_name] = write_wav_24bit_stereo(
                stems_dir / f"{slug}_{stem_name}.wav",
                norm_stem,
                sample_rate=SAMPLE_RATE,
            )

    sha256_map = {
        midi_path.name: _sha256_file(midi_path),
        wav_path.name: _sha256_file(wav_path),
        svg_path.name: _sha256_file(svg_path),
    }
    for stem_name, sp in stem_paths.items():
        sha256_map[f"stems/{sp.name}"] = _sha256_file(sp)

    manifest = {
        "prompt": prompt,
        "style": chosen_style,
        "bpm": chosen_bpm,
        "key": key_label,
        "bars": int(bars),
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "bit_depth": BIT_DEPTH,
        "num_frames": int(mix.shape[0]),
        "duration_s": round(duration_s, 6),
        "track_count": 5,
        "note_count": len(events),
        "files": {
            "midi": midi_path.name,
            "wav": wav_path.name,
            "svg": svg_path.name,
            "stems": {k: f"stems/{v.name}" for k, v in stem_paths.items()},
        },
        "sha256": sha256_map,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "midi_path": midi_path,
        "wav_path": wav_path,
        "svg_path": svg_path,
        "manifest_path": manifest_path,
        "stems": stem_paths,
        "manifest": manifest,
    }


__all__ = [
    "NoteEvent",
    "STYLE_PRESETS",
    "compose_track",
    "infer_style_from_prompt",
    "parse_musical_key",
]
