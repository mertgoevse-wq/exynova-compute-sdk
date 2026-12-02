"""Harmonora JSON project + MIDI + SoundFont2 WAV preview exporter (Zero-GPL)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from tools.music.arranger import (
    SEMITONE_NAMES,
    STYLE_PRESETS,
    NoteEvent,
    _build_arrangement_events,
    _export_midi,
    _prompt_rng,
    _slugify,
    infer_style_from_prompt,
    parse_musical_key,
)
from tools.music.midi_smf import DEFAULT_TICKS_PER_QUARTER, MidiFile
from tools.music.sf2_synth import (
    build_minimal_gm_sf2,
    render_midi_file,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _pitch_to_name(pitch: int) -> str:
    pc = int(pitch) % 12
    octave = (int(pitch) // 12) - 1
    return f"{SEMITONE_NAMES[pc]}{octave}"


def _extract_chords_summary(events: Sequence[NoteEvent | dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[float, list[int]] = {}
    for ev in events:
        if isinstance(ev, dict):
            track = str(ev.get("track", "chords"))
            start_b = round(float(ev.get("start_beat", 0.0)), 4)
            pitch = int(ev.get("pitch", 60))
        else:
            track = ev.track
            start_b = round(float(ev.start_beat), 4)
            pitch = int(ev.pitch)
        if track == "chords":
            grouped.setdefault(start_b, []).append(pitch)

    chords: list[dict[str, Any]] = []
    for beat in sorted(grouped.keys()):
        pitches = sorted(set(grouped[beat]))
        chords.append(
            {
                "beat": beat,
                "pitches": pitches,
                "notes": [_pitch_to_name(p) for p in pitches],
            }
        )
    return chords


class HarmonoraBridge:
    """Exports ExyNova harmony/chord/note arrangements to Harmonora JSON + `.mid` + `.sf2` WAV."""

    def __init__(self, sf2_path: str | Path | None = None) -> None:
        self.sf2_path = Path(sf2_path) if sf2_path is not None else None

    def export_project(
        self,
        prompt: str,
        out_dir: str | Path,
        *,
        style: str = "auto",
        bpm: float | None = None,
        key: str | None = None,
        bars: int = 4,
        events: Sequence[NoteEvent | dict[str, Any]] | None = None,
        sf2_path: str | Path | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Export a Harmonora project bundle (`.harmonora.json`, `.mid`, `.sf2`-rendered `.wav`)."""
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        slug = _slugify(title or prompt or "harmonora_project")

        chosen_style = infer_style_from_prompt(prompt or "synthwave", requested_style=style)
        preset = STYLE_PRESETS[chosen_style]
        chosen_bpm = float(bpm if bpm is not None else preset["default_bpm"])
        key_input = key if key is not None else preset["default_key"]
        root_pc, scale_name, key_label = parse_musical_key(key_input)
        proj_title = title or f"ExyNova Harmonora - {slug.replace('_', ' ').title()}"

        if events is None:
            rng = _prompt_rng(prompt, chosen_style, chosen_bpm, key_label, bars)
            arr_events = _build_arrangement_events(
                prompt=prompt,
                style=chosen_style,
                bpm=chosen_bpm,
                root_pc=root_pc,
                scale_name=scale_name,
                bars=bars,
                rng=rng,
            )
            midi_path = _export_midi(
                arr_events,
                bpm=chosen_bpm,
                style=chosen_style,
                title=proj_title,
                out_path=out_root / f"{slug}.mid",
            )
            serialized_notes = [
                {
                    "track": ev.track,
                    "pitch": int(ev.pitch),
                    "note": _pitch_to_name(ev.pitch),
                    "start_beat": round(float(ev.start_beat), 4),
                    "duration_beats": round(float(ev.duration_beats), 4),
                    "velocity": int(ev.velocity),
                    "channel": 9 if ev.drum_type is not None else {"chords": 0, "bass": 1, "arp": 2, "lead": 3}.get(ev.track, 0),
                    "pan": round(float(ev.pan), 3),
                    "drum_type": ev.drum_type,
                }
                for ev in arr_events
            ]
            chords = _extract_chords_summary(arr_events)
        else:
            midi = MidiFile(bpm=chosen_bpm, time_signature=(4, 4), title=proj_title)
            track_map: dict[str, Any] = {}
            serialized_notes = []
            tpqn = DEFAULT_TICKS_PER_QUARTER
            for idx, ev in enumerate(events):
                if isinstance(ev, dict):
                    t_name = str(ev.get("track", "chords"))
                    ch = int(ev.get("channel", 0))
                    prog = int(ev.get("program", 0))
                    pitch = int(ev["pitch"])
                    st_b = float(ev.get("start_beat", 0.0))
                    dur_b = float(ev.get("duration_beats", 0.5))
                    vel = int(ev.get("velocity", 100))
                    pan = float(ev.get("pan", 0.0))
                    drum = ev.get("drum_type")
                else:
                    t_name = ev.track
                    ch = 9 if ev.drum_type is not None else {"chords": 0, "bass": 1, "arp": 2, "lead": 3}.get(ev.track, 0)
                    prog = int(preset["programs"].get(ev.track, 0)) if ev.drum_type is None else 0
                    pitch = int(ev.pitch)
                    st_b = float(ev.start_beat)
                    dur_b = float(ev.duration_beats)
                    vel = int(ev.velocity)
                    pan = float(ev.pan)
                    drum = ev.drum_type

                if t_name not in track_map:
                    track_map[t_name] = midi.add_track(
                        t_name.title(),
                        channel=ch,
                        program=None if ch == 9 else prog,
                    )
                track_map[t_name].add_note(
                    pitch=pitch,
                    start_tick=max(0, int(round(st_b * tpqn))),
                    duration_tick=max(1, int(round(dur_b * tpqn))),
                    velocity=vel,
                )
                serialized_notes.append(
                    {
                        "track": t_name,
                        "pitch": pitch,
                        "note": _pitch_to_name(pitch),
                        "start_beat": round(st_b, 4),
                        "duration_beats": round(dur_b, 4),
                        "velocity": vel,
                        "channel": ch,
                        "pan": round(pan, 3),
                        "drum_type": drum,
                    }
                )
            midi_path = midi.write(out_root / f"{slug}.mid")
            chords = _extract_chords_summary(events)

        resolved_sf2 = Path(sf2_path) if sf2_path is not None else self.sf2_path
        if resolved_sf2 is None:
            resolved_sf2 = build_minimal_gm_sf2(out_root / f"{slug}_gm.sf2")

        wav_path = out_root / f"{slug}_preview.wav"
        render_info = render_midi_file(midi_path, resolved_sf2, wav_path)

        bundle = {
            "schema": "harmonora.project.v1",
            "title": proj_title,
            "prompt": prompt,
            "style": chosen_style,
            "bpm": chosen_bpm,
            "key": key_label,
            "bars": int(bars),
            "chords": chords,
            "notes": serialized_notes,
            "assets": {
                "midi": midi_path.name,
                "wav_preview": wav_path.name,
                "sf2": resolved_sf2.name,
            },
            "audio": {
                "sample_rate": render_info["sample_rate"],
                "bit_depth": render_info["bit_depth"],
                "channels": render_info["channels"],
                "num_frames": render_info["num_frames"],
                "duration_s": render_info["duration_s"],
            },
            "sha256": {
                midi_path.name: _sha256_file(midi_path),
                wav_path.name: _sha256_file(wav_path),
                resolved_sf2.name: _sha256_file(resolved_sf2),
            },
        }
        json_path = out_root / f"{slug}.harmonora.json"
        json_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "project_json_path": json_path,
            "midi_path": midi_path,
            "wav_path": wav_path,
            "sf2_path": resolved_sf2,
            "bundle": bundle,
        }


__all__ = ["HarmonoraBridge"]
