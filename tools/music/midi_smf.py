"""Standard MIDI File (SMF Format 1) binary writer using only Python stdlib."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
from typing import Iterable


DEFAULT_TICKS_PER_QUARTER = 480


def encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI variable-length quantity (VLQ)."""
    if value < 0:
        raise ValueError(f"VLQ value must be non-negative, got {value}")
    if value > 0x0FFFFFFF:
        raise ValueError(f"VLQ value exceeds 28-bit MIDI limit: {value}")

    chunks = [value & 0x7F]
    value >>= 7
    while value > 0:
        chunks.append((value & 0x7F) | 0x80)
        value >>= 7
    chunks.reverse()
    return bytes(chunks)


def decode_vlq(data: bytes, offset: int = 0) -> tuple[int, int]:
    """Decode a MIDI VLQ starting at `offset`, returning `(value, next_offset)`."""
    value = 0
    pos = offset
    for _ in range(4):
        if pos >= len(data):
            raise ValueError("Unexpected end of data while decoding VLQ")
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            return value, pos
    raise ValueError("VLQ exceeded 4 bytes")


def _clamp_midi_7bit(value: int, name: str = "value") -> int:
    if not isinstance(value, int):
        value = int(round(value))
    if value < 0 or value > 127:
        raise ValueError(f"{name} must be in 0..127, got {value}")
    return value


def _clamp_channel(channel: int) -> int:
    if channel < 0 or channel > 15:
        raise ValueError(f"MIDI channel must be in 0..15, got {channel}")
    return channel


@dataclass(frozen=True)
class MidiEvent:
    """Raw timed MIDI event before delta-time encoding."""

    tick: int
    order: int
    payload: bytes


@dataclass
class MidiTrack:
    """A single SMF track containing meta and channel voice events."""

    name: str = "Track"
    channel: int = 0
    program: int | None = None
    _events: list[MidiEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        _clamp_channel(self.channel)
        if self.name:
            self.add_track_name(self.name, tick=0)
        if self.program is not None:
            self.add_program_change(self.program, channel=self.channel, tick=0)

    def add_raw_event(self, tick: int, payload: bytes, order: int = 50) -> None:
        if tick < 0:
            raise ValueError(f"Event tick must be non-negative, got {tick}")
        self._events.append(MidiEvent(tick=int(tick), order=order, payload=payload))

    def add_track_name(self, name: str, tick: int = 0) -> None:
        encoded = name.encode("utf-8", errors="replace")
        payload = b"\xFF\x03" + encode_vlq(len(encoded)) + encoded
        self.add_raw_event(tick, payload, order=0)

    def add_tempo(self, bpm: float, tick: int = 0) -> None:
        if bpm <= 0:
            raise ValueError(f"BPM must be positive, got {bpm}")
        us_per_quarter = max(1, min(0xFFFFFF, int(round(60_000_000.0 / bpm))))
        tempo_bytes = us_per_quarter.to_bytes(3, "big")
        self.add_raw_event(tick, b"\xFF\x51\x03" + tempo_bytes, order=1)

    def add_time_signature(
        self,
        numerator: int = 4,
        denominator: int = 4,
        clocks_per_click: int = 24,
        thirty_seconds_per_quarter: int = 8,
        tick: int = 0,
    ) -> None:
        if numerator < 1 or numerator > 255:
            raise ValueError(f"Invalid time signature numerator: {numerator}")
        if denominator <= 0 or (denominator & (denominator - 1)) != 0:
            raise ValueError(f"Time signature denominator must be power of 2, got {denominator}")
        dd = int(math.log2(denominator))
        payload = bytes(
            [
                0xFF,
                0x58,
                0x04,
                numerator & 0xFF,
                dd & 0xFF,
                clocks_per_click & 0xFF,
                thirty_seconds_per_quarter & 0xFF,
            ]
        )
        self.add_raw_event(tick, payload, order=2)

    def add_program_change(self, program: int, channel: int | None = None, tick: int = 0) -> None:
        ch = _clamp_channel(self.channel if channel is None else channel)
        prog = _clamp_midi_7bit(program, "program")
        self.add_raw_event(tick, bytes([0xC0 | ch, prog]), order=10)

    def add_control_change(
        self,
        controller: int,
        value: int,
        channel: int | None = None,
        tick: int = 0,
    ) -> None:
        ch = _clamp_channel(self.channel if channel is None else channel)
        cc = _clamp_midi_7bit(controller, "controller")
        val = _clamp_midi_7bit(value, "cc_value")
        self.add_raw_event(tick, bytes([0xB0 | ch, cc, val]), order=15)

    def add_note_on(
        self,
        pitch: int,
        velocity: int = 96,
        tick: int = 0,
        channel: int | None = None,
    ) -> None:
        ch = _clamp_channel(self.channel if channel is None else channel)
        note = _clamp_midi_7bit(pitch, "pitch")
        vel = _clamp_midi_7bit(velocity, "velocity")
        self.add_raw_event(tick, bytes([0x90 | ch, note, vel]), order=30)

    def add_note_off(
        self,
        pitch: int,
        velocity: int = 0,
        tick: int = 0,
        channel: int | None = None,
    ) -> None:
        ch = _clamp_channel(self.channel if channel is None else channel)
        note = _clamp_midi_7bit(pitch, "pitch")
        vel = _clamp_midi_7bit(velocity, "velocity")
        # Note Off ordered before Note On at the exact same tick to avoid clipping retriggered notes.
        self.add_raw_event(tick, bytes([0x80 | ch, note, vel]), order=20)

    def add_note(
        self,
        pitch: int,
        start_tick: int,
        duration_tick: int,
        velocity: int = 96,
        channel: int | None = None,
    ) -> None:
        if duration_tick <= 0:
            raise ValueError(f"duration_tick must be positive, got {duration_tick}")
        self.add_note_on(pitch=pitch, velocity=velocity, tick=start_tick, channel=channel)
        self.add_note_off(pitch=pitch, velocity=0, tick=start_tick + duration_tick, channel=channel)

    @property
    def event_count(self) -> int:
        return len(self._events)

    def to_chunk_bytes(self) -> bytes:
        sorted_events = sorted(self._events, key=lambda ev: (ev.tick, ev.order))
        body = bytearray()
        last_tick = 0
        for ev in sorted_events:
            delta = ev.tick - last_tick
            last_tick = ev.tick
            body.extend(encode_vlq(delta))
            body.extend(ev.payload)

        # End of Track meta event: delta=0, FF 2F 00
        body.extend(b"\x00\xFF\x2F\x00")
        return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


class MidiFile:
    """Standard MIDI File (Format 1) multi-track builder and binary writer."""

    def __init__(
        self,
        bpm: float = 120.0,
        ticks_per_quarter: int = DEFAULT_TICKS_PER_QUARTER,
        time_signature: tuple[int, int] = (4, 4),
        title: str = "ExyNova Composition",
    ) -> None:
        if ticks_per_quarter <= 0 or ticks_per_quarter > 0x7FFF:
            raise ValueError(f"ticks_per_quarter must be in 1..32767, got {ticks_per_quarter}")
        self.bpm = float(bpm)
        self.ticks_per_quarter = int(ticks_per_quarter)
        self.time_signature = time_signature
        self.title = title

        # Track 0: SMF Format 1 conductor/meta track.
        self.conductor = MidiTrack(name=title, channel=0, program=None)
        self.conductor.add_time_signature(time_signature[0], time_signature[1], tick=0)
        self.conductor.add_tempo(self.bpm, tick=0)
        self.tracks: list[MidiTrack] = [self.conductor]

    def beats_to_ticks(self, beats: float) -> int:
        return max(0, int(round(beats * self.ticks_per_quarter)))

    def add_track(
        self,
        name: str,
        channel: int = 0,
        program: int | None = None,
    ) -> MidiTrack:
        track = MidiTrack(name=name, channel=channel, program=program)
        self.tracks.append(track)
        return track

    def add_tempo_change(self, bpm: float, beat: float = 0.0) -> None:
        self.conductor.add_tempo(bpm=bpm, tick=self.beats_to_ticks(beat))

    def to_bytes(self) -> bytes:
        header = struct.pack(
            ">4sIHHH",
            b"MThd",
            6,
            1,  # SMF Format 1 (multi-track synchronous)
            len(self.tracks),
            self.ticks_per_quarter,
        )
        chunks = [header]
        for track in self.tracks:
            chunks.append(track.to_chunk_bytes())
        return b"".join(chunks)

    def write(self, out_path: str | Path) -> Path:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_bytes())
        return path


def inspect_smf_bytes(data: bytes) -> dict[str, object]:
    """Parse SMF header and track chunk headers for verification and testing."""
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("Invalid SMF: missing MThd header")
    header_len, smf_format, num_tracks, division = struct.unpack(">IHHH", data[4:14])
    offset = 8 + header_len
    tracks: list[dict[str, object]] = []
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Truncated chunk header in SMF")
        chunk_id = data[offset : offset + 4]
        chunk_len = struct.unpack(">I", data[offset + 4 : offset + 8])[0]
        chunk_end = offset + 8 + chunk_len
        if chunk_end > len(data):
            raise ValueError("Truncated chunk payload in SMF")
        chunk_body = data[offset + 8 : chunk_end]
        if chunk_id == b"MTrk":
            tracks.append(
                {
                    "length": chunk_len,
                    "has_end_of_track": chunk_body.endswith(b"\xFF\x2F\x00"),
                }
            )
        offset = chunk_end
    return {
        "format": smf_format,
        "num_tracks": num_tracks,
        "ticks_per_quarter": division,
        "tracks": tracks,
    }


__all__ = [
    "DEFAULT_TICKS_PER_QUARTER",
    "MidiEvent",
    "MidiFile",
    "MidiTrack",
    "decode_vlq",
    "encode_vlq",
    "inspect_smf_bytes",
]
