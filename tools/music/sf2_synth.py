"""Pure-Python + NumPy Zero-GPL SoundFont2 (.sf2 RIFF sfbk) parser, builder, and wavetable synth."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import struct
from typing import Any, Iterable, Sequence

import numpy as np

from tools.music.midi_smf import decode_vlq
from tools.music.synth_wav import (
    BIT_DEPTH,
    CHANNELS,
    SAMPLE_RATE,
    adsr_envelope,
    pan_mono_to_stereo,
    peak_normalize,
    soft_clip_limiter,
    write_wav_24bit_stereo,
)

# SoundFont 2.01 generator opcodes (subset needed for pitch, looping, pan, ADSR, ranges)
GEN_PAN = 17
GEN_DELAY_VOL_ENV = 33
GEN_ATTACK_VOL_ENV = 34
GEN_HOLD_VOL_ENV = 35
GEN_DECAY_VOL_ENV = 36
GEN_SUSTAIN_VOL_ENV = 37
GEN_RELEASE_VOL_ENV = 38
GEN_INSTRUMENT = 41
GEN_KEY_RANGE = 43
GEN_VEL_RANGE = 44
GEN_COARSE_TUNE = 51
GEN_FINE_TUNE = 52
GEN_SAMPLE_ID = 53
GEN_SAMPLE_MODES = 54
GEN_OVERRIDING_ROOT_KEY = 58
GEN_END_OPER = 60


def _u16_to_s16(val: int) -> int:
    val &= 0xFFFF
    return val - 0x10000 if val >= 0x8000 else val


def _timecents_to_seconds(tc: int) -> float:
    return float(2.0 ** (float(tc) / 1200.0))


def _seconds_to_timecents(sec: float) -> int:
    s = max(0.0005, float(sec))
    return max(-32768, min(32767, int(round(1200.0 * math.log2(s)))))


def _centibels_to_gain(cb: int) -> float:
    # SoundFont 2 sustainVolEnv: 0 cB = full sustain (1.0), 1000 cB = -100 dB (~0.0)
    clamped = max(0, min(1440, int(cb)))
    if clamped >= 1000:
        return 0.0
    return float(10.0 ** (-clamped / 200.0))


def _gain_to_centibels(gain: float) -> int:
    g = max(1e-5, min(1.0, float(gain)))
    if g <= 1e-4:
        return 1000
    return max(0, min(1000, int(round(-200.0 * math.log10(g)))))


def _pack_chunk(fourcc: bytes, payload: bytes) -> bytes:
    if len(fourcc) != 4:
        raise ValueError(f"RIFF chunk FourCC must be 4 bytes, got {fourcc!r}")
    pad = b"\x00" if (len(payload) & 1) else b""
    return fourcc + struct.pack("<I", len(payload)) + payload + pad


def _pack_list(list_type: bytes, subchunks: bytes) -> bytes:
    return _pack_chunk(b"LIST", list_type + subchunks)


def _pack_zstr_even(text: str) -> bytes:
    raw = text.encode("ascii", errors="replace") + b"\x00"
    if len(raw) & 1:
        raw += b"\x00"
    return raw


def _pack_fixed_name(text: str, size: int = 20) -> bytes:
    raw = text.encode("ascii", errors="replace")[: size - 1]
    return raw.ljust(size, b"\x00")


def _decode_fixed_name(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip()


@dataclass(frozen=True)
class Sf2SampleHeader:
    name: str
    start: int
    end: int
    start_loop: int
    end_loop: int
    sample_rate: int
    original_pitch: int
    correction: int
    sample_link: int
    sample_type: int


@dataclass(frozen=True)
class Sf2Zone:
    key_low: int = 0
    key_high: int = 127
    vel_low: int = 0
    vel_high: int = 127
    generators: dict[int, int] = field(default_factory=dict)

    @property
    def sample_id(self) -> int | None:
        return self.generators.get(GEN_SAMPLE_ID)

    @property
    def instrument_id(self) -> int | None:
        return self.generators.get(GEN_INSTRUMENT)

    @property
    def sample_modes(self) -> int:
        return int(self.generators.get(GEN_SAMPLE_MODES, 0))

    @property
    def overriding_root_key(self) -> int | None:
        val = self.generators.get(GEN_OVERRIDING_ROOT_KEY)
        if val is None:
            return None
        sval = _u16_to_s16(val)
        return sval if 0 <= sval <= 127 else None

    @property
    def coarse_tune(self) -> int:
        return _u16_to_s16(self.generators.get(GEN_COARSE_TUNE, 0))

    @property
    def fine_tune(self) -> int:
        return _u16_to_s16(self.generators.get(GEN_FINE_TUNE, 0))

    @property
    def pan(self) -> float:
        # Generator 17 is in tenths of a percent (-500..+500) -> [-1.0, 1.0]
        raw = _u16_to_s16(self.generators.get(GEN_PAN, 0))
        return max(-1.0, min(1.0, raw / 500.0))

    @property
    def attack_s(self) -> float:
        tc = _u16_to_s16(self.generators.get(GEN_ATTACK_VOL_ENV, -12000))
        return max(0.001, _timecents_to_seconds(tc))

    @property
    def decay_s(self) -> float:
        tc = _u16_to_s16(self.generators.get(GEN_DECAY_VOL_ENV, -12000))
        return max(0.001, _timecents_to_seconds(tc))

    @property
    def sustain_level(self) -> float:
        cb = _u16_to_s16(self.generators.get(GEN_SUSTAIN_VOL_ENV, 0))
        return _centibels_to_gain(cb)

    @property
    def release_s(self) -> float:
        tc = _u16_to_s16(self.generators.get(GEN_RELEASE_VOL_ENV, -12000))
        return max(0.002, _timecents_to_seconds(tc))


@dataclass(frozen=True)
class Sf2Instrument:
    name: str
    zones: tuple[Sf2Zone, ...]


@dataclass(frozen=True)
class Sf2Preset:
    name: str
    preset: int
    bank: int
    library: int
    genre: int
    morphology: int
    zones: tuple[Sf2Zone, ...]


@dataclass
class SoundFont2:
    """In-memory representation of a parsed SoundFont 2 (`sfbk`) bank."""

    info: dict[str, Any]
    samples_pcm16: np.ndarray
    sample_headers: tuple[Sf2SampleHeader, ...]
    instruments: tuple[Sf2Instrument, ...]
    presets: tuple[Sf2Preset, ...]

    def find_preset(self, bank: int = 0, program: int = 0) -> Sf2Preset:
        for p in self.presets:
            if p.bank == bank and p.preset == program:
                return p
        for p in self.presets:
            if p.bank == bank:
                return p
        if not self.presets:
            raise ValueError("SoundFont2 contains no presets")
        return self.presets[0]


@dataclass(frozen=True)
class Sf2NoteEvent:
    """Note event targeting the SoundFont2 wavetable synthesizer."""

    pitch: int
    start_s: float
    duration_s: float
    velocity: int = 100
    channel: int = 0
    program: int = 0
    bank: int = 0
    pan: float | None = None


def _iter_riff_chunks(data: bytes, start: int, end: int) -> Iterable[tuple[bytes, bytes]]:
    pos = start
    while pos + 8 <= end:
        fourcc = data[pos : pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        payload_start = pos + 8
        payload_end = payload_start + size
        if payload_end > end:
            raise ValueError(f"RIFF chunk {fourcc!r} truncated: {payload_end} > {end}")
        yield fourcc, data[payload_start:payload_end]
        pos = payload_end + (size & 1)


def _decode_zones(
    bag_start: int,
    bag_end: int,
    bags: list[tuple[int, int]],
    gens: list[tuple[int, int]],
    link_opcode: int,
) -> tuple[Sf2Zone, ...]:
    zones: list[Sf2Zone] = []
    global_gens: dict[int, int] = {}
    for b_idx in range(bag_start, bag_end):
        gen_start = bags[b_idx][0]
        gen_end = bags[b_idx + 1][0]
        z_gens = dict(global_gens)
        key_lo, key_hi = 0, 127
        vel_lo, vel_hi = 0, 127
        local_gens: dict[int, int] = {}
        for g_idx in range(gen_start, gen_end):
            oper, amt_u16 = gens[g_idx]
            if oper == GEN_KEY_RANGE:
                key_lo = amt_u16 & 0xFF
                key_hi = (amt_u16 >> 8) & 0xFF
            elif oper == GEN_VEL_RANGE:
                vel_lo = amt_u16 & 0xFF
                vel_hi = (amt_u16 >> 8) & 0xFF
            else:
                local_gens[oper] = amt_u16
        z_gens.update(local_gens)
        if b_idx == bag_start and link_opcode not in local_gens:
            global_gens.update(local_gens)
            continue
        if link_opcode in z_gens:
            zones.append(
                Sf2Zone(
                    key_low=key_lo,
                    key_high=key_hi,
                    vel_low=vel_lo,
                    vel_high=vel_hi,
                    generators=z_gens,
                )
            )
    return tuple(zones)


def parse_sf2(path: str | Path) -> SoundFont2:
    """Parse a SoundFont2 (`.sf2` RIFF `sfbk`) binary file into structured tables + PCM16 samples."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"sfbk":
        raise ValueError(f"Not a valid SoundFont2 RIFF sfbk file: {path}")

    riff_size = struct.unpack_from("<I", raw, 4)[0]
    riff_end = min(len(raw), 8 + riff_size)

    info: dict[str, Any] = {}
    samples_pcm16 = np.zeros(0, dtype=np.int16)
    pdta_raw: dict[bytes, bytes] = {}

    for fourcc, payload in _iter_riff_chunks(raw, 12, riff_end):
        if fourcc != b"LIST" or len(payload) < 4:
            continue
        list_type = payload[:4]
        if list_type == b"INFO":
            for sub_id, sub_data in _iter_riff_chunks(payload, 4, len(payload)):
                if sub_id == b"ifil" and len(sub_data) >= 4:
                    maj, min_v = struct.unpack_from("<HH", sub_data, 0)
                    info["ifil"] = (maj, min_v)
                else:
                    key = sub_id.decode("ascii", errors="replace")
                    info[key] = sub_data.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        elif list_type == b"sdta":
            for sub_id, sub_data in _iter_riff_chunks(payload, 4, len(payload)):
                if sub_id == b"smpl":
                    even_len = len(sub_data) - (len(sub_data) % 2)
                    samples_pcm16 = np.frombuffer(sub_data[:even_len], dtype="<i2").copy()
        elif list_type == b"pdta":
            for sub_id, sub_data in _iter_riff_chunks(payload, 4, len(payload)):
                pdta_raw[sub_id] = sub_data

    required_pdta = (b"phdr", b"pbag", b"pgen", b"inst", b"ibag", b"igen", b"shdr")
    for req in required_pdta:
        if req not in pdta_raw:
            raise ValueError(f"Missing required pdta subchunk {req!r} in {path}")

    phdr_bytes = pdta_raw[b"phdr"]
    pbag_bytes = pdta_raw[b"pbag"]
    pgen_bytes = pdta_raw[b"pgen"]
    inst_bytes = pdta_raw[b"inst"]
    ibag_bytes = pdta_raw[b"ibag"]
    igen_bytes = pdta_raw[b"igen"]
    shdr_bytes = pdta_raw[b"shdr"]

    phdr_rows = [struct.unpack_from("<20sHHHIII", phdr_bytes, off) for off in range(0, len(phdr_bytes) - 37, 38)]
    pbag_rows = [struct.unpack_from("<HH", pbag_bytes, off) for off in range(0, len(pbag_bytes) - 3, 4)]
    pgen_rows = [struct.unpack_from("<HH", pgen_bytes, off) for off in range(0, len(pgen_bytes) - 3, 4)]
    inst_rows = [struct.unpack_from("<20sH", inst_bytes, off) for off in range(0, len(inst_bytes) - 21, 22)]
    ibag_rows = [struct.unpack_from("<HH", ibag_bytes, off) for off in range(0, len(ibag_bytes) - 3, 4)]
    igen_rows = [struct.unpack_from("<HH", igen_bytes, off) for off in range(0, len(igen_bytes) - 3, 4)]
    shdr_rows = [struct.unpack_from("<20sIIIIIBbHH", shdr_bytes, off) for off in range(0, len(shdr_bytes) - 45, 46)]

    sample_headers = tuple(
        Sf2SampleHeader(
            name=_decode_fixed_name(r[0]),
            start=int(r[1]),
            end=int(r[2]),
            start_loop=int(r[3]),
            end_loop=int(r[4]),
            sample_rate=int(r[5]),
            original_pitch=int(r[6]),
            correction=int(r[7]),
            sample_link=int(r[8]),
            sample_type=int(r[9]),
        )
        for r in shdr_rows[:-1]
    )

    instruments: list[Sf2Instrument] = []
    for idx in range(max(0, len(inst_rows) - 1)):
        name_raw, bag_start = inst_rows[idx]
        bag_end = inst_rows[idx + 1][1]
        zones = _decode_zones(bag_start, bag_end, ibag_rows, igen_rows, GEN_SAMPLE_ID)
        instruments.append(Sf2Instrument(name=_decode_fixed_name(name_raw), zones=zones))

    presets: list[Sf2Preset] = []
    for idx in range(max(0, len(phdr_rows) - 1)):
        name_raw, preset_num, bank_num, bag_start, lib, genre, morph = phdr_rows[idx]
        bag_end = phdr_rows[idx + 1][3]
        zones = _decode_zones(bag_start, bag_end, pbag_rows, pgen_rows, GEN_INSTRUMENT)
        presets.append(
            Sf2Preset(
                name=_decode_fixed_name(name_raw),
                preset=int(preset_num),
                bank=int(bank_num),
                library=int(lib),
                genre=int(genre),
                morphology=int(morph),
                zones=zones,
            )
        )

    return SoundFont2(
        info=info,
        samples_pcm16=samples_pcm16,
        sample_headers=sample_headers,
        instruments=tuple(instruments),
        presets=tuple(presets),
    )


def _synth_looped_wavetable(
    harmonics: Sequence[tuple[int, float]],
    *,
    num_samples: int = 4096,
    cycles: int = 24,
    amplitude: float = 0.82,
) -> np.ndarray:
    """Create a click-free integer-cycle looped PCM16 wavetable."""
    phase = 2.0 * np.pi * cycles * (np.arange(num_samples, dtype=np.float64) / float(num_samples))
    wave = np.zeros(num_samples, dtype=np.float64)
    for k, weight in harmonics:
        wave += float(weight) * np.sin(float(k) * phase)
    peak = float(np.max(np.abs(wave)))
    if peak > 1e-9:
        wave = wave * (amplitude / peak)
    return np.rint(np.clip(wave, -1.0, 1.0) * 32767.0).astype("<i2")


def _synth_drum_pcm16(kind: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    rng = np.random.default_rng({"kick": 1, "snare": 2, "hihat": 3}[kind])
    if kind == "kick":
        n = int(0.32 * sample_rate)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        freq = 50.0 + 115.0 * np.exp(-t / 0.028)
        phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
        sig = np.sin(phase) * np.exp(-t / 0.11)
    elif kind == "snare":
        n = int(0.24 * sample_rate)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        body = np.sin(2.0 * np.pi * 185.0 * t) * np.exp(-t / 0.05) * 0.55
        noise = rng.standard_normal(n) * np.exp(-t / 0.085) * 0.75
        sig = body + noise
    else:
        n = int(0.11 * sample_rate)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        raw = rng.standard_normal(n)
        hp = np.diff(raw, prepend=0.0)
        sig = hp * np.exp(-t / 0.03) * 0.65
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-9:
        sig = sig * (0.88 / peak)
    return np.rint(np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2")


def build_minimal_gm_sf2(
    path: str | Path,
    bank_name: str = "ExyNova Zero-GPL GM Bank",
) -> Path:
    """Build a clean-room General MIDI SoundFont2 (`.sf2`) bank with looped wavetables + drums."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sr = SAMPLE_RATE
    # 24 cycles in 4096 samples at 44100 Hz => f = 258.3984375 Hz (-21 cents from C4=261.6256 Hz)
    loop_len = 4096
    cycles = 24
    base_freq = cycles * float(sr) / float(loop_len)
    fine_tune_cents = int(round(1200.0 * math.log2(base_freq / 261.6255653)))  # -21 cents

    # Program specs: (bank, preset, name, pcm16, is_looped, root_key, key_lo, key_hi, attack_s, decay_s, sustain, release_s)
    piano_pcm = _synth_looped_wavetable([(1, 1.0), (2, 0.42), (3, 0.18), (4, 0.08), (5, 0.03)], num_samples=loop_len, cycles=cycles)
    epiano_pcm = _synth_looped_wavetable([(1, 1.0), (2, 0.18), (4, 0.25), (7, 0.12), (9, 0.05)], num_samples=loop_len, cycles=cycles)
    bass_pcm = _synth_looped_wavetable([(k, 1.0 / (k ** 0.85)) for k in range(1, 13)], num_samples=loop_len, cycles=cycles)
    strings_pcm = _synth_looped_wavetable([(1, 1.0), (2, 0.55), (3, 0.35), (4, 0.22), (5, 0.14), (6, 0.08)], num_samples=loop_len, cycles=cycles)
    square_pcm = _synth_looped_wavetable([(k, 1.0 / k) for k in range(1, 16, 2)], num_samples=loop_len, cycles=cycles)
    saw_pcm = _synth_looped_wavetable([(k, ((-1) ** (k + 1)) / k) for k in range(1, 17)], num_samples=loop_len, cycles=cycles)
    pad_pcm = _synth_looped_wavetable([(1, 1.0), (2, 0.25), (3, 0.12), (5, 0.06)], num_samples=loop_len, cycles=cycles)

    kick_pcm = _synth_drum_pcm16("kick", sr)
    snare_pcm = _synth_drum_pcm16("snare", sr)
    hihat_pcm = _synth_drum_pcm16("hihat", sr)

    sample_defs = [
        ("GrandPianoC4", piano_pcm, True, 60, fine_tune_cents),
        ("EPianoC4", epiano_pcm, True, 60, fine_tune_cents),
        ("SynthBassC4", bass_pcm, True, 60, fine_tune_cents),
        ("StringsC4", strings_pcm, True, 60, fine_tune_cents),
        ("SquareLeadC4", square_pcm, True, 60, fine_tune_cents),
        ("SawLeadC4", saw_pcm, True, 60, fine_tune_cents),
        ("WarmPadC4", pad_pcm, True, 60, fine_tune_cents),
        ("Kick36", kick_pcm, False, 36, 0),
        ("Snare38", snare_pcm, False, 38, 0),
        ("HiHat42", hihat_pcm, False, 42, 0),
    ]

    # Pack sdta/smpl + shdr
    pcm_chunks: list[np.ndarray] = []
    shdr_entries: list[bytes] = []
    cursor = 0
    for s_name, pcm, looped, orig_pitch, _ft in sample_defs:
        n = int(pcm.shape[0])
        start = cursor
        end = start + n
        start_loop = start if looped else start
        end_loop = end if looped else start + min(n, 8)
        pcm_chunks.append(pcm)
        pcm_chunks.append(np.zeros(46, dtype="<i2"))  # SF2 spec 46-sample zero padding
        cursor = end + 46
        shdr_entries.append(
            struct.pack(
                "<20sIIIIIBbHH",
                _pack_fixed_name(s_name, 20),
                start,
                end,
                start_loop,
                end_loop,
                sr,
                orig_pitch,
                0,
                0,
                1,  # monoSample
            )
        )
    shdr_entries.append(struct.pack("<20sIIIIIBbHH", _pack_fixed_name("EOS", 20), 0, 0, 0, 0, 0, 0, 0, 0, 0))
    smpl_bytes = np.concatenate(pcm_chunks).tobytes()

    # Build instruments + ibag + igen
    inst_entries: list[bytes] = []
    ibag_entries: list[bytes] = []
    igen_entries: list[bytes] = []

    def _add_igen(oper: int, val: int) -> None:
        igen_entries.append(struct.pack("<HH", oper, val & 0xFFFF))

    melodic_instruments = [
        ("AcousticPiano", 0, fine_tune_cents, 0.005, 0.45, 0.35, 0.25),
        ("ElectricPiano", 1, fine_tune_cents, 0.004, 0.35, 0.45, 0.30),
        ("SynthBass", 2, fine_tune_cents, 0.004, 0.18, 0.65, 0.12),
        ("StringEnsemble", 3, fine_tune_cents, 0.080, 0.25, 0.85, 0.45),
        ("SquareLead", 4, fine_tune_cents, 0.006, 0.14, 0.72, 0.16),
        ("SawLead", 5, fine_tune_cents, 0.008, 0.16, 0.74, 0.18),
        ("WarmPad", 6, fine_tune_cents, 0.160, 0.35, 0.82, 0.55),
    ]

    for inst_name, sample_idx, ft_cents, att, dec, sus, rel in melodic_instruments:
        inst_entries.append(struct.pack("<20sH", _pack_fixed_name(inst_name, 20), len(ibag_entries)))
        ibag_entries.append(struct.pack("<HH", len(igen_entries), 0))
        _add_igen(GEN_KEY_RANGE, (127 << 8) | 0)
        _add_igen(GEN_ATTACK_VOL_ENV, _seconds_to_timecents(att))
        _add_igen(GEN_DECAY_VOL_ENV, _seconds_to_timecents(dec))
        _add_igen(GEN_SUSTAIN_VOL_ENV, _gain_to_centibels(sus))
        _add_igen(GEN_RELEASE_VOL_ENV, _seconds_to_timecents(rel))
        _add_igen(GEN_FINE_TUNE, ft_cents)
        _add_igen(GEN_SAMPLE_MODES, 1)  # loop continuously while active
        _add_igen(GEN_SAMPLE_ID, sample_idx)

    # Drum kit instrument (index 7) with 3 key zones (kick 0..37, snare 38..40, hihat 41..127)
    inst_entries.append(struct.pack("<20sH", _pack_fixed_name("StandardDrums", 20), len(ibag_entries)))
    for k_lo, k_hi, s_idx, root in ((0, 37, 7, 36), (38, 40, 8, 38), (41, 127, 9, 42)):
        ibag_entries.append(struct.pack("<HH", len(igen_entries), 0))
        _add_igen(GEN_KEY_RANGE, (k_hi << 8) | k_lo)
        _add_igen(GEN_ATTACK_VOL_ENV, _seconds_to_timecents(0.001))
        _add_igen(GEN_DECAY_VOL_ENV, _seconds_to_timecents(0.25))
        _add_igen(GEN_SUSTAIN_VOL_ENV, 0)
        _add_igen(GEN_RELEASE_VOL_ENV, _seconds_to_timecents(0.08))
        _add_igen(GEN_OVERRIDING_ROOT_KEY, root)
        _add_igen(GEN_SAMPLE_MODES, 0)  # one-shot
        _add_igen(GEN_SAMPLE_ID, s_idx)

    inst_entries.append(struct.pack("<20sH", _pack_fixed_name("EOI", 20), len(ibag_entries)))
    ibag_entries.append(struct.pack("<HH", len(igen_entries), 0))
    igen_entries.append(struct.pack("<HH", 0, 0))
    imod_bytes = b"\x00" * 10

    # Build presets + pbag + pgen
    preset_defs = [
        ("Acoustic Grand", 0, 0, 0),
        ("Electric Piano", 4, 0, 1),
        ("Synth Bass 1", 38, 0, 2),
        ("Synth Bass 2", 39, 0, 2),
        ("Strings", 49, 0, 3),
        ("Square Lead", 80, 0, 4),
        ("Saw Lead", 81, 0, 5),
        ("Warm Pad", 89, 0, 6),
        ("Standard Kit", 0, 128, 7),
    ]
    phdr_entries: list[bytes] = []
    pbag_entries: list[bytes] = []
    pgen_entries: list[bytes] = []
    for p_name, p_num, bank_num, inst_idx in preset_defs:
        phdr_entries.append(
            struct.pack(
                "<20sHHHIII",
                _pack_fixed_name(p_name, 20),
                p_num,
                bank_num,
                len(pbag_entries),
                0,
                0,
                0,
            )
        )
        pbag_entries.append(struct.pack("<HH", len(pgen_entries), 0))
        pgen_entries.append(struct.pack("<HH", GEN_INSTRUMENT, inst_idx))

    phdr_entries.append(struct.pack("<20sHHHIII", _pack_fixed_name("EOP", 20), 255, 255, len(pbag_entries), 0, 0, 0))
    pbag_entries.append(struct.pack("<HH", len(pgen_entries), 0))
    pgen_entries.append(struct.pack("<HH", 0, 0))
    pmod_bytes = b"\x00" * 10

    info_sub = (
        _pack_chunk(b"ifil", struct.pack("<HH", 2, 1))
        + _pack_chunk(b"isng", _pack_zstr_even("EMU8000"))
        + _pack_chunk(b"INAM", _pack_zstr_even(bank_name))
        + _pack_chunk(b"ISFT", _pack_zstr_even("ExyNova Zero-GPL SF2 Builder"))
    )
    sdta_sub = _pack_chunk(b"smpl", smpl_bytes)
    pdta_sub = (
        _pack_chunk(b"phdr", b"".join(phdr_entries))
        + _pack_chunk(b"pbag", b"".join(pbag_entries))
        + _pack_chunk(b"pmod", pmod_bytes)
        + _pack_chunk(b"pgen", b"".join(pgen_entries))
        + _pack_chunk(b"inst", b"".join(inst_entries))
        + _pack_chunk(b"ibag", b"".join(ibag_entries))
        + _pack_chunk(b"imod", imod_bytes)
        + _pack_chunk(b"igen", b"".join(igen_entries))
        + _pack_chunk(b"shdr", b"".join(shdr_entries))
    )

    body = b"sfbk" + _pack_list(b"INFO", info_sub) + _pack_list(b"sdta", sdta_sub) + _pack_list(b"pdta", pdta_sub)
    riff_bytes = b"RIFF" + struct.pack("<I", len(body)) + body
    out_path.write_bytes(riff_bytes)
    return out_path


class Sf2Synthesizer:
    """Polyphonic SoundFont2 wavetable synthesizer with linear interpolation and ADSR."""

    def __init__(self, sf2: SoundFont2 | str | Path, sample_rate: int = SAMPLE_RATE) -> None:
        self.sf2 = parse_sf2(sf2) if isinstance(sf2, (str, Path)) else sf2
        self.sample_rate = int(sample_rate)
        self._pcm_float = self.sf2.samples_pcm16.astype(np.float64) / 32768.0

    def _select_zone(self, preset: Sf2Preset, pitch: int, velocity: int) -> tuple[Sf2Zone, Sf2Zone] | None:
        for p_zone in preset.zones:
            if not (p_zone.key_low <= pitch <= p_zone.key_high and p_zone.vel_low <= velocity <= p_zone.vel_high):
                continue
            inst_id = p_zone.instrument_id
            if inst_id is None or not (0 <= inst_id < len(self.sf2.instruments)):
                continue
            inst = self.sf2.instruments[inst_id]
            for i_zone in inst.zones:
                if i_zone.key_low <= pitch <= i_zone.key_high and i_zone.vel_low <= velocity <= i_zone.vel_high:
                    if i_zone.sample_id is not None and 0 <= i_zone.sample_id < len(self.sf2.sample_headers):
                        return p_zone, i_zone
            for i_zone in inst.zones:
                if i_zone.sample_id is not None and 0 <= i_zone.sample_id < len(self.sf2.sample_headers):
                    return p_zone, i_zone
        return None

    def _render_single_note(self, ev: Sf2NoteEvent) -> np.ndarray:
        bank = 128 if ev.channel == 9 and ev.bank == 0 else ev.bank
        preset = self.sf2.find_preset(bank=bank, program=ev.program)
        matched = self._select_zone(preset, ev.pitch, ev.velocity)
        if matched is None:
            return np.zeros((0, 2), dtype=np.float64)
        p_zone, i_zone = matched
        shdr = self.sf2.sample_headers[int(i_zone.sample_id)]  # type: ignore[arg-type]

        sample_slice = self._pcm_float[shdr.start : shdr.end]
        if sample_slice.size < 2:
            return np.zeros((0, 2), dtype=np.float64)

        root_key = (
            i_zone.overriding_root_key
            if i_zone.overriding_root_key is not None
            else (shdr.original_pitch if 0 <= shdr.original_pitch <= 127 else 60)
        )
        # For unpitched drum one-shots mapped across small zones, keep original pitch if drum bank
        if bank == 128 and i_zone.overriding_root_key is not None:
            semitone_delta = 0.0
        else:
            semitone_delta = float(ev.pitch - root_key) + float(i_zone.coarse_tune) + float(
                i_zone.fine_tune - shdr.correction
            ) / 100.0

        pitch_ratio = 2.0 ** (semitone_delta / 12.0)
        sr_ratio = float(shdr.sample_rate or self.sample_rate) / float(self.sample_rate)
        step = pitch_ratio * sr_ratio

        attack_s = i_zone.attack_s
        decay_s = i_zone.decay_s
        sustain_lvl = i_zone.sustain_level
        release_s = i_zone.release_s

        gate_samples = max(1, int(round(max(0.02, ev.duration_s) * self.sample_rate)))
        env = adsr_envelope(
            gate_samples=gate_samples,
            sample_rate=self.sample_rate,
            attack_s=attack_s,
            decay_s=decay_s,
            sustain=sustain_lvl,
            release_s=release_s,
        )
        total_out = env.shape[0]
        positions = np.arange(total_out, dtype=np.float64) * step

        loop_start = max(0, shdr.start_loop - shdr.start)
        loop_end = min(sample_slice.size, shdr.end_loop - shdr.start)
        loop_len = loop_end - loop_start
        is_looped = i_zone.sample_modes in (1, 3) and loop_len > 1

        if is_looped:
            over = positions >= loop_start
            wrapped = positions.copy()
            wrapped[over] = loop_start + np.mod(positions[over] - loop_start, float(loop_len))
            idx0 = np.floor(wrapped).astype(np.int64)
            frac = wrapped - idx0
            idx1 = idx0 + 1
            wrap_mask = idx1 >= loop_end
            idx1[wrap_mask] = loop_start
            mono = sample_slice[idx0] * (1.0 - frac) + sample_slice[idx1] * frac
        else:
            valid = positions < float(sample_slice.size - 1)
            mono = np.zeros(total_out, dtype=np.float64)
            v_pos = positions[valid]
            idx0 = np.floor(v_pos).astype(np.int64)
            frac = v_pos - idx0
            mono[valid] = sample_slice[idx0] * (1.0 - frac) + sample_slice[idx0 + 1] * frac

        vel_gain = (max(1, min(127, int(ev.velocity))) / 127.0) ** 1.35
        mono = mono * env * (vel_gain * 0.42)
        pan_val = ev.pan if ev.pan is not None else i_zone.pan
        if pan_val == 0.0 and p_zone.pan != 0.0:
            pan_val = p_zone.pan
        return pan_mono_to_stereo(mono, pan=pan_val)

    def _coerce_event(self, item: Any, bpm: float) -> Sf2NoteEvent:
        if isinstance(item, Sf2NoteEvent):
            return item
        sec_per_beat = 60.0 / float(bpm)
        if isinstance(item, dict):
            start_s = float(item["start_s"]) if "start_s" in item else float(item.get("start_beat", 0.0)) * sec_per_beat
            dur_s = (
                float(item["duration_s"])
                if "duration_s" in item
                else float(item.get("duration_beats", 0.5)) * sec_per_beat
            )
            return Sf2NoteEvent(
                pitch=int(item["pitch"]),
                start_s=max(0.0, start_s),
                duration_s=max(0.02, dur_s),
                velocity=int(item.get("velocity", 100)),
                channel=int(item.get("channel", 0)),
                program=int(item.get("program", 0)),
                bank=int(item.get("bank", 0)),
                pan=float(item["pan"]) if item.get("pan") is not None else None,
            )
        # Support tools.music.arranger.NoteEvent duck-typing
        channel = 9 if getattr(item, "drum_type", None) is not None else int(getattr(item, "channel", 0))
        return Sf2NoteEvent(
            pitch=int(getattr(item, "pitch")),
            start_s=max(0.0, float(getattr(item, "start_beat")) * sec_per_beat),
            duration_s=max(0.02, float(getattr(item, "duration_beats")) * sec_per_beat),
            velocity=int(getattr(item, "velocity", 100)),
            channel=channel,
            program=int(getattr(item, "program", 0)),
            bank=int(getattr(item, "bank", 0)),
            pan=float(getattr(item, "pan", 0.0)),
        )

    def render_events(
        self,
        events: Sequence[Sf2NoteEvent | dict[str, Any] | Any],
        *,
        bpm: float = 120.0,
        tail_s: float = 0.5,
        normalize_db: float = -1.0,
        out_wav_path: str | Path | None = None,
    ) -> np.ndarray:
        """Render note events into a stereo `float32` array `(N, 2)` and optionally write 24-bit WAV."""
        coerced = [self._coerce_event(ev, bpm=bpm) for ev in events]
        if not coerced:
            buf = np.zeros((int(0.25 * self.sample_rate), 2), dtype=np.float32)
            if out_wav_path is not None:
                write_wav_24bit_stereo(out_wav_path, buf.astype(np.float64), sample_rate=self.sample_rate)
            return buf

        max_end_s = max(ev.start_s + ev.duration_s for ev in coerced) + max(0.2, float(tail_s))
        total_frames = max(1, int(math.ceil(max_end_s * self.sample_rate)))
        mix = np.zeros((total_frames, 2), dtype=np.float64)

        for ev in coerced:
            clip = self._render_single_note(ev)
            if clip.shape[0] == 0:
                continue
            start_idx = max(0, int(round(ev.start_s * self.sample_rate)))
            end_idx = min(total_frames, start_idx + clip.shape[0])
            copy_len = end_idx - start_idx
            if copy_len > 0:
                mix[start_idx:end_idx] += clip[:copy_len]

        mix = peak_normalize(soft_clip_limiter(mix, drive=1.08), target_db=normalize_db)
        stereo_f32 = np.clip(mix, -1.0, 1.0).astype(np.float32)
        if out_wav_path is not None:
            write_wav_24bit_stereo(out_wav_path, stereo_f32.astype(np.float64), sample_rate=self.sample_rate)
        return stereo_f32


def parse_midi_file(midi_path: str | Path) -> dict[str, Any]:
    """Parse a Standard MIDI File (Format 0 or 1) into timed `Sf2NoteEvent` items."""
    raw = Path(midi_path).read_bytes()
    if len(raw) < 14 or raw[0:4] != b"MThd":
        raise ValueError(f"Invalid MIDI header in {midi_path}")
    hdr_len = struct.unpack_from(">I", raw, 4)[0]
    if hdr_len < 6 or 8 + hdr_len > len(raw):
        raise ValueError(f"Corrupt MThd header length {hdr_len} in {midi_path}")
    fmt, ntrks, division = struct.unpack_from(">HHH", raw, 8)
    if division & 0x8000:
        raise ValueError("SMPTE time division MIDI files are not supported")
    tpqn = max(1, int(division))

    pos = 8 + hdr_len
    tempo_changes: list[tuple[int, int]] = [(0, 500_000)]  # (tick, us_per_quarter)
    raw_notes: list[tuple[int, int, int, int, int, int]] = []  # (start_tick, end_tick, ch, prog, pitch, vel)

    for _ in range(ntrks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            raise ValueError(f"Expected MTrk chunk at offset {pos} in {midi_path}")
        trk_len = struct.unpack_from(">I", raw, pos + 4)[0]
        trk_start = pos + 8
        trk_end = min(len(raw), trk_start + trk_len)
        pos = trk_end

        cursor = trk_start
        abs_tick = 0
        running_status = 0
        channel_program = {ch: 0 for ch in range(16)}
        active_notes: dict[tuple[int, int], list[tuple[int, int, int]]] = {}

        while cursor < trk_end:
            delta, cursor = decode_vlq(raw, cursor)
            abs_tick += delta
            if cursor >= trk_end:
                break

            status = raw[cursor]
            if status < 0x80:
                if running_status == 0:
                    raise ValueError(f"MIDI data byte {status:#x} without running status")
                status = running_status
            else:
                cursor += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if cursor >= trk_end:
                    break
                meta_type = raw[cursor]
                cursor += 1
                meta_len, cursor = decode_vlq(raw, cursor)
                meta_data = raw[cursor : cursor + meta_len]
                cursor += meta_len
                if meta_type == 0x51 and len(meta_data) == 3:
                    us_per_q = int.from_bytes(meta_data, "big")
                    tempo_changes.append((abs_tick, max(1, us_per_q)))
                elif meta_type == 0x2F:
                    break
                continue

            if status in (0xF0, 0xF7):
                sysex_len, cursor = decode_vlq(raw, cursor)
                cursor += sysex_len
                continue

            msg_type = status & 0xF0
            ch = status & 0x0F
            if msg_type in (0xC0, 0xD0):
                if cursor >= trk_end:
                    break
                d1 = raw[cursor]
                cursor += 1
                if msg_type == 0xC0:
                    channel_program[ch] = d1 & 0x7F
            elif msg_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                if cursor + 1 >= trk_end:
                    break
                d1 = raw[cursor] & 0x7F
                d2 = raw[cursor + 1] & 0x7F
                cursor += 2
                if msg_type == 0x90 and d2 > 0:
                    active_notes.setdefault((ch, d1), []).append((abs_tick, d2, channel_program[ch]))
                elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                    stack = active_notes.get((ch, d1))
                    if stack:
                        st_tick, vel, prog = stack.pop(0)
                        raw_notes.append((st_tick, max(st_tick + 1, abs_tick), ch, prog, d1, vel))
            else:
                break

        # Close any dangling notes at end of track
        for (ch, pitch), stack in active_notes.items():
            for st_tick, vel, prog in stack:
                raw_notes.append((st_tick, max(st_tick + tpqn // 2, abs_tick), ch, prog, pitch, vel))

    tempo_changes.sort(key=lambda item: item[0])
    # Deduplicate same-tick tempo changes keeping last
    dedup_tempo: list[tuple[int, int]] = []
    for tick, us_q in tempo_changes:
        if dedup_tempo and dedup_tempo[-1][0] == tick:
            dedup_tempo[-1] = (tick, us_q)
        else:
            dedup_tempo.append((tick, us_q))

    def _tick_to_seconds(target_tick: int) -> float:
        elapsed_s = 0.0
        prev_tick = 0
        cur_us = dedup_tempo[0][1]
        for t_tick, t_us in dedup_tempo[1:]:
            if target_tick <= t_tick:
                break
            elapsed_s += ((t_tick - prev_tick) / float(tpqn)) * (cur_us / 1_000_000.0)
            prev_tick = t_tick
            cur_us = t_us
        elapsed_s += ((target_tick - prev_tick) / float(tpqn)) * (cur_us / 1_000_000.0)
        return elapsed_s

    events: list[Sf2NoteEvent] = []
    for st_tick, end_tick, ch, prog, pitch, vel in raw_notes:
        st_s = _tick_to_seconds(st_tick)
        end_s = _tick_to_seconds(end_tick)
        events.append(
            Sf2NoteEvent(
                pitch=pitch,
                start_s=st_s,
                duration_s=max(0.03, end_s - st_s),
                velocity=vel,
                channel=ch,
                program=prog,
                bank=128 if ch == 9 else 0,
            )
        )
    events.sort(key=lambda e: (e.start_s, e.channel, e.pitch))
    initial_bpm = round(60_000_000.0 / dedup_tempo[0][1], 3)
    return {
        "format": fmt,
        "tracks": ntrks,
        "tpqn": tpqn,
        "bpm": initial_bpm,
        "events": events,
    }


def render_midi_file(
    midi_path: str | Path,
    sf2_path: str | Path,
    wav_path: str | Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    tail_s: float = 0.6,
) -> dict[str, Any]:
    """Parse a Standard MIDI File (0 or 1), synthesize via `.sf2`, and write a 24-bit stereo WAV."""
    parsed = parse_midi_file(midi_path)
    sf2 = parse_sf2(sf2_path)
    synth = Sf2Synthesizer(sf2, sample_rate=sample_rate)
    audio = synth.render_events(
        parsed["events"],
        tail_s=tail_s,
        out_wav_path=wav_path,
    )
    out_wav = Path(wav_path)
    return {
        "midi_path": str(midi_path),
        "sf2_path": str(sf2_path),
        "wav_path": str(out_wav),
        "format": parsed["format"],
        "tracks": parsed["tracks"],
        "tpqn": parsed["tpqn"],
        "bpm": parsed["bpm"],
        "note_count": len(parsed["events"]),
        "sample_rate": int(sample_rate),
        "bit_depth": BIT_DEPTH,
        "channels": CHANNELS,
        "num_frames": int(audio.shape[0]),
        "duration_s": round(float(audio.shape[0]) / float(sample_rate), 6),
    }


__all__ = [
    "Sf2Instrument",
    "Sf2NoteEvent",
    "Sf2Preset",
    "Sf2SampleHeader",
    "Sf2Synthesizer",
    "Sf2Zone",
    "SoundFont2",
    "build_minimal_gm_sf2",
    "parse_midi_file",
    "parse_sf2",
    "render_midi_file",
]
