"""Polyphonic additive+subtractive synthesizer, drum engine, and 24-bit/44.1kHz stereo WAV writer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import wave

import numpy as np


SAMPLE_RATE = 44100
BIT_DEPTH = 24
CHANNELS = 2
INT24_MAX = 8388607
INT24_MIN = -8388608


def midi_to_hz(midi_note: int | float) -> float:
    """Convert a MIDI note number (69 = A4 = 440 Hz) to frequency in Hz."""
    return 440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0))


def _poly_blep(phase: np.ndarray, dt: float) -> np.ndarray:
    """Polynomial band-limited step correction for alias-reduced waveforms."""
    blep = np.zeros_like(phase, dtype=np.float64)
    if dt <= 0.0 or dt >= 0.5:
        return blep

    mask_lo = phase < dt
    if np.any(mask_lo):
        t = phase[mask_lo] / dt
        blep[mask_lo] = t + t - t * t - 1.0

    mask_hi = phase > (1.0 - dt)
    if np.any(mask_hi):
        t = (phase[mask_hi] - 1.0) / dt
        blep[mask_hi] = t * t + t + t + 1.0

    return blep


def generate_oscillator(
    waveform: str,
    freq_hz: float,
    num_samples: int,
    sample_rate: int = SAMPLE_RATE,
    phase_offset: float = 0.0,
    pulse_width: float = 0.5,
    detune_cents: float = 14.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a mono `(N,)` or stereo `(N, 2)` band-limited waveform.

    Supported waveforms: ``"sine"``, ``"saw"``, ``"square"``, ``"triangle"``, ``"supersaw"``.
    ``"supersaw"`` returns stereo `(N, 2)`; the other waveforms return mono `(N,)`.
    """
    if num_samples <= 0:
        return np.zeros((0, 2) if waveform == "supersaw" else (0,), dtype=np.float64)
    if freq_hz <= 0.0:
        return np.zeros((num_samples, 2) if waveform == "supersaw" else (num_samples,), dtype=np.float64)

    wf = waveform.lower().strip()
    dt = float(freq_hz) / float(sample_rate)
    idx = np.arange(num_samples, dtype=np.float64)
    phase = (phase_offset + idx * dt) % 1.0

    if wf == "sine":
        return np.sin(2.0 * np.pi * phase)

    if wf == "saw":
        raw = 2.0 * phase - 1.0
        return raw - _poly_blep(phase, dt)

    if wf == "square":
        pw = min(0.9, max(0.1, float(pulse_width)))
        raw = np.where(phase < pw, 1.0, -1.0)
        return raw + _poly_blep(phase, dt) - _poly_blep((phase - pw) % 1.0, dt)

    if wf == "triangle":
        # Additive odd-harmonic band-limited triangle up to Nyquist.
        max_h = max(1, min(31, int(0.45 * sample_rate / freq_hz)))
        out = np.zeros(num_samples, dtype=np.float64)
        two_pi_phase = 2.0 * np.pi * phase
        for k in range(max_h):
            harmonic = 2 * k + 1
            if harmonic * freq_hz >= 0.48 * sample_rate:
                break
            sign = -1.0 if (k % 2 == 1) else 1.0
            out += sign * np.sin(harmonic * two_pi_phase) / (harmonic * harmonic)
        return out * (8.0 / (np.pi * np.pi))

    if wf == "supersaw":
        # 7-voice JP-style detuned PolyBLEP sawtooth spread across stereo field.
        spread = np.array([-1.0, -0.57, -0.18, 0.0, 0.19, 0.56, 0.98], dtype=np.float64)
        pans = np.array([-0.85, -0.5, -0.2, 0.0, 0.2, 0.5, 0.85], dtype=np.float64)
        weights = np.array([0.55, 0.72, 0.88, 1.0, 0.88, 0.72, 0.55], dtype=np.float64)
        gen = rng if rng is not None else np.random.default_rng(0)
        stereo = np.zeros((num_samples, 2), dtype=np.float64)
        for s_off, pan, w in zip(spread, pans, weights):
            cents = s_off * detune_cents
            v_freq = freq_hz * (2.0 ** (cents / 1200.0))
            v_dt = v_freq / float(sample_rate)
            p0 = float(gen.random())
            v_phase = (p0 + idx * v_dt) % 1.0
            v_wave = (2.0 * v_phase - 1.0 - _poly_blep(v_phase, v_dt)) * w
            angle = (pan + 1.0) * (np.pi * 0.25)
            stereo[:, 0] += v_wave * math.cos(angle)
            stereo[:, 1] += v_wave * math.sin(angle)
        stereo *= 1.0 / np.sum(weights) * 1.45
        return stereo

    raise ValueError(f"Unsupported waveform: {waveform!r}")


def adsr_envelope(
    gate_samples: int,
    sample_rate: int = SAMPLE_RATE,
    attack_s: float = 0.01,
    decay_s: float = 0.15,
    sustain: float = 0.7,
    release_s: float = 0.2,
) -> np.ndarray:
    """Compute a smooth ADSR envelope of length `gate_samples + release_samples`."""
    gate_n = max(1, int(gate_samples))
    rel_n = max(1, int(round(max(0.002, release_s) * sample_rate)))
    total_n = gate_n + rel_n
    env = np.zeros(total_n, dtype=np.float64)

    atk_n = max(1, int(round(max(0.001, attack_s) * sample_rate)))
    dec_n = max(1, int(round(max(0.001, decay_s) * sample_rate)))
    sus = float(min(1.0, max(0.0, sustain)))

    # Attack phase (capped to gate_n if note is shorter than attack).
    a_end = min(atk_n, gate_n)
    env[:a_end] = np.linspace(0.0, 1.0, a_end, endpoint=True, dtype=np.float64)

    # Decay phase inside remaining gate.
    if a_end < gate_n:
        d_end = min(a_end + dec_n, gate_n)
        d_len = d_end - a_end
        t_dec = np.linspace(0.0, 1.0, d_len, endpoint=True, dtype=np.float64)
        # Smooth convex exponential decay toward sustain level.
        env[a_end:d_end] = sus + (1.0 - sus) * np.exp(-4.5 * t_dec)
        if d_end < gate_n:
            env[d_end:gate_n] = sus

    # Release phase starting seamlessly from last gate amplitude down to 0.
    start_level = float(env[gate_n - 1])
    t_rel = np.linspace(0.0, 1.0, rel_n, endpoint=True, dtype=np.float64)
    rel_curve = start_level * np.exp(-5.5 * t_rel) * (1.0 - t_rel)
    env[gate_n:] = rel_curve
    return env


def state_variable_filter(
    signal: np.ndarray,
    cutoff_hz: float | np.ndarray,
    resonance_q: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
    mode: str = "lowpass",
) -> np.ndarray:
    """Zero-delay-feedback TPT State-Variable Filter (Andrew Simper / Cytomic topology).

    Supports mono `(N,)` or stereo `(N, 2)` input and constant or per-sample `cutoff_hz`.
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()

    is_mono = arr.ndim == 1
    if is_mono:
        arr = arr[:, None]

    num_samples, num_channels = arr.shape
    q = max(0.5, min(12.0, float(resonance_q)))
    k = 1.0 / q
    nyq_limit = 0.44 * float(sample_rate)

    if np.ndim(cutoff_hz) == 0:
        fc = min(nyq_limit, max(20.0, float(cutoff_hz)))
        g = math.tan(math.pi * fc / float(sample_rate))
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        constant_coeffs = True
    else:
        fc_arr = np.clip(np.asarray(cutoff_hz, dtype=np.float64), 20.0, nyq_limit)
        if fc_arr.shape[0] != num_samples:
            raise ValueError("cutoff_hz array length must match signal length")
        g_arr = np.tan(np.pi * fc_arr / float(sample_rate))
        a1_arr = 1.0 / (1.0 + g_arr * (g_arr + k))
        a2_arr = g_arr * a1_arr
        a3_arr = g_arr * a2_arr
        a1_list = a1_arr.tolist()
        a2_list = a2_arr.tolist()
        a3_list = a3_arr.tolist()
        constant_coeffs = False

    mode_l = mode.lower().strip()
    if mode_l not in {"lowpass", "bandpass", "highpass"}:
        raise ValueError(f"Unsupported SVF mode: {mode!r}")

    out = np.empty_like(arr)
    for ch in range(num_channels):
        x_list = arr[:, ch].tolist()
        y_list = [0.0] * num_samples
        ic1 = 0.0
        ic2 = 0.0
        if constant_coeffs:
            for i, v0 in enumerate(x_list):
                v3 = v0 - ic2
                v1 = a1 * ic1 + a2 * v3
                v2 = ic2 + a2 * ic1 + a3 * v3
                ic1 = 2.0 * v1 - ic1
                ic2 = 2.0 * v2 - ic2
                if mode_l == "lowpass":
                    y_list[i] = v2
                elif mode_l == "bandpass":
                    y_list[i] = v1
                else:
                    y_list[i] = v0 - k * v1 - v2
        else:
            for i, v0 in enumerate(x_list):
                ca1 = a1_list[i]
                ca2 = a2_list[i]
                ca3 = a3_list[i]
                v3 = v0 - ic2
                v1 = ca1 * ic1 + ca2 * v3
                v2 = ic2 + ca2 * ic1 + ca3 * v3
                ic1 = 2.0 * v1 - ic1
                ic2 = 2.0 * v2 - ic2
                if mode_l == "lowpass":
                    y_list[i] = v2
                elif mode_l == "bandpass":
                    y_list[i] = v1
                else:
                    y_list[i] = v0 - k * v1 - v2
        out[:, ch] = np.asarray(y_list, dtype=np.float64)

    return out[:, 0] if is_mono else out


def pan_mono_to_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power pan of a mono `(N,)` signal to stereo `(N, 2)` (`pan` in `[-1, 1]`)."""
    p = max(-1.0, min(1.0, float(pan)))
    angle = (p + 1.0) * (math.pi * 0.25)
    stereo = np.empty((mono.shape[0], 2), dtype=np.float64)
    stereo[:, 0] = mono * math.cos(angle)
    stereo[:, 1] = mono * math.sin(angle)
    return stereo


@dataclass(frozen=True)
class SynthPatch:
    """Voice architecture parameters for the additive+subtractive synth."""

    waveform: str = "saw"
    sub_osc_mix: float = 0.25
    attack_s: float = 0.015
    decay_s: float = 0.18
    sustain: float = 0.65
    release_s: float = 0.25
    cutoff_hz: float = 2800.0
    filter_env_hz: float = 2200.0
    resonance_q: float = 1.6
    detune_cents: float = 15.0
    gain: float = 0.55


def render_synth_note(
    midi_note: int,
    duration_s: float,
    velocity: float = 0.8,
    patch: SynthPatch | None = None,
    pan: float = 0.0,
    sample_rate: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a single stereo note `(N, 2)` using oscillator + sub + ADSR + SVF."""
    p = patch or SynthPatch()
    gate_samples = max(1, int(round(max(0.02, duration_s) * sample_rate)))
    env = adsr_envelope(
        gate_samples=gate_samples,
        sample_rate=sample_rate,
        attack_s=p.attack_s,
        decay_s=p.decay_s,
        sustain=p.sustain,
        release_s=p.release_s,
    )
    total_samples = env.shape[0]
    freq = midi_to_hz(midi_note)

    main_osc = generate_oscillator(
        p.waveform,
        freq_hz=freq,
        num_samples=total_samples,
        sample_rate=sample_rate,
        detune_cents=p.detune_cents,
        rng=rng,
    )
    if main_osc.ndim == 1:
        stereo = pan_mono_to_stereo(main_osc, pan=pan)
    else:
        stereo = main_osc

    if p.sub_osc_mix > 0.0:
        sub = generate_oscillator(
            "sine",
            freq_hz=freq * 0.5,
            num_samples=total_samples,
            sample_rate=sample_rate,
        )
        stereo = stereo + pan_mono_to_stereo(sub * p.sub_osc_mix, pan=pan * 0.5)

    vel_scale = max(0.05, min(1.0, float(velocity)))
    cutoff_curve = p.cutoff_hz + (p.filter_env_hz * vel_scale) * env
    filtered = state_variable_filter(
        stereo,
        cutoff_hz=cutoff_curve,
        resonance_q=p.resonance_q,
        sample_rate=sample_rate,
        mode="lowpass",
    )
    return filtered * (env[:, None] * (p.gain * vel_scale))


def render_drum_hit(
    drum_type: str,
    velocity: float = 0.9,
    sample_rate: int = SAMPLE_RATE,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a stereo `(N, 2)` drum hit (`kick`, `snare`, `hihat`, `open_hihat`, `clap`)."""
    gen = rng if rng is not None else np.random.default_rng(42)
    vel = max(0.05, min(1.0, float(velocity)))
    kind = drum_type.lower().strip()

    if kind == "kick":
        n = int(0.36 * sample_rate)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        freq_t = 46.0 + 115.0 * np.exp(-t / 0.028)
        phase = np.cumsum(freq_t) / float(sample_rate)
        body = np.sin(2.0 * np.pi * phase) * np.exp(-t / 0.145)
        click = np.sin(2.0 * np.pi * 1650.0 * t) * np.exp(-t / 0.0035) * 0.28
        mono = np.tanh((body + click) * 1.45) * (0.88 * vel)
        return pan_mono_to_stereo(mono, 0.0)

    if kind == "snare":
        n = int(0.24 * sample_rate)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        body = (
            0.6 * np.sin(2.0 * np.pi * (182.0 + 55.0 * np.exp(-t / 0.015)) * t)
            + 0.4 * np.sin(2.0 * np.pi * 335.0 * t)
        ) * np.exp(-t / 0.055)
        noise = gen.standard_normal(n)
        hp_noise = state_variable_filter(noise, cutoff_hz=1800.0, resonance_q=0.9, sample_rate=sample_rate, mode="highpass")
        snappy = hp_noise * np.exp(-t / 0.075) * 0.75
        mono = np.tanh((body * 0.8 + snappy) * 1.2) * (0.72 * vel)
        return pan_mono_to_stereo(mono, 0.04)

    if kind in {"hihat", "closed_hihat", "open_hihat"}:
        is_open = kind == "open_hihat"
        n = int((0.32 if is_open else 0.075) * sample_rate)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        ratios = (205.3, 304.4, 369.6, 522.7, 540.0, 800.2)
        metallic = np.zeros(n, dtype=np.float64)
        for f in ratios:
            metallic += np.where(np.sin(2.0 * np.pi * f * t) >= 0.0, 1.0, -1.0)
        metallic /= len(ratios)
        noise = gen.standard_normal(n)
        hp = state_variable_filter(
            0.55 * metallic + 0.45 * noise,
            cutoff_hz=6200.0,
            resonance_q=1.1,
            sample_rate=sample_rate,
            mode="highpass",
        )
        decay = 0.095 if is_open else 0.018
        mono = hp * np.exp(-t / decay) * (0.42 * vel)
        return pan_mono_to_stereo(mono, -0.14 if not is_open else -0.22)

    if kind == "clap":
        n = int(0.26 * sample_rate)
        t = np.arange(n, dtype=np.float64) / float(sample_rate)
        noise_l = gen.standard_normal(n)
        noise_r = gen.standard_normal(n)
        env = np.zeros(n, dtype=np.float64)
        for tap_ms in (0.0, 11.0, 22.0, 34.0):
            tap_t = t - (tap_ms / 1000.0)
            active = tap_t >= 0.0
            env[active] += np.exp(-tap_t[active] / 0.009) * 0.55
        env += np.exp(-np.maximum(0.0, t - 0.034) / 0.068) * 0.65
        stereo_noise = np.column_stack([noise_l, noise_r])
        bp = state_variable_filter(
            stereo_noise,
            cutoff_hz=1450.0,
            resonance_q=1.25,
            sample_rate=sample_rate,
            mode="bandpass",
        )
        return np.tanh(bp * env[:, None] * 1.6) * (0.62 * vel)

    raise ValueError(f"Unsupported drum type: {drum_type!r}")


def stereo_chorus(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    rate_hz: float = 0.45,
    depth_ms: float = 3.2,
    base_delay_ms: float = 7.5,
    mix: float = 0.35,
) -> np.ndarray:
    """Apply a modulated stereo chorus using fractional-sample interpolation."""
    arr = np.asarray(audio, dtype=np.float64)
    n = arr.shape[0]
    if n == 0 or mix <= 0.0:
        return arr.copy()

    idx = np.arange(n, dtype=np.float64)
    lfo = np.sin(2.0 * np.pi * rate_hz * (idx / float(sample_rate)))
    base_samps = (base_delay_ms / 1000.0) * sample_rate
    depth_samps = (depth_ms / 1000.0) * sample_rate

    pos_l = np.clip(idx - (base_samps + depth_samps * lfo), 0.0, float(n - 1))
    pos_r = np.clip(idx - (base_samps - depth_samps * lfo), 0.0, float(n - 1))

    wet_l = np.interp(pos_l, idx, arr[:, 0])
    wet_r = np.interp(pos_r, idx, arr[:, 1])
    wet = np.column_stack([wet_l, wet_r])
    return (1.0 - mix) * arr + mix * wet


def tempo_sync_delay(
    audio: np.ndarray,
    bpm: float,
    sample_rate: int = SAMPLE_RATE,
    subdivision: float = 0.75,
    feedback: float = 0.34,
    mix: float = 0.22,
    ping_pong: bool = True,
) -> np.ndarray:
    """Apply a tempo-synced stereo feedback delay (default dotted-eighth ping-pong)."""
    arr = np.asarray(audio, dtype=np.float64)
    n = arr.shape[0]
    if n == 0 or mix <= 0.0:
        return arr.copy()

    delay_samps = max(1, int(round((60.0 / float(bpm)) * subdivision * sample_rate)))
    fb = max(0.0, min(0.82, float(feedback)))
    wet = np.zeros_like(arr)

    # Seed initial delay tap, then iterate in hops of `delay_samps` (fast vectorized feedback).
    if delay_samps < n:
        if ping_pong:
            wet[delay_samps:, 0] = arr[:-delay_samps, 1]
            wet[delay_samps:, 1] = arr[:-delay_samps, 0]
        else:
            wet[delay_samps:] = arr[:-delay_samps]

        hop = delay_samps
        pos = delay_samps
        while pos + delay_samps < n:
            src = wet[pos : pos + hop]
            dst_end = min(n, pos + delay_samps + hop)
            copy_len = dst_end - (pos + delay_samps)
            # Subtle warmth damping between feedback taps.
            damped = src[:copy_len] * fb * 0.9
            if ping_pong:
                wet[pos + delay_samps : dst_end, 0] += damped[:, 1]
                wet[pos + delay_samps : dst_end, 1] += damped[:, 0]
            else:
                wet[pos + delay_samps : dst_end] += damped
            pos += hop

    return arr + mix * wet


def soft_clip_limiter(
    audio: np.ndarray,
    drive: float = 1.15,
    ceiling: float = 0.96,
) -> np.ndarray:
    """Smooth tanh soft-clipping limiter preventing digital overs."""
    arr = np.asarray(audio, dtype=np.float64)
    drv = max(0.1, float(drive))
    norm = math.tanh(drv)
    limited = np.tanh(arr * drv) / norm
    peak = float(np.max(np.abs(limited))) if limited.size else 0.0
    if peak > ceiling > 0.0:
        limited = limited * (ceiling / peak)
    return limited


def peak_normalize(audio: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """Peak-normalize stereo audio to `target_db` dBFS."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-12:
        return arr.copy()
    target_amp = 10.0 ** (float(target_db) / 20.0)
    return arr * (target_amp / peak)


def mix_into_buffer(
    buf: np.ndarray,
    clip: np.ndarray,
    start_sample: int,
) -> None:
    """Add a stereo clip `(M, 2)` into `buf` `(N, 2)` starting at `start_sample`."""
    if start_sample >= buf.shape[0] or clip.shape[0] == 0:
        return
    dst_start = max(0, start_sample)
    src_start = dst_start - start_sample
    avail_dst = buf.shape[0] - dst_start
    avail_src = clip.shape[0] - src_start
    length = min(avail_dst, avail_src)
    if length > 0:
        buf[dst_start : dst_start + length] += clip[src_start : src_start + length]


def encode_pcm24(audio: np.ndarray) -> bytes:
    """Encode float64 stereo `(N, 2)` in `[-1, 1]` to packed 24-bit signed little-endian PCM."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != CHANNELS:
        raise ValueError(f"Expected stereo shape (N, 2), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio buffer contains non-finite (NaN/Inf) samples")

    clipped = np.clip(arr, -1.0, 1.0)
    scaled = np.rint(clipped * float(INT24_MAX)).astype(np.int32)
    scaled = np.clip(scaled, INT24_MIN, INT24_MAX)
    # Little-endian int32 bytes -> slice lowest 3 bytes per sample.
    raw_i4 = scaled.astype("<i4", copy=False).view(np.uint8).reshape(-1, 4)
    return raw_i4[:, :3].tobytes()


def write_wav_24bit_stereo(
    out_path: str | Path,
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Write a 24-bit PCM / 44.1 kHz Stereo WAV file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm_bytes = encode_pcm24(audio)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(3)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return path


def read_wav_24bit_stereo(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 24-bit PCM stereo WAV file back to float64 `(N, 2)` in `[-1.0, 1.0]`."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 3 or channels != 2:
        raise ValueError(f"Expected 24-bit stereo WAV, got {sampwidth * 8}-bit, {channels}ch")

    u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    padded = np.zeros((u8.shape[0], 4), dtype=np.uint8)
    padded[:, :3] = u8
    # Sign-extend bit 23 into top byte.
    padded[:, 3] = np.where((u8[:, 2] & 0x80) != 0, 0xFF, 0x00)
    i32 = padded.view("<i4").reshape(-1, 2)
    return i32.astype(np.float64) / float(INT24_MAX), framerate


__all__ = [
    "BIT_DEPTH",
    "CHANNELS",
    "SAMPLE_RATE",
    "SynthPatch",
    "adsr_envelope",
    "encode_pcm24",
    "generate_oscillator",
    "midi_to_hz",
    "mix_into_buffer",
    "pan_mono_to_stereo",
    "peak_normalize",
    "read_wav_24bit_stereo",
    "render_drum_hit",
    "render_synth_note",
    "soft_clip_limiter",
    "state_variable_filter",
    "stereo_chorus",
    "tempo_sync_delay",
    "write_wav_24bit_stereo",
]
