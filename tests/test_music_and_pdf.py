"""Unit tests for ExyNova pure-Python + NumPy music and PDF 1.4 generators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import unittest
import wave
import xml.etree.ElementTree as ET

import numpy as np

from tools.music import (
    BIT_DEPTH,
    CHANNELS,
    SAMPLE_RATE,
    MidiFile,
    adsr_envelope,
    compose_track,
    decode_vlq,
    encode_vlq,
    generate_oscillator,
    infer_style_from_prompt,
    inspect_smf_bytes,
    peak_normalize,
    read_wav_24bit_stereo,
    render_drum_hit,
    soft_clip_limiter,
    state_variable_filter,
    stereo_chorus,
    tempo_sync_delay,
    write_wav_24bit_stereo,
)
from tools.pdf_doc import generate_pdf, markdown_to_pdf


def _verify_pdf_structure(pdf_bytes: bytes) -> dict[str, object]:
    """Validate PDF 1.4 header, xref byte offsets, object headers, and EOF."""
    if not pdf_bytes.startswith(b"%PDF-1.4"):
        raise AssertionError("Missing %PDF-1.4 header")
    if not pdf_bytes.rstrip().endswith(b"%%EOF"):
        raise AssertionError("Missing %%EOF trailer")

    m_start = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", pdf_bytes)
    if not m_start:
        raise AssertionError("Missing or malformed startxref")
    xref_pos = int(m_start.group(1))
    if pdf_bytes[xref_pos : xref_pos + 4] != b"xref":
        raise AssertionError(f"startxref offset {xref_pos} does not point to xref")

    xref_block = pdf_bytes[xref_pos : m_start.start()].decode("ascii")
    lines = [ln for ln in xref_block.splitlines() if ln.strip()]
    header_parts = lines[1].split()
    total_entries = int(header_parts[1])
    entry_lines = lines[2 : 2 + total_entries]
    if len(entry_lines) != total_entries:
        raise AssertionError(f"Expected {total_entries} xref entries, found {len(entry_lines)}")

    for obj_id, entry in enumerate(entry_lines):
        offset_str, gen_str, flag = entry.split()
        offset = int(offset_str)
        if obj_id == 0:
            if flag != "f" or gen_str != "65535":
                raise AssertionError(f"Invalid free entry 0 in xref: {entry!r}")
        else:
            if flag != "n":
                raise AssertionError(f"Expected active entry 'n' for obj {obj_id}")
            expected_prefix = f"{obj_id} 0 obj".encode("ascii")
            if not pdf_bytes[offset : offset + len(expected_prefix)] == expected_prefix:
                raise AssertionError(f"xref offset {offset} for obj {obj_id} mismatch")

    m_count = re.search(rb"/Type\s*/Pages\b.*?/Count\s+(\d+)", pdf_bytes, flags=re.DOTALL)
    page_count = int(m_count.group(1)) if m_count else 0
    return {
        "xref_offset": xref_pos,
        "object_count": total_entries - 1,
        "page_count": page_count,
    }


class MusicEngineTests(unittest.TestCase):
    def test_midi_vlq_and_smf_format1(self):
        for val in (0, 1, 127, 128, 16383, 16384, 0x0FFFFFFF):
            encoded = encode_vlq(val)
            decoded, next_pos = decode_vlq(encoded)
            self.assertEqual(decoded, val)
            self.assertEqual(next_pos, len(encoded))

        midi = MidiFile(bpm=120.0, time_signature=(4, 4), title="Unit Test SMF")
        tr1 = midi.add_track("Lead", channel=0, program=81)
        tr1.add_note(pitch=69, start_tick=0, duration_tick=480, velocity=100)
        tr1.add_note(pitch=72, start_tick=480, duration_tick=480, velocity=95)
        raw = midi.to_bytes()

        self.assertTrue(raw.startswith(b"MThd"))
        self.assertIn(b"MTrk", raw)
        info = inspect_smf_bytes(raw)
        self.assertEqual(info["format"], 1)
        self.assertEqual(info["num_tracks"], 2)
        self.assertEqual(info["ticks_per_quarter"], 480)
        self.assertTrue(all(t["has_end_of_track"] for t in info["tracks"]))
        self.assertGreater(info["tracks"][1]["length"], 12)

    def test_synth_dsp_and_24bit_wav_roundtrip(self):
        for wf in ("sine", "saw", "square", "triangle"):
            sig = generate_oscillator(wf, freq_hz=220.0, num_samples=4410)
            self.assertEqual(sig.shape, (4410,))
            self.assertTrue(np.all(np.isfinite(sig)))
            self.assertGreater(float(np.sqrt(np.mean(sig**2))), 0.2)

        ss = generate_oscillator("supersaw", freq_hz=220.0, num_samples=4410)
        self.assertEqual(ss.shape, (4410, 2))
        self.assertTrue(np.all(np.isfinite(ss)))

        env = adsr_envelope(gate_samples=4410, sample_rate=SAMPLE_RATE, attack_s=0.02, decay_s=0.03, sustain=0.5, release_s=0.04)
        self.assertAlmostEqual(float(env[0]), 0.0, places=4)
        self.assertAlmostEqual(float(np.max(env)), 1.0, places=2)
        self.assertLess(float(env[-1]), 1e-4)

        # Low-pass SVF should strongly attenuate 8 kHz relative to 150 Hz.
        low_tone = generate_oscillator("sine", 150.0, 8820)
        high_tone = generate_oscillator("sine", 8000.0, 8820)
        low_filt = state_variable_filter(low_tone, cutoff_hz=500.0, resonance_q=1.0)
        high_filt = state_variable_filter(high_tone, cutoff_hz=500.0, resonance_q=1.0)
        self.assertGreater(float(np.sqrt(np.mean(low_filt**2))), 0.6)
        self.assertLess(float(np.sqrt(np.mean(high_filt**2))), 0.05)

        for drum in ("kick", "snare", "hihat", "open_hihat", "clap"):
            hit = render_drum_hit(drum, velocity=0.9)
            self.assertEqual(hit.ndim, 2)
            self.assertEqual(hit.shape[1], 2)
            self.assertTrue(np.all(np.isfinite(hit)))
            self.assertGreater(float(np.sqrt(np.mean(hit**2))), 0.01)

        stereo = np.column_stack([low_tone, low_tone]) * 0.5
        chorused = stereo_chorus(stereo)
        delayed = tempo_sync_delay(chorused, bpm=120.0)
        limited = soft_clip_limiter(delayed, drive=1.2, ceiling=0.95)
        normed = peak_normalize(limited, target_db=-1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "test_24bit.wav"
            write_wav_24bit_stereo(wav_path, normed, sample_rate=SAMPLE_RATE)
            raw_hdr = wav_path.read_bytes()[:12]
            self.assertEqual(raw_hdr[:4], b"RIFF")
            self.assertEqual(raw_hdr[8:12], b"WAVE")

            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), CHANNELS)
                self.assertEqual(wf.getsampwidth(), BIT_DEPTH // 8)
                self.assertEqual(wf.getframerate(), SAMPLE_RATE)
                self.assertEqual(wf.getnframes(), normed.shape[0])

            loaded, sr = read_wav_24bit_stereo(wav_path)
            self.assertEqual(sr, SAMPLE_RATE)
            self.assertEqual(loaded.shape, normed.shape)
            self.assertTrue(np.allclose(loaded, normed, atol=1e-5))

    def test_arranger_compose_track_end_to_end(self):
        self.assertEqual(infer_style_from_prompt("ethereal deep space calm pad"), "ambient")
        self.assertEqual(infer_style_from_prompt("dark acid cyberpunk club rave"), "techno")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "track_out"
            result = compose_track(
                prompt="Midnight neon synthwave drive over rainy highway",
                style="synthwave",
                bpm=120.0,
                key="Am",
                bars=2,
                out_dir=out_dir,
                stems=True,
            )

            midi_path: Path = result["midi_path"]
            wav_path: Path = result["wav_path"]
            svg_path: Path = result["svg_path"]
            manifest_path: Path = result["manifest_path"]

            self.assertTrue(midi_path.is_file())
            self.assertTrue(wav_path.is_file())
            self.assertTrue(svg_path.is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(set(result["stems"].keys()), {"chords", "bass", "arp", "lead", "drums"})
            for stem_p in result["stems"].values():
                self.assertTrue(stem_p.is_file())

            # Verify .mid
            midi_bytes = midi_path.read_bytes()
            smf_info = inspect_smf_bytes(midi_bytes)
            self.assertEqual(smf_info["format"], 1)
            self.assertEqual(smf_info["num_tracks"], 6)  # Conductor + 5 instrument tracks
            self.assertTrue(all(t["length"] > 10 for t in smf_info["tracks"][1:]))

            # Verify .wav: 2 bars * 4 beats @ 120 BPM = exactly 4.0 seconds
            raw_wav_hdr = wav_path.read_bytes()[:12]
            self.assertEqual(raw_wav_hdr[:4], b"RIFF")
            self.assertEqual(raw_wav_hdr[8:12], b"WAVE")
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 2)
                self.assertEqual(wf.getsampwidth(), 3)
                self.assertEqual(wf.getframerate(), 44100)
                self.assertEqual(wf.getnframes(), 44100 * 4)

            samples, sr = read_wav_24bit_stereo(wav_path)
            self.assertEqual(sr, 44100)
            self.assertTrue(np.all(np.isfinite(samples)))
            rms = float(np.sqrt(np.mean(samples**2)))
            self.assertGreater(rms, 0.05)

            # Verify .svg valid XML + piano roll + waveform
            svg_text = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_text)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("#0b1020", svg_text)
            self.assertIn("<polygon", svg_text)
            self.assertIn("<rect", svg_text)

            # Verify manifest.json and sha256 hashes
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["sample_rate"], 44100)
            self.assertEqual(manifest["channels"], 2)
            self.assertEqual(manifest["bit_depth"], 24)
            self.assertAlmostEqual(manifest["duration_s"], 4.0, places=5)
            self.assertEqual(manifest["bpm"], 120.0)
            self.assertEqual(manifest["key"], "A minor")
            self.assertEqual(manifest["track_count"], 5)
            for fname, digest in manifest["sha256"].items():
                actual = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
                self.assertEqual(digest, actual)


class PdfGeneratorTests(unittest.TestCase):
    def test_generate_pdf_multipage_with_tables_and_code(self):
        long_para = (
            "ExyNova compiles neural graphs across heterogeneous Android SoC targets "
            "using Vulkan compute shaders and deterministic verification harnesses. "
        ) * 14

        sections = [
            {
                "heading": "1. Architecture Overview",
                "level": 1,
                "body": [long_para, long_para],
                "bullets": [
                    "Pure-Python PDF 1.4 writer with zero GPL/AGPL dependencies.",
                    "Validates xref byte offsets, Helvetica/Courier metrics, and page footers.",
                ],
            },
            {
                "heading": "2. Kernel Dispatch Example",
                "level": 2,
                "code": (
                    "def dispatch_matvec(rows: int, cols: int) -> dict:\n"
                    "    # Ensure safe bounds (rows * cols) & escaped chars: (a\\b)\n"
                    "    return {'workgroups_x': (rows + 63) // 64, 'cols': cols}\n"
                ),
                "language": "python",
            },
            {
                "heading": "3. Benchmark Summary",
                "level": 2,
                "body": long_para,
                "table": {
                    "headers": ["Backend", "Precision", "Throughput (tok/s)", "Status"],
                    "rows": [
                        ["Xclipse 540 Vulkan", "FP16 / Q4_0", "24.8", "Hardware Verified"],
                        ["CPU Reference", "FP32", "4.1", "Host Tested"],
                        ["Exynos NPU ENN", "INT8", "TBD", "Reverse Engineering"],
                    ]
                    * 8,
                },
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "exynova_report.pdf"
            generate_pdf(
                title="ExyNova Multimodal Runtime Report",
                sections=sections,
                out_path=pdf_path,
                author="ExyNova Studio",
            )
            pdf_bytes = pdf_path.read_bytes()
            meta = _verify_pdf_structure(pdf_bytes)
            self.assertGreaterEqual(meta["page_count"], 2)
            self.assertIn(b"/Helvetica", pdf_bytes)
            self.assertIn(b"/Courier", pdf_bytes)
            self.assertIn(b"(ExyNova Multimodal Runtime Report)", pdf_bytes)
            self.assertIn(b"(Xclipse 540 Vulkan)", pdf_bytes)
            self.assertIn(b"(Page 1 of ", pdf_bytes)
            self.assertIn(b"(Page 2 of ", pdf_bytes)

    def test_markdown_to_pdf(self):
        md_doc = (
            "# ExyNova Audio & Report Pipeline\n\n"
            "This document describes the **zero-GPL** synthesis & PDF pipeline.\n\n"
            "## Key Capabilities\n\n"
            "- Standard MIDI File Format 1 (`MThd` / `MTrk`)\n"
            "- 24-bit 44.1 kHz Stereo PCM WAV synthesis\n"
            "- Pure-Python `%PDF-1.4` report export\n\n"
            "> Note: Every artifact is verified with deterministic unit tests.\n\n"
            "| Artifact | Format | Verification |\n"
            "| --- | --- | --- |\n"
            "| Audio | 24-bit WAV | RMS > 0 & finite |\n"
            "| Score | SMF Format 1 | MThd + MTrk chunks |\n"
            "| Report | PDF 1.4 | Valid xref + EOF |\n\n"
            "```python\n"
            "from tools.music import compose_track\n"
            "res = compose_track('neon midnight', bars=4, out_dir='out')\n"
            "```\n\n"
            + ("Additional verification paragraph confirming multi-page wrapping behavior. " * 45)
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "markdown_report.pdf"
            markdown_to_pdf(md_doc, out_path=pdf_path)
            pdf_bytes = pdf_path.read_bytes()
            meta = _verify_pdf_structure(pdf_bytes)
            self.assertGreaterEqual(meta["page_count"], 2)
            self.assertIn(b"(ExyNova Audio & Report Pipeline)", pdf_bytes)
            self.assertIn(b"(Standard MIDI File Format 1 \\(MThd / MTrk\\))", pdf_bytes)
            self.assertIn(b"(24-bit WAV)", pdf_bytes)
            self.assertIn(b"(from tools.music import compose_track)", pdf_bytes)


if __name__ == "__main__":
    unittest.main()
