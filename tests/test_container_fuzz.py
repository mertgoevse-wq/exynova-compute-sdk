"""Deterministic fuzzing tests for the .exyllm v4 container reader."""

from __future__ import annotations

import random
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from compiler.exynova_compile.container import (
    DIGEST_SIZE,
    HEADER,
    HEADER_SIZE,
    MAGIC,
    SECTION,
    SECTION_SIZE,
    ContainerError,
    read_container,
)
from compiler.exynova_compile.pipeline import compile_model
from tests.test_compiler_compile import build_tiny_hf


class ContainerFuzzTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="exynova_container_fuzz_"))
        hf = build_tiny_hf(cls.tmp / "tiny_hf")
        cls.valid_path = cls.tmp / "valid.exyllm"
        compile_model(hf, cls.valid_path, quant="q4_0", target="sm-a566b")
        cls.valid_bytes = cls.valid_path.read_bytes()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_fuzz_read_container_1000_mutations_only_container_error(self) -> None:
        rng = random.Random(20261202)
        base = self.valid_bytes
        fuzz_file = self.tmp / "fuzz_case.exyllm"

        (
            _magic,
            version,
            flags,
            manifest_len,
            section_count,
            payload_offset,
            r0,
            r1,
            r2,
        ) = HEADER.unpack(base[:HEADER_SIZE])
        table_start = HEADER_SIZE + manifest_len

        categories = (
            "bad_magic",
            "bad_version",
            "bad_manifest_len",
            "bad_section_count",
            "bad_payload_offset",
            "bad_section_bounds",
            "bad_crc32",
            "bad_utf8_manifest",
            "bad_json_manifest",
            "truncated",
            "random_bytes_flip",
        )

        cases_run = 0
        for case_idx in range(1000):
            cat = categories[case_idx % len(categories)]
            buf = bytearray(base)

            if cat == "bad_magic":
                buf[0:4] = rng.randbytes(4)
                if buf[0:4] == MAGIC:
                    buf[0] ^= 0xFF
            elif cat == "bad_version":
                bad_ver = rng.choice([0, 1, 2, 3, 5, 99, 0xFFFFFFFF])
                struct.pack_into("<I", buf, 4, bad_ver)
            elif cat == "bad_manifest_len":
                bad_mlen = rng.choice(
                    [0, 1, manifest_len + 100, 8 * 1024 * 1024 + 1, 0xFFFFFFFF]
                )
                struct.pack_into("<I", buf, 12, bad_mlen)
            elif cat == "bad_section_count":
                bad_cnt = rng.choice([65, 128, 0xFFFFFFFF, section_count + 50])
                struct.pack_into("<I", buf, 16, bad_cnt)
            elif cat == "bad_payload_offset":
                bad_poff = rng.choice(
                    [
                        0,
                        HEADER_SIZE,
                        table_start + section_count * SECTION_SIZE - 1,
                        len(buf) - DIGEST_SIZE + 1,
                        0xFFFFFFFFFFFFFFFF,
                    ]
                )
                struct.pack_into("<Q", buf, 20, bad_poff)
            elif cat == "bad_section_bounds":
                if section_count > 0:
                    sec_idx = rng.randrange(section_count)
                    sec_pos = table_start + sec_idx * SECTION_SIZE
                    name_b, off, length, crc, res = SECTION.unpack(
                        buf[sec_pos : sec_pos + SECTION_SIZE]
                    )
                    mode = rng.randrange(4)
                    if mode == 0:
                        off = max(0, payload_offset - rng.randint(1, 32))
                    elif mode == 1:
                        off = len(buf)
                    elif mode == 2:
                        length = len(buf) * 2 + 17
                    else:
                        off = 0xFFFFFFFFFFFFFF00
                        length = 0x200
                    buf[sec_pos : sec_pos + SECTION_SIZE] = SECTION.pack(
                        name_b, off, length, crc, res
                    )
            elif cat == "bad_crc32":
                if section_count > 0:
                    sec_idx = rng.randrange(section_count)
                    sec_pos = table_start + sec_idx * SECTION_SIZE
                    name_b, off, length, crc, res = SECTION.unpack(
                        buf[sec_pos : sec_pos + SECTION_SIZE]
                    )
                    crc ^= rng.randint(1, 0xFFFFFFFF)
                    buf[sec_pos : sec_pos + SECTION_SIZE] = SECTION.pack(
                        name_b, off, length, crc, res
                    )
            elif cat == "bad_utf8_manifest":
                m_off = HEADER_SIZE + rng.randrange(max(1, manifest_len))
                buf[m_off : min(len(buf), m_off + 3)] = b"\xff\xfe\x80"
            elif cat == "bad_json_manifest":
                replacement = rng.choice(
                    [
                        b"{not valid json",
                        b"[1, 2, 3]",
                        b"12345",
                        b"null",
                        b"[" * 2000 + b"]" * 2000,
                    ]
                )
                if len(replacement) <= manifest_len:
                    buf[HEADER_SIZE : HEADER_SIZE + len(replacement)] = replacement
                    buf[HEADER_SIZE + len(replacement) : HEADER_SIZE + manifest_len] = b" " * (
                        manifest_len - len(replacement)
                    )
                else:
                    # Shorten to truncated invalid JSON within manifest_len
                    buf[HEADER_SIZE : HEADER_SIZE + min(16, manifest_len)] = b'{"bad": [[[['[:min(16, manifest_len)]
            elif cat == "truncated":
                cut = rng.choice(
                    [
                        0,
                        1,
                        HEADER_SIZE - 1,
                        HEADER_SIZE + DIGEST_SIZE - 1,
                        HEADER_SIZE + manifest_len // 2,
                        table_start + SECTION_SIZE // 2,
                        payload_offset + 10,
                        len(buf) - 1,
                    ]
                )
                buf = buf[: max(0, min(cut, len(buf) - 1))]
            elif cat == "random_bytes_flip":
                n_flips = rng.randint(1, 8)
                for _ in range(n_flips):
                    pos = rng.randrange(len(buf))
                    buf[pos] ^= rng.randint(1, 255)

            fuzz_file.write_bytes(bytes(buf))
            try:
                info = read_container(fuzz_file, verify=True)
            except ContainerError:
                cases_run += 1
                continue
            except Exception as exc:  # pragma: no cover - must fail loudly on non-ContainerError
                self.fail(
                    f"case {case_idx} ({cat}) raised {type(exc).__name__} instead of ContainerError: {exc}"
                )

            # If read_container returned a ContainerInfo (e.g., CRC32 or SHA-256 tamper),
            # integrity verification must flag it as unverified and read_section must only
            # raise ContainerError on corrupted sections.
            self.assertFalse(
                info.verified,
                msg=f"case {case_idx} ({cat}) unexpectedly verified cleanly",
            )
            self.assertTrue(info.problems)
            for sec in info.sections:
                try:
                    _ = info.read_section(sec.name)
                except ContainerError:
                    pass
                except Exception as exc:  # pragma: no cover
                    self.fail(
                        f"case {case_idx} ({cat}) read_section({sec.name!r}) raised {type(exc).__name__}: {exc}"
                    )
            cases_run += 1

        self.assertEqual(cases_run, 1000)


if __name__ == "__main__":
    unittest.main()
