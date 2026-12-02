"""Checks that the Vulkan conv shaders are compiled, current and wired.

The numeric part of the proof lives in tests/test_conv_kernels.cpp (ctest):
it reproduces the shader index math and compares it bit-exactly with the
scalar convolution. This test covers the parts a Python run can see: the
shaders must compile and validate with glslc/spirv-val, the generated header
must match the sources byte for byte, and the backend/runtime must actually
use the depthwise and tiled entry points.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER_DIR = ROOT / "backends" / "vulkan" / "shaders"
HEADER = ROOT / "backends" / "vulkan" / "generated" / "shaders_spv.h"

def glslc_candidates() -> list[Path]:
    candidates: list[Path] = []
    env = os.environ.get("GLSLC")
    if env:
        candidates.append(Path(env))
    ndk_home = os.environ.get("ANDROID_NDK_HOME")
    if ndk_home:
        candidates.append(Path(ndk_home) / "shader-tools" / "windows-x86_64" / "glslc.exe")
    # SDK roots from the environment or local.properties, then the newest NDK
    sdks: list[Path] = []
    for key in ("ANDROID_SDK_ROOT", "ANDROID_HOME"):
        if os.environ.get(key):
            sdks.append(Path(os.environ[key]))
    props = ROOT / "local.properties"
    if props.is_file():
        for line in props.read_text(encoding="utf-8").splitlines():
            if line.startswith("sdk.dir="):
                sdks.append(Path(line.split("=", 1)[1].replace("\\", "/")))
    for sdk in sdks:
        candidates.extend(sorted((sdk / "ndk").glob("*/shader-tools/windows-x86_64/glslc.exe"),
                                 reverse=True))
    return candidates


GLSLC_CANDIDATES = glslc_candidates()


def glslc_available() -> bool:
    if any(p.is_file() for p in GLSLC_CANDIDATES):
        return True
    try:
        subprocess.run(["glslc", "--version"], capture_output=True, check=False)
        return True
    except OSError:
        return False


class VulkanConvShaderTests(unittest.TestCase):
    def test_depthwise_and_tiled_shaders_exist(self) -> None:
        self.assertTrue((SHADER_DIR / "conv2d_depthwise_f32.comp").is_file())
        self.assertTrue((SHADER_DIR / "conv2d_f32_tiled.comp").is_file())

    def test_shaders_compile_and_header_is_current(self) -> None:
        if not glslc_available():
            self.skipTest("glslc/spirv-val not installed; shader compile check skipped")
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "compile_shaders.py"), "--check"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("validate and match the header", res.stdout)

    def test_header_carries_both_kernels(self) -> None:
        header = HEADER.read_text(encoding="utf-8")
        self.assertIn("kShader_conv2d_depthwise_f32", header)
        self.assertIn("kShader_conv2d_f32_tiled", header)

    def test_backend_and_runtime_use_the_depthwise_path(self) -> None:
        backend = (ROOT / "backends" / "vulkan" / "src" / "vulkan_backend.cpp").read_text(
            encoding="utf-8"
        )
        runtime = (ROOT / "runtime" / "src" / "onnx_runtime.cpp").read_text(encoding="utf-8")
        self.assertIn("graph_conv_depthwise", backend)
        self.assertIn("KernelId::Conv2DDepthwise", backend)
        self.assertIn("graph_conv_depthwise", runtime)
        # Depthwise must be decided before the group==1 general branch.
        self.assertLess(
            runtime.index("const bool depthwise"),
            runtime.index("} else if (group == 1 && dh == 1 && dw == 1 && graph_pads_ok"),
        )

    def test_tiling_uses_four_pixels_per_invocation(self) -> None:
        shader = (SHADER_DIR / "conv2d_f32_tiled.comp").read_text(encoding="utf-8")
        header = (ROOT / "backends" / "vulkan" / "include" / "exynova" / "vulkan_backend.h").read_text(
            encoding="utf-8"
        )
        self.assertIn("(pc.W_out + 3u) / 4u", shader)
        self.assertIn("kPixelsPerTile = 4u", header)


if __name__ == "__main__":
    unittest.main()
