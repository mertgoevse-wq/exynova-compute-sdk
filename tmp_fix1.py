import re

# --- runtime: reject asymmetric pads for the Vulkan graph conv, label conv kind
p = 'runtime/src/onnx_runtime.cpp'
s = open(p, encoding='utf-8').read()
old = '''                const uint32_t c_in = ins[0]->dims[1];
                const uint32_t c_out = ins[1]->dims[0];'''
new = '''                const uint32_t c_in = ins[0]->dims[1];
                const uint32_t c_out = ins[1]->dims[0];
                // Both conv shaders take a single pad value per axis. A model
                // with asymmetric pads would need a different output size, so
                // it stays on the CPU reference instead of writing past the
                // buffer.
                const bool graph_pads_ok =
                    node.attr_or(kAttrPads, 0, 0) == node.attr_or(kAttrPads, 2, 0) &&
                    node.attr_or(kAttrPads, 1, 0) == node.attr_or(kAttrPads, 3, 0);'''
assert old in s
s = s.replace(old, new, 1)
s = s.replace('if (depthwise && dh == 1 && dw == 1 && graph_open_ok()) {',
              'if (depthwise && dh == 1 && dw == 1 && graph_pads_ok && graph_open_ok()) {', 1)
s = s.replace('} else if (group == 1 && dh == 1 && dw == 1 && graph_open_ok()) {',
              '} else if (group == 1 && dh == 1 && dw == 1 && graph_pads_ok && graph_open_ok()) {', 1)

old_fb = '''            stats->fallbacks.push_back("node " + std::to_string(ni) + " " +
                                       op_code_name(node.op) + " ran on CPU (" +
                                       node.outputs[0] + ")");'''
new_fb = '''            std::string label = op_code_name(node.op);
            if (node.op == kOpConv && ins.size() >= 2 && ins[0]->dims.size() == 4 &&
                ins[1]->dims.size() == 4) {
                const int64_t fallback_group = static_cast<int64_t>(node.attr_or(kAttrGroup, 0, 1));
                const uint32_t fallback_c_in = ins[0]->dims[1];
                if (fallback_group > 1) {
                    label += static_cast<uint32_t>(fallback_group) == fallback_c_in &&
                                     ins[1]->dims[0] == fallback_c_in
                                 ? "(depthwise)"
                                 : "(group=" + std::to_string(fallback_group) + ")";
                }
            }
            stats->fallbacks.push_back("node " + std::to_string(ni) + " " + label +
                                       " ran on CPU (" + node.outputs[0] + ")");'''
assert old_fb in s
s = s.replace(old_fb, new_fb, 1)
open(p, 'w', encoding='utf-8').write(s)

# --- onnx_exec: one source for the numpy op set
p = 'compiler/exynova_compile/onnx_exec.py'
s = open(p, encoding='utf-8').read()
assert '_OPS = {' in s
s = s.replace('_OPS = {', '_HANDLERS = {', 1)
old_tail = 'SUPPORTED_OPS = frozenset(_OPS)'
new_tail = '''# The set of executable ops lives in onnx_ops; this table may not drift from it.
_missing_handlers = NUMPY_EXECUTOR_OPS - set(_HANDLERS)
_extra_handlers = set(_HANDLERS) - NUMPY_EXECUTOR_OPS
if _missing_handlers or _extra_handlers:
    raise RuntimeError(
        "onnx_exec handlers disagree with onnx_ops.NUMPY_EXECUTOR_OPS: "
        f"missing={sorted(_missing_handlers)} extra={sorted(_extra_handlers)}"
    )
_OPS = {name: _HANDLERS[name] for name in NUMPY_EXECUTOR_OPS}
SUPPORTED_OPS = frozenset(_OPS)'''
assert old_tail in s
s = s.replace(old_tail, new_tail, 1)
# add the import next to the other project imports
m = re.search(r'^from \.onnx_ops import[^\n]*$', s, re.M)
if m:
    if 'NUMPY_EXECUTOR_OPS' not in m.group(0):
        s = s.replace(m.group(0), m.group(0) + ', NUMPY_EXECUTOR_OPS', 1)
else:
    m2 = re.search(r'^from \.onnx_bridge import[^\n]*$', s, re.M)
    assert m2
    s = s.replace(m2.group(0), m2.group(0) + '\nfrom .onnx_ops import NUMPY_EXECUTOR_OPS', 1)
open(p, 'w', encoding='utf-8').write(s)
print('runtime + onnx_exec patched')
