from pathlib import Path

# ---------- backend: skip output uploads, add counters ----------
p = Path('backends/vulkan/src/vulkan_backend.cpp')
s = p.read_text(encoding='utf-8')

old = '''    bool graph_ensure(const void* host, VkDeviceSize bytes, bool constant, std::string* err) {
        auto it = graph_buffers.find(host);
        if (it != graph_buffers.end() && it->second.bytes >= bytes) {
            GraphEntry& e = it->second;
            if (!constant && !e.written) {'''
new = '''    bool graph_ensure(const void* host, VkDeviceSize bytes, bool constant, std::string* err,
                      bool upload = true) {
        auto it = graph_buffers.find(host);
        if (it != graph_buffers.end() && it->second.bytes >= bytes) {
            GraphEntry& e = it->second;
            if (!constant && !e.written && upload) {
                graph_upload_bytes += bytes;'''
assert old in s
s = s.replace(old, new, 1)

old = '''        if (constant) {
            std::memcpy(e.buf.mapped, host, static_cast<size_t>(bytes));'''
new = '''        if (constant) {
            graph_upload_bytes += bytes;
            std::memcpy(e.buf.mapped, host, static_cast<size_t>(bytes));'''
assert old in s
s = s.replace(old, new, 1)

old = '''        } else {
            std::memcpy(e.buf.mapped, host, static_cast<size_t>(bytes));'''
new = '''        } else if (upload) {
            graph_upload_bytes += bytes;
            std::memcpy(e.buf.mapped, host, static_cast<size_t>(bytes));'''
assert old in s
s = s.replace(old, new, 1)

# `if (!constant && !e.written)` opened a block; the closing brace still balances.
old = '''    double graph_record_ms = 0.0;
    double graph_readback_ms = 0.0;'''
new = '''    double graph_record_ms = 0.0;
    double graph_readback_ms = 0.0;
    uint64_t graph_upload_bytes = 0;
    uint32_t graph_set_updates = 0;'''
assert old in s
s = s.replace(old, new, 1)

old = '''    for (uint32_t i = 0; i < n; ++i) {
            if (!graph_ensure(hosts[i], sizes[i], constants && constants[i], err)) return false;
        }'''
new = '''    for (uint32_t i = 0; i < n; ++i) {
            // The last binding is the output of every graph kernel; its buffer is
            // fully overwritten, so uploading the host contents is wasted work.
            const bool upload = (i + 1 != n);
            if (!graph_ensure(hosts[i], sizes[i], constants && constants[i], err, upload))
                return false;
        }'''
assert old in s
s = s.replace(old, new, 1)

old = '''            vkUpdateDescriptorSets(device, n, writes.data(), 0, nullptr);
            cached.set = desc_set;'''
new = '''            vkUpdateDescriptorSets(device, n, writes.data(), 0, nullptr);
            ++graph_set_updates;
            cached.set = desc_set;'''
assert old in s
s = s.replace(old, new, 1)

old = '''    d.graph_allocs = 0;
    d.graph_record_ms = 0.0;
    d.graph_readback_ms = 0.0;'''
new = '''    d.graph_allocs = 0;
    d.graph_record_ms = 0.0;
    d.graph_readback_ms = 0.0;
    d.graph_upload_bytes = 0;
    d.graph_set_updates = 0;'''
assert old in s
s = s.replace(old, new, 1)

old = '''                     "[graph] submit %.2f ms allocs %u spare %zu record %.2f read %.2f begin %.2f\\n",
                     d.graph_last_ms, d.graph_allocs, d.graph_spare.size(), d.graph_record_ms,
                     d.graph_readback_ms, d.graph_begin_ms);'''
new = '''                     "[graph] submit %.2f ms allocs %u spare %zu record %.2f read %.2f begin %.2f "
                     "sets %u up %.1f MB\\n",
                     d.graph_last_ms, d.graph_allocs, d.graph_spare.size(), d.graph_record_ms,
                     d.graph_readback_ms, d.graph_begin_ms, d.graph_set_updates,
                     static_cast<double>(d.graph_upload_bytes) / (1024.0 * 1024.0));'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding='utf-8')

# ---------- bench: median + samples ----------
p = Path('runtime/include/exynova/onnx_runtime.h')
s = p.read_text(encoding='utf-8')
m = s.index('struct BenchModeResult')
seg = s[m:m + 1200]
print('--- BenchModeResult snippet ---')
print('\n'.join(seg.splitlines()[:30]))
