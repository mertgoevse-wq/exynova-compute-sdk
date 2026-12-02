from exynova_compile.onnx_bridge import load_onnx
from exynova_compile.device_plan import build_device_plan

model = load_onnx("local_artifacts/models/mobilenetv2-7.onnx")
plan = build_device_plan(model, batch=8)
nodes = plan.nodes
for n in nodes[-4:]:
    print(n.op_type, n.inputs, n.outputs, getattr(n, "attrs", None))
print("tensors:")
for name in [nodes[-1].inputs[0], nodes[-1].inputs[1], nodes[-1].outputs[0]]:
    t = plan.tensors.get(name)
    print(" ", name, t)
