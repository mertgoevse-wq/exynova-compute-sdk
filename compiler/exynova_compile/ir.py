"""ExyNova compiler IR.

The IR describes a decoder-only transformer as a typed graph.  It is deliberately
small (seven op kinds) because the ExyNova runtime library exposes a fixed
kernel set; the compiler's job is to map a foreign model onto that set, verify
shapes, fuse what the kernels fuse, choose quantization, and produce an
execution plan.

The IR is *not* a toy: every weight tensor of the source model is represented
with its real shape, every activation is shape-checked against the runtime
semantics (GQA, RoPE, RMSNorm, SwiGLU), and the plan is derived from the graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from .quant import QuantKind, QuantPolicy


def _token_count(act: Tensor) -> int:
    n = 1
    for dim in act.shape[:-1]:
        n *= int(dim)
    return n


def _matvec_flops(act: Tensor, weight: Tensor) -> int:
    return 2 * _token_count(act) * int(weight.shape[-1]) * int(weight.shape[-2])


class Op(str, Enum):
    EMBED = "embed"
    RMSNORM = "rmsnorm"
    LINEAR = "linear"
    ROPE = "rope"
    ATTENTION = "attention"
    GATED_ATTENTION = "gated_attention"
    GATED_DELTANET = "gated_deltanet"
    SWIGLU = "swiglu"
    SILU_MUL = "silu_mul"
    ADD = "add"
    LM_HEAD = "lm_head"


class DType(str, Enum):
    F32 = "f32"
    F16 = "f16"
    QUANT = "quant"


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]
    dtype: DType = DType.F32
    quant: QuantKind | None = None
    role: str = "activation"  # weight | norm | activation | token
    # Actual bytes the runtime will hold for this tensor (post quantization).
    nbytes: int = 0
    source: str = ""

    @property
    def elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n


@dataclass
class Node:
    node_id: int
    op: Op
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    layer: int = -1
    attrs: dict[str, object] = field(default_factory=dict)
    backend: str = "CPU_NEON"
    kernel: str = ""
    flops: int = 0


@dataclass
class Graph:
    name: str
    tensors: dict[str, Tensor] = field(default_factory=dict)
    nodes: list[Node] = field(default_factory=list)
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()

    def add_tensor(self, tensor: Tensor) -> Tensor:
        if tensor.name in self.tensors:
            raise ValueError(f"duplicate tensor {tensor.name!r}")
        self.tensors[tensor.name] = tensor
        return tensor

    def add_node(
        self,
        op: Op,
        name: str,
        inputs: Iterable[str],
        outputs: Iterable[str],
        *,
        layer: int = -1,
        attrs: dict[str, object] | None = None,
    ) -> Node:
        node = Node(
            node_id=len(self.nodes),
            op=op,
            name=name,
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            layer=layer,
            attrs=dict(attrs or {}),
        )
        self.nodes.append(node)
        return node

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        """Validate tensor references and decoder shape semantics.

        Raises ``ValueError`` with a precise message; a compiler must never emit
        a container it has not shape-checked.
        """
        seen: set[str] = set()
        for name in self.inputs:
            if name not in self.tensors:
                raise ValueError(f"graph input {name!r} has no tensor")
            seen.add(name)
        for node in self.nodes:
            for src in node.inputs:
                if src not in self.tensors:
                    raise ValueError(f"{node.name}: missing input tensor {src!r}")
                if src not in seen and self.tensors[src].role == "activation":
                    raise ValueError(f"{node.name}: input {src!r} is used before it is produced")
            for dst in node.outputs:
                if dst not in self.tensors:
                    raise ValueError(f"{node.name}: missing output tensor {dst!r}")
                if dst in seen:
                    raise ValueError(f"{node.name}: output {dst!r} produced twice")
                seen.add(dst)
            self._check_node(node)

    def _check_node(self, node: Node) -> None:
        ins = [self.tensors[n] for n in node.inputs]
        outs = [self.tensors[n] for n in node.outputs]
        if node.op is Op.LINEAR:
            if len(ins) < 2 or len(outs) != 1:
                raise ValueError(f"{node.name}: linear needs activation+weight -> output")
            act, w = ins[0], ins[1]
            rows, cols = w.shape[-2], w.shape[-1]
            if act.shape[-1] != cols:
                raise ValueError(
                    f"{node.name}: activation dim {act.shape[-1]} != weight cols {cols}"
                )
            if outs[0].shape[-1] != rows:
                raise ValueError(
                    f"{node.name}: output dim {outs[0].shape[-1]} != weight rows {rows}"
                )
        elif node.op is Op.SWIGLU:
            if len(ins) != 4 or len(outs) != 1:
                raise ValueError(f"{node.name}: swiglu needs activation+gate+up+down -> output")
            act, gate_w, up_w, down_w = ins
            if gate_w.shape != up_w.shape:
                raise ValueError(f"{node.name}: gate {gate_w.shape} and up {up_w.shape} differ")
            if gate_w.shape[-1] != act.shape[-1]:
                raise ValueError(f"{node.name}: gate cols {gate_w.shape[-1]} != act dim {act.shape[-1]}")
            # gate/up: [hidden, dim]; down: [dim, hidden]
            if down_w.shape[-1] != gate_w.shape[-2]:
                raise ValueError(
                    f"{node.name}: down cols {down_w.shape[-1]} != hidden {gate_w.shape[-2]}"
                )
            if outs[0].shape[-1] != down_w.shape[-2]:
                raise ValueError(f"{node.name}: swiglu output mismatch")
        elif node.op is Op.SILU_MUL:
            if len(ins) != 2 or len(outs) != 1:
                raise ValueError(f"{node.name}: silu_mul needs two inputs")
            if ins[0].shape != ins[1].shape:
                raise ValueError(f"{node.name}: silu_mul shape mismatch")
        elif node.op is Op.RMSNORM:
            if len(ins) < 2:
                raise ValueError(f"{node.name}: rmsnorm needs activation+weight")
            if ins[0].shape[-1] != ins[1].shape[-1]:
                raise ValueError(f"{node.name}: rmsnorm weight shape mismatch")
        elif node.op in (Op.ATTENTION, Op.GATED_ATTENTION):
            if len(ins) != 1 or len(outs) != 1:
                raise ValueError(f"{node.name}: attention is stateful (q/k/v cache)")
            attrs = node.attrs
            heads = int(attrs["heads"])
            kv_heads = int(attrs["kv_heads"])
            head_dim = int(attrs["head_dim"])
            if heads % kv_heads != 0:
                raise ValueError(f"{node.name}: heads {heads} not divisible by kv_heads {kv_heads}")
            valid_in_widths = (heads * head_dim, 2 * heads * head_dim) if node.op is Op.GATED_ATTENTION else (heads * head_dim,)
            if ins[0].shape[-1] not in valid_in_widths:
                raise ValueError(f"{node.name}: q width {ins[0].shape[-1]} != heads*head_dim")
            if outs[0].shape[-1] != heads * head_dim:
                raise ValueError(f"{node.name}: attention output width mismatch")
        elif node.op is Op.GATED_DELTANET:
            if len(ins) != 1 or len(outs) != 1:
                raise ValueError(f"{node.name}: gated_deltanet needs qkv input -> output")
            attrs = node.attrs
            k_heads = int(attrs["linear_num_key_heads"])
            v_heads = int(attrs["linear_num_value_heads"])
            k_dim = int(attrs["linear_key_head_dim"])
            v_dim = int(attrs["linear_value_head_dim"])
            conv_k = int(attrs.get("linear_conv_kernel_dim", 4))
            if k_heads <= 0 or v_heads <= 0 or k_dim <= 0 or v_dim <= 0 or conv_k <= 0:
                raise ValueError(f"{node.name}: invalid gated_deltanet dimensions")
            if v_heads % k_heads != 0:
                raise ValueError(f"{node.name}: v_heads {v_heads} not divisible by k_heads {k_heads}")
            expected_in = 2 * k_heads * k_dim + v_heads * v_dim
            expected_out = v_heads * v_dim
            if ins[0].shape[-1] != expected_in:
                raise ValueError(f"{node.name}: qkv width {ins[0].shape[-1]} != {expected_in}")
            if outs[0].shape[-1] != expected_out:
                raise ValueError(f"{node.name}: gated_deltanet output {outs[0].shape[-1]} != {expected_out}")
        elif node.op is Op.ROPE:
            attrs = node.attrs
            w_expected = int(attrs["heads"]) * int(attrs["head_dim"])
            valid_widths = (w_expected, 2 * w_expected) if attrs.get("gated_q") else (w_expected,)
            if ins[0].shape[-1] not in valid_widths:
                raise ValueError(f"{node.name}: rope width mismatch")
        elif node.op is Op.EMBED:
            if ins[0].shape[0] != outs[0].shape[0]:
                raise ValueError(f"{node.name}: embedding vocab mismatch")

    # ------------------------------------------------------------------- passes
    def dead_code_elimination(self) -> int:
        live: set[str] = set(self.outputs)
        keep: list[Node] = []
        for node in reversed(self.nodes):
            if any(out in live for out in node.outputs):
                keep.append(node)
                live.update(node.inputs)
        keep.reverse()
        removed = len(self.nodes) - len(keep)
        self.nodes = [
            Node(
                node_id=i,
                op=n.op,
                name=n.name,
                inputs=n.inputs,
                outputs=n.outputs,
                layer=n.layer,
                attrs=dict(n.attrs),
                backend=n.backend,
                kernel=n.kernel,
            )
            for i, n in enumerate(keep)
        ]
        used = {t for n in self.nodes for t in (*n.inputs, *n.outputs)} | set(self.outputs)
        self.tensors = {k: v for k, v in self.tensors.items() if k in used}
        return removed

    def fuse_swiglu(self) -> int:
        """Fold (gate linear, up linear, silu*mul, down linear) into one SWIGLU.

        The runtime already executes gate/up as one batched matvec and fuses the
        activation; modelling that in the IR makes the plan and FLOP count
        reflect what actually runs.
        """
        fused = 0
        producer = {n.outputs[0]: n for n in self.nodes if len(n.outputs) == 1}
        replace: dict[int, Node] = {}
        drop: set[int] = set()
        for node in self.nodes:
            if node.op is not Op.LINEAR or node.attrs.get("activation") != "silu_mul":
                continue
            act_name = node.inputs[0]
            mul = producer.get(act_name)
            if mul is None or mul.op is not Op.SILU_MUL:
                continue
            gate_lin = producer.get(mul.inputs[0])
            up_lin = producer.get(mul.inputs[1])
            if not gate_lin or not up_lin:
                continue
            if gate_lin.op is not Op.LINEAR or up_lin.op is not Op.LINEAR:
                continue
            # fused node consumes the original activation plus the three weights
            fused_node = Node(
                node_id=node.node_id,
                op=Op.SWIGLU,
                name=node.name.replace("mlp_down", "mlp"),
                inputs=(gate_lin.inputs[0], gate_lin.inputs[1], up_lin.inputs[1], node.inputs[1]),
                outputs=node.outputs,
                layer=node.layer,
                attrs={"fused": "gate_up_silu_mul", "hidden_dim": gate_lin.inputs[1]},
            )
            replace[node.node_id] = fused_node
            drop.update({gate_lin.node_id, up_lin.node_id, mul.node_id})
            fused += 1

        if not fused:
            return 0
        new_nodes: list[Node] = []
        for node in self.nodes:
            if node.node_id in drop:
                continue
            new_nodes.append(replace.get(node.node_id, node))
        for i, n in enumerate(new_nodes):
            n.node_id = i
        self.nodes = new_nodes
        # Remove now-unused activation tensors produced by the folded nodes.
        used = {t for n in new_nodes for t in (*n.inputs, *n.outputs)} | set(self.outputs)
        self.tensors = {k: v for k, v in self.tensors.items() if k in used}
        return fused

    def annotate_quantization(self, policy: QuantPolicy) -> None:
        for t in self.tensors.values():
            if t.role in ("weight", "norm", "embedding", "lm_head", "bias"):
                t.quant = policy.quant_for_tensor(t.name, t.role)

    def estimate_flops(self) -> int:
        """Per-token FLOPs of the weight matvecs plus one-position attention.

        A linear layer costs ``2 * tokens * in_features * out_features``.  The
        graph is compiled for one token, so ``tokens`` is the product of all
        activation dimensions except the feature axis.  Attention adds
        ``4 * heads * head_dim`` for one query against one KV position; the
        growing KV-cache cost is not modelled as a fixed per-token number.
        """
        total = 0
        for node in self.nodes:
            if node.op is Op.LINEAR:
                act, w = self.tensors[node.inputs[0]], self.tensors[node.inputs[1]]
                node.flops = _matvec_flops(act, w)
            elif node.op is Op.SWIGLU:
                act, gate_w, up_w, down_w = (self.tensors[n] for n in node.inputs[:4])
                tokens = _token_count(act)
                node.flops = tokens * (
                    2 * gate_w.shape[-1] * gate_w.shape[-2]  # gate
                    + 2 * up_w.shape[-1] * up_w.shape[-2]  # up
                    + 2 * down_w.shape[-1] * down_w.shape[-2]  # down
                )
            elif node.op is Op.LM_HEAD:
                act, w = self.tensors[node.inputs[0]], self.tensors[node.inputs[1]]
                node.flops = _matvec_flops(act, w)
            elif node.op in (Op.ATTENTION, Op.GATED_ATTENTION):
                # One query token against one key/value position (QK + AV).
                heads = int(node.attrs["heads"])
                head_dim = int(node.attrs["head_dim"])
                node.flops = 4 * heads * head_dim
                if node.op is Op.GATED_ATTENTION and node.attrs.get("attn_output_gate"):
                    node.flops += heads * head_dim
            elif node.op is Op.GATED_DELTANET:
                k_heads = int(node.attrs["linear_num_key_heads"])
                v_heads = int(node.attrs["linear_num_value_heads"])
                k_dim = int(node.attrs["linear_key_head_dim"])
                v_dim = int(node.attrs["linear_value_head_dim"])
                conv_k = int(node.attrs.get("linear_conv_kernel_dim", 4))
                conv_ch = 2 * k_heads * k_dim + v_heads * v_dim
                node.flops = 2 * conv_ch * conv_k + 6 * v_heads * k_dim * v_dim
            total += node.flops
        return total

    def state_memory_summary(self, seq_len: int = 2048) -> dict[str, int]:
        """Track O(1) recurrent DeltaNet state memory vs full-attention KV-cache."""
        n_lin = 0
        n_full = 0
        deltanet_elems = 0
        conv_elems = 0
        kv_bytes_per_tok = 0
        for node in self.nodes:
            if node.op is Op.GATED_DELTANET:
                n_lin += 1
                k_heads = int(node.attrs["linear_num_key_heads"])
                v_heads = int(node.attrs["linear_num_value_heads"])
                k_dim = int(node.attrs["linear_key_head_dim"])
                v_dim = int(node.attrs["linear_value_head_dim"])
                conv_k = int(node.attrs.get("linear_conv_kernel_dim", 4))
                deltanet_elems += v_heads * k_dim * v_dim
                conv_elems += (2 * k_heads * k_dim + v_heads * v_dim) * max(0, conv_k - 1)
            elif node.op in (Op.ATTENTION, Op.GATED_ATTENTION):
                n_full += 1
                kv_heads = int(node.attrs["kv_heads"])
                head_dim = int(node.attrs["head_dim"])
                kv_bytes_per_tok += kv_heads * head_dim * 2 * 4
        deltanet_bytes = deltanet_elems * 4
        conv_bytes = conv_elems * 4
        return {
            "n_linear_layers": n_lin,
            "n_full_attention_layers": n_full,
            "deltanet_state_elements": deltanet_elems,
            "deltanet_state_bytes": deltanet_bytes,
            "conv_state_bytes": conv_bytes,
            "recurrent_o1_state_bytes": deltanet_bytes + conv_bytes,
            "kv_cache_bytes_per_token": kv_bytes_per_tok,
            "total_state_bytes_at_seq": deltanet_bytes + conv_bytes + kv_bytes_per_tok * seq_len,
        }

    def weight_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values() if t.role in ("weight", "norm", "embedding", "lm_head"))

    def summary(self) -> dict[str, object]:
        ops: dict[str, int] = {}
        for n in self.nodes:
            ops[n.op.value] = ops.get(n.op.value, 0) + 1
        out: dict[str, object] = {
            "name": self.name,
            "tensors": len(self.tensors),
            "nodes": len(self.nodes),
            "ops": ops,
            "weight_bytes": self.weight_bytes(),
            "per_token_flops": self.estimate_flops(),
        }
        mem = self.state_memory_summary()
        if mem["n_linear_layers"] > 0:
            out["state_memory"] = mem
        return out
