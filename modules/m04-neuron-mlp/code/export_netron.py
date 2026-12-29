"""export_netron.py — ekspor MLP kecil ke ONNX lalu buka di Netron (M04).

Butuh paket onnx dan onnxscript: exporter bawaan torch >= 2.9 memakai torch.export (dynamo=True).
Tidak ada training. Jalankan:  python export_netron.py   lalu   netron mlp_m04.onnx
"""
import os

import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 3)).eval()
x = torch.randn(2, 4)

torch.onnx.export(
    model, (x,), "mlp_m04.onnx",
    input_names=["x"], output_names=["logits"],
    dynamic_shapes=({0: "batch"},),            # dimensi batch dibuat dinamis
    external_data=False,                       # bobot kecil: simpan di satu berkas saja
)
print("berkas: mlp_m04.onnx", os.path.getsize("mlp_m04.onnx"), "byte")

import onnx  # noqa: E402

m = onnx.load("mlp_m04.onnx")
onnx.checker.check_model(m)
print("opset:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
print("node:", [n.op_type for n in m.graph.node])
g = m.graph.node[0]
print("node pertama:", g.op_type, list(g.input), {a.name: onnx.helper.get_attribute_value(a) for a in g.attribute})
print("initializer:", [(t.name, list(t.dims)) for t in m.graph.initializer])
print("input:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("Buka:  netron mlp_m04.onnx   (atau seret berkas ke https://netron.app)")
