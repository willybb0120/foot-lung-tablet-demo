"""把兩個 PyTorch 權重轉成網頁用的檔案。

用法：
    python tools/convert_models.py best_model_phase1_foot.pth lung_regression_student.pth docs/models/

產生：
    unet_foot_fp16.onnx   整腳 UNet（1 通道灰階 ÷255 輸入，1 通道 logit 輸出），fp16 權重、fp32 輸入輸出
    lung_student.json     蒸餾 MLP 權重與正規化參數（網頁直接計算）
    lung_student.onnx     同上的 ONNX 版本

權重以 weights_only=True 載入，不會執行檔案內的程式碼。
需要：torch、onnx、onnxruntime、onnxconverter-common、numpy
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxconverter_common import float16

sys.path.insert(0, str(Path(__file__).parent))
from model_defs import LungStudentRegressor, UNet  # noqa: E402

foot_pth, student_pth, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

# ---- 整腳 UNet
sd = torch.load(foot_pth, map_location="cpu", weights_only=True)
unet = UNet(n_channels=sd["inc.double_conv.0.weight"].shape[1], n_classes=sd["outc.conv.weight"].shape[0])
unet.load_state_dict(sd, strict=True)
unet.eval()
dummy = torch.rand(1, 1, 336, 448)
fp32_path = out / "unet_foot_fp32.onnx"
torch.onnx.export(unet, dummy, fp32_path, input_names=["image"], output_names=["logits"],
                  dynamic_axes={"image": {0: "n", 2: "h", 3: "w"}, "logits": {0: "n", 2: "h", 3: "w"}},
                  opset_version=17, dynamo=False)
m16 = float16.convert_float_to_float16(onnx.load(fp32_path), keep_io_types=True)
onnx.save(m16, out / "unet_foot_fp16.onnx")
fp32_path.unlink()
with torch.no_grad():
    ref = unet(dummy).numpy() > 0
got = ort.InferenceSession(str(out / "unet_foot_fp16.onnx")).run(None, {"image": dummy.numpy()})[0] > 0
print("UNet fp16 vs PyTorch mask agreement:", float((ref == got).mean()))

# ---- 蒸餾 MLP
ck = torch.load(student_pth, map_location="cpu", weights_only=True)
mlp = LungStudentRegressor(**ck["model_config"])
mlp.load_state_dict(ck["model_state_dict"], strict=False)  # 正規化參數在下面填入
for k in ["x_mean", "x_std", "y_mean", "y_std"]:
    getattr(mlp, k).copy_(ck[k].float().reshape(-1))
mlp.eval()
x = torch.rand(4, ck["model_config"]["input_size"]) * mlp.x_std + mlp.x_mean
torch.onnx.export(mlp, x, out / "lung_student.onnx", input_names=["features"], output_names=["fev1_fvc"],
                  dynamic_axes={"features": {0: "n"}, "fev1_fvc": {0: "n"}}, opset_version=17, dynamo=False)
meta = {
    "feature_names": ck["feature_names"], "target_names": ck["target_names"],
    "activation_assumed": "relu",
    "x_mean": ck["x_mean"].tolist(), "x_std": ck["x_std"].tolist(),
    "y_mean": ck["y_mean"].tolist(), "y_std": ck["y_std"].tolist(),
    "layers": [{"W": mlp.network[i].weight.tolist(), "b": mlp.network[i].bias.tolist()} for i in (0, 2, 4)],
    "validation_metrics": ck.get("validation_metrics"),
}
(out / "lung_student.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
with torch.no_grad():
    diff = np.abs(mlp(x).numpy() - ort.InferenceSession(str(out / "lung_student.onnx")).run(None, {"features": x.numpy()})[0]).max()
print("MLP ONNX max abs diff:", float(diff))
