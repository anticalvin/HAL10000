from pathlib import Path
import shutil
from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer
root=Path("code-output")
src=root/"browser"/"onnx"
graphs=list(src.glob("*.onnx"))
if len(graphs)!=1:
    raise RuntimeError("Expected one merged decoder graph; inspect export before publishing")
q=MatMul4BitsQuantizer(model=load_model_with_shape_infer(graphs[0]),block_size=32,is_symmetric=True)
q.process()
q.model.save_model_to_file(str(src/"model_q4.onnx"),True)
for p in (root/"merged").iterdir():
    if p.suffix in (".json",".txt",".model",".jinja"):
        shutil.copy2(p,root/"browser"/p.name)
print("Candidate only: browser inference and independent audit required before promotion")
