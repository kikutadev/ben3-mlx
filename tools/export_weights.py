"""Export original BEN3 safetensors into strict native MLX NHWC layout."""
import argparse
from pathlib import Path
import hashlib
import json
import mlx.core as mx
from mlx.utils import tree_flatten
from ben3_mlx import BEN3Model,load_weights,REPO,REVISION

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--precision",choices=["fp32","fp16"],required=True)
    a=p.parse_args()
    if a.output.exists():
        p.error("output already exists")
    if a.output.suffix!=".safetensors":
        p.error("output must end in .safetensors")
    dtype=mx.float32 if a.precision=="fp32" else mx.float16
    model=load_weights(BEN3Model(),a.checkpoint,dtype)
    weights={k:mx.contiguous(v) for k,v in tree_flatten(model.parameters())}
    mx.eval(weights)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    mx.save_safetensors(a.output,weights,metadata={
        "format":"mlx","ben3_layout":"mlx-nhwc-v1","precision":a.precision,
    })
    # Verify the serialized native weights strictly round-trip.
    loaded=load_weights(BEN3Model(),a.output,dtype)
    other=dict(tree_flatten(loaded.parameters()))
    assert weights.keys()==other.keys()
    assert all(bool(mx.all(v==other[k]).item()) for k,v in weights.items())
    with a.output.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else None
    print(json.dumps({"file":a.output.name,"bytes":a.output.stat().st_size,
                      "tensors":len(weights),"sha256":digest}))
if __name__=="__main__":main()
