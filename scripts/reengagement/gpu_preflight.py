"""Check exact evaluator CUDA compatibility before allocating the physics world."""
import json
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
from holoboxing.evaluation.runtime.onnx_device import create_device_session, verify_cuda_execution

failed = False
for name in sys.argv[1:]:
    try:
        session=create_device_session(name,runtime_stream=False)
        session.run(None,{"obs":np.zeros((1,1097),np.float32)})
        verify_cuda_execution(session)
        print("CUDA_PASS",name,flush=True)
    except Exception as error:
        failed = True
        print("CUDA_FAIL",name,str(error),flush=True)
        # Diagnostic only: identify unsupported nodes, never use this for matches.
        options=ort.SessionOptions()
        options.intra_op_num_threads=options.inter_op_num_threads=1
        options.enable_profiling=True
        options.profile_file_prefix="/tmp/diagnostic"
        session=ort.InferenceSession(name,options,providers=["CUDAExecutionProvider","CPUExecutionProvider"])
        session.run(None,{"obs":np.zeros((1,1097),np.float32)})
        rows=json.loads(Path(session.end_profiling()).read_text())
        print("CPU_NODES",json.dumps([{k:r.get(k) for k in ("name","args")}
            for r in rows if r.get("args",{}).get("provider")=="CPUExecutionProvider"]),flush=True)
    del session
sys.exit(1 if failed else 0)
