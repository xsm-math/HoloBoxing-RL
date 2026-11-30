"""Bounded high-level re-engagement and explicit synthetic lateral opponents."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import compose, helper
import onnxruntime as ort
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "upstream/HoloMotion"))
from holoboxing.evaluation.runtime.model_contract import CONTRACT, check_contract, sha256
from holoboxing.evaluation.runtime.policy_output import sanitize_target_pose
from holoboxing.evaluation.runtime.upper import neutral_observation


class Reengagement(nn.Module):
    def __init__(self, mode="repair", yaw=0.12, lateral=0.035):
        super().__init__()
        self.mode, self.yaw, self.lateral = mode, yaw, lateral

    def forward(self, obs, reference):
        # Current self axes are in H; opponent points and output poses are in P.
        x, z = obs[:, 978:981], obs[:, 981:984]
        y = torch.stack((z[:, 1]*x[:, 2]-z[:, 2]*x[:, 1],
                         z[:, 2]*x[:, 0]-z[:, 0]*x[:, 2],
                         z[:, 0]*x[:, 1]-z[:, 1]*x[:, 0]), dim=-1)
        hp = torch.stack((x, y, z), dim=-1)
        other = torch.matmul(hp, obs[:, 1080:1083, None]).squeeze(-1)
        radius = other[:, :2].square().sum(-1).clamp_min(1e-6).sqrt()
        cosine = (other[:, 0] / radius).clamp(-1, 1)
        gate = ((0.94 - cosine) / 0.60).clamp(0, 1)
        direction = torch.where(other[:, 1] >= 0, torch.ones_like(radius), -torch.ones_like(radius))
        angle = self.yaw * gate * direction
        horizon = obs.new_tensor([0.2, 0.4, 0.6, 0.8, 1.0])[None]
        angle = angle[:, None] * horizon
        c, s = angle.cos(), angle.sin()
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        rh = torch.stack((c,-s,zero,s,c,zero,zero,zero,one), -1).reshape(-1,5,3,3)
        rp = hp.transpose(-1,-2)[:,None] @ rh @ hp[:,None]
        points = reference.reshape(-1,5,5,9)
        vectors = points.reshape(-1,5,5,3,3)
        rotated = torch.matmul(rp[:,:,None,None], vectors.unsqueeze(-1)).squeeze(-1)
        # The public contract fixes batch=1. Static reshape avoids CPU-only
        # int64 shape Slice/Concat nodes in the official ORT CUDA runtime.
        rotated = rotated.reshape(1,5,5,9)
        if self.mode == "repair":
            dx = torch.zeros_like(radius)
            dy = self.lateral * gate * (other[:,1] / radius).clamp(-1,1)
        else:
            sign = {"left": 1.0, "right": -1.0, "switch": 1.0}[self.mode]
            phase = ((60 - obs[:,1095]) * (2*np.pi/8)).sin() if self.mode == "switch" else torch.ones_like(radius)
            dx = -other[:,1] / radius * self.lateral * sign * phase
            dy = other[:,0] / radius * self.lateral * sign * phase
        delta_h = torch.stack((dx,dy,torch.zeros_like(dx)), -1)
        delta_p = torch.matmul(hp.transpose(-1,-2),delta_h.unsqueeze(-1)).squeeze(-1)
        positions = rotated[...,:3] + horizon[:,:,None,None] * delta_p[:,None,None,:]
        result = torch.cat((positions,rotated[...,3:]),-1)
        if self.mode == "repair":
            # Identity is exact inside the front cone, including tilted bodies.
            result = torch.where((gate > 0)[:,None,None,None], result, points)
        return result.reshape(1,225)


def export(source, destination, module, probes):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_suffix(".head.onnx")
    torch.onnx.export(module, (torch.from_numpy(probes[0]), torch.zeros(1,225)), temporary,
                      input_names=["obs","reference"], output_names=["target_pose"],
                      opset_version=17, dynamo=False)
    base = compose.add_prefix(onnx.load(source), "base/")
    head = compose.add_prefix(onnx.load(temporary), "repair/")
    rename = {base.graph.input[0].name:"obs", "repair/obs":"obs",
              "repair/reference":base.graph.output[0].name, "repair/target_pose":"target_pose"}
    nodes = list(base.graph.node) + list(head.graph.node)
    for node in nodes:
        for values in (node.input,node.output):
            for i,name in enumerate(values):
                values[i] = rename.get(name,name)
    graph = helper.make_graph(nodes,"bounded_reengagement",
        [helper.make_tensor_value_info("obs",onnx.TensorProto.FLOAT,[1,1097])],
        [helper.make_tensor_value_info("target_pose",onnx.TensorProto.FLOAT,[1,225])],
        initializer=list(base.graph.initializer)+list(head.graph.initializer))
    model = helper.make_model(graph,ir_version=base.ir_version,opset_imports=list(base.opset_import))
    helper.set_model_props(model,{"policy_contract":CONTRACT,"source_sha256":sha256(source)})
    onnx.checker.check_model(model,full_check=True)
    check_contract(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    original = ort.InferenceSession(str(source),options,providers=["CPUExecutionProvider"])
    candidate = ort.InferenceSession(model.SerializeToString(),options,providers=["CPUExecutionProvider"])
    maximum, identical = 0., 0
    for obs in probes:
        ref = original.run(None,{"obs":obs})[0]
        actual = candidate.run(None,{"obs":obs})[0]
        with torch.no_grad():
            expected = module(torch.from_numpy(obs),torch.from_numpy(ref)).numpy()
        np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=0)
        maximum = max(maximum,float(abs(actual-expected).max()))
        _, repairs = sanitize_target_pose(actual)
        if any(repairs.values()):
            raise ValueError(f"Output repairs required: {repairs}")
        if module.mode == "repair" and np.array_equal(actual,ref):
            identical += 1
    if module.mode == "repair" and not identical:
        raise ValueError("No front-cone identity cases")
    onnx.save(model,destination)
    temporary.unlink()
    return {"path":str(destination),"sha256":sha256(destination),"source_sha256":sha256(source),
            "mode":module.mode,"yaw_limit_rad":module.yaw,"lateral_limit_m":module.lateral,
            "probes":len(probes),"identity_cases":identical,"max_export_error":maximum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    neutral = neutral_observation()
    probes = []
    for angle in np.linspace(-np.pi,np.pi,37):
        for radius in (0.4,0.7,1.2,2.0):
            obs = neutral.copy()
            other = obs[:,1080:1095].reshape(1,5,3)
            other[:,:,:2] += np.array([radius*np.cos(angle),radius*np.sin(angle)],np.float32)-other[:,0:1,:2]
            probes.append(obs)
    records = [export(ROOT/"models/model3/model3.onnx",args.output/"candidate.onnx",Reengagement(),probes)]
    for mode in ("left","right","switch"):
        records.append(export(ROOT/"models/league-final/holoboxing.onnx",
                              args.output/f"pool/{mode}.onnx",Reengagement(mode,0.08,0.055),probes))
    (args.output/"build.json").write_text(json.dumps(records,indent=2)+"\n")
    print(json.dumps(records),flush=True)


if __name__ == "__main__":
    main()
