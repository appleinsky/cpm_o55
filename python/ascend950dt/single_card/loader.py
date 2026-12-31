import gc
import json
import sys
import types
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file


def build(base):
    pkg = types.ModuleType("minicpmo_local")
    pkg.__path__ = [base]
    sys.modules["minicpmo_local"] = pkg
    from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
    from minicpmo_local.modeling_minicpmo import MiniCPMO

    cfg = MiniCPMOConfig.from_pretrained(base)
    cfg._name_or_path = base
    cfg.init_vision = cfg.init_audio = cfg.init_tts = True
    cfg._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        model = MiniCPMO(cfg)
    sd = {}
    root = Path(base).resolve()
    index = json.loads(
        (root / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    shards = sorted(set(index["weight_map"].values()))
    for shard in shards:
        path = (root / shard).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Shard outside model directory")
        for k, v in load_file(str(path), device="cpu").items():
            t = v.to(
                device="npu:0",
                dtype=torch.bfloat16 if v.is_floating_point() else v.dtype,
            )
            sd[k] = t
        torch.npu.synchronize()
        print("shard", shard, round(torch.npu.memory_allocated() / 2**30, 2))
    info = model.load_state_dict(sd, strict=False, assign=True)
    print("load_state", str(info)[:500])
    del sd
    gc.collect()
    for name, param in model.named_parameters():
        if param.is_meta:
            raise RuntimeError("missing: " + name)
    model = model.to("npu:0").eval()
    return model
