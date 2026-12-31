import os, sys, time, json, ctypes, struct, gc, types, subprocess, argparse
from pathlib import Path
if __name__ == "__main__":
    sys.path.insert(0, "/workspace/minicpmo55_950dt")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
torch.set_num_threads(4)
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False

from safetensors.torch import load_file
from t2w_loader import load_flow_model, load_hift_model

MODEL_DIR   = "/workspace/wyh/models/MiniCPM-o-5_5"
KERNEL_DIR = Path("/workspace/minicpmo55_950dt/cce")

def get_npu_temp(dev_id=0):
    try:
        out = subprocess.check_output(f"npu-smi info -t temp -i {dev_id}", shell=True).decode()
        for line in out.splitlines():
            if "Temperature" in line:
                return int(line.split(":")[-1].strip())
    except Exception:
        pass
    return -1

class CubeHiF8Linear(nn.Module):
    def __init__(self, weight_bf16: torch.Tensor, bias_bf16: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("w_hif8", torch_npu.npu_dtype_cast(weight_bf16.detach().transpose(0, 1).contiguous(), torch_npu.hifloat8).contiguous())
        self.register_buffer("one_sc", torch.ones(1, dtype=torch.float32, device=weight_bf16.device))
        self.bias = bias_bf16.detach().contiguous() if bias_bf16 is not None else None
        self.out_features = weight_bf16.shape[0]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape[:-1]
        xh = torch_npu.npu_dtype_cast(x.reshape(-1, x.shape[-1]), torch_npu.hifloat8)
        out = torch_npu.npu_quant_matmul(xh, self.w_hif8, scale=self.one_sc, output_dtype=torch.bfloat16,
                                         x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        if self.bias is not None: out = out + self.bias
        return out.view(*sh, self.out_features)

class OmniEngine950DT:
    def __init__(self, dev_id=0, b_max=144, *, model_dir=MODEL_DIR, kernel_dir=KERNEL_DIR, max_seq=256):
        self.dev_id = dev_id
        self.B_MAX = b_max
        self.MAX_SEQ = max_seq
        torch.npu.set_device(dev_id)
        self.device = torch.device(f"npu:{dev_id}")
        dev = self.device

        pkg = types.ModuleType("minicpmo_local"); pkg.__path__ = [str(model_dir)]; sys.modules["minicpmo_local"] = pkg
        from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
        from minicpmo_local.modeling_minicpmo import MiniCPMO

        t0 = time.perf_counter()
        cfg = MiniCPMOConfig.from_pretrained(str(model_dir))
        cfg.init_vision = True; cfg.init_audio = True; cfg.init_tts = True
        cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = MiniCPMO(cfg)
        index = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
        sd = {}
        for sh in sorted(set(index.values())):
            for k, v in load_file(os.path.join(model_dir, sh), device="cpu").items():
                sd[k] = v.to(device=dev, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
        model.load_state_dict(sd, strict=False, assign=True)
        for name, buf in list(model.named_buffers()):
            if buf.device.type == "meta":
                parts = name.split("."); mod = model
                for p in parts[:-1]: mod = getattr(mod, p)
                mod.register_buffer(parts[-1], torch.zeros_like(buf, device=dev), persistent=False)
        for name, m in model.named_modules():
            if hasattr(m, "inv_freq"):
                if hasattr(m, "rope_init_fn"):
                    inv_freq, attn_sc = m.rope_init_fn(m.config, device=dev)
                    m.register_buffer("inv_freq", inv_freq, persistent=False); m.attention_scaling = attn_sc
                else:
                    dim = m.inv_freq.numel() * 2
                    base = float(model.llm.config.rope_parameters.get("rope_theta", 10000000.0)) if name.startswith("llm.") and hasattr(model.llm.config, "rope_parameters") else getattr(m, "base", 10000.0)
                    m.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=dev) / dim)), persistent=False)
        del sd; gc.collect(); torch.npu.synchronize()
        model.eval()
        self.model = model; self.llm = model.llm.eval(); self.tts = model.tts.eval()

        # Stage 1: VPM Batched SDPA + CubeHiF8 (950DT Roofline Winner!)
        targets = [layer.self_attn for layer in model.vpm.encoder.layers]
        if hasattr(model.vpm, "vit_merger") and hasattr(model.vpm.vit_merger, "self_attn"):
            targets.append(model.vpm.vit_merger.self_attn)
        for attn in targets:
            orig_fwd = attn.forward
            def make_fast_fwd(mod, fallback):
                def fast_fwd(hidden_states, cu_seqlens, max_seqlen, attention_mask=None, **kwargs):
                    if hidden_states.shape[0] == 1 and cu_seqlens is not None and cu_seqlens.numel() >= 2:
                        B_win = cu_seqlens.numel() - 1; total_L = hidden_states.shape[1]
                        if total_L % B_win == 0:
                            L = total_L // B_win; H = mod.num_heads; Dh = mod.head_dim
                            q = mod.q_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                            k = mod.k_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                            v = mod.v_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                            out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=mod.scaling)
                            return mod.out_proj(out.transpose(1, 2).reshape(1, total_L, H * Dh)), None
                    return fallback(hidden_states, cu_seqlens, max_seqlen, attention_mask=attention_mask, **kwargs)
                return fast_fwd
            attn.forward = make_fast_fwd(attn, orig_fwd)
        for layer in model.vpm.encoder.layers:
            for parent, attr in [(layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"), (layer.self_attn, "v_proj"),
                                 (layer.self_attn, "out_proj"), (layer.mlp, "fc1"), (layer.mlp, "fc2")]:
                m = getattr(parent, attr)
                setattr(parent, attr, CubeHiF8Linear(m.weight, m.bias))

        self._init_omok(dev, max(b_max, 64), Path(kernel_dir))

        # Stage 4: sglang-omni Streaming Prompt-Cached Flow + HiFT
        vocoder = Path(model_dir) / "assets" / "token2wav_causal_vocoder"
        self.flow = load_flow_model(vocoder, device=dev, dtype=torch.bfloat16)
        self.hift = load_hift_model(vocoder, device=dev)
        for m in self.flow.decoder.estimator.modules():
            if hasattr(m, "enable_fused_qkv"): m.enable_fused_qkv()
        with torch.inference_mode():
            torch.manual_seed(99)
            pt28 = torch.randint(0, 6561, (1, 28), dtype=torch.long, device=dev)
            pm50 = torch.randn(1, 50, 80, dtype=torch.bfloat16, device=dev)
            self.spk_base = torch.randn(1, 192, dtype=torch.bfloat16, device=dev)
            self.base_cache_10 = self.flow.setup_cache(pt28, pm50, self.spk_base, n_timesteps=10)
            self.base_cache_5  = self.flow.setup_cache(pt28, pm50, self.spk_base, n_timesteps=5)
        torch.npu.synchronize()
        self.steady_hbm_gb = torch.npu.memory_allocated() / (1024**3)
        print(f"[NPU{dev_id}] Ready in {time.perf_counter()-t0:.1f}s | HBM={self.steady_hbm_gb:.2f} GB / 96.0 GB | Temp={get_npu_temp(dev_id)} C", flush=True)

    def _init_omok(self, dev, b_max, kernel_dir):
        # Scratch rows must satisfy Cube padding. State strides instead use
        # B_MAX, so a long-running single stream need not allocate 64 KV slots.
        # Stage 2: Single-Copy Native Cube HiF8 Thinker 40L (32-AIC BM=64 OMOK + CGDR)
        def to_hif8(t): return torch_npu.npu_dtype_cast(t.detach().contiguous(), torch_npu.hifloat8).contiguous()
        self.think_keep = []; self.think_meta = []; desc_bytes = bytearray()
        gdn_cnt = 0; fa_cnt = 0
        with torch.inference_mode():
            for layer in self.llm.model.layers:
                is_fa = 1 if hasattr(layer, "self_attn") else 0
                sub_idx = fa_cnt if is_fa else gdn_cnt
                if is_fa: fa_cnt += 1
                else: gdn_cnt += 1
                norm_in_f = (1.0 + layer.input_layernorm.weight.detach().float()).contiguous()
                norm_post_f = (1.0 + layer.post_attention_layernorm.weight.detach().float()).contiguous()
                norm_in_b = norm_in_f.to(torch.bfloat16).contiguous()
                norm_post_b = norm_post_f.to(torch.bfloat16).contiguous()
                self.think_keep.extend([norm_in_f, norm_post_f, norm_in_b, norm_post_b])
                if not is_fa:
                    la = layer.linear_attn
                    W_in_h = to_hif8(torch.cat([la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_a.weight, la.in_proj_b.weight], dim=0))
                    W_out_h = to_hif8(la.out_proj.weight)
                    conv_w_omok = la.conv1d.weight.detach().squeeze(1).transpose(0, 1).float().contiguous()
                    conv_w_pf = la.conv1d.weight.detach().contiguous()
                    A_neg_exp = (-la.A_log.detach().float().exp()).contiguous()
                    dt_bias = la.dt_bias.detach().float().contiguous()
                    gdn_norm_w = la.norm.weight.detach().float().contiguous()
                    gdn_norm_b = la.norm.weight.detach().contiguous()
                    la.in_proj_qkv = la.in_proj_z = la.in_proj_a = la.in_proj_b = la.out_proj = None
                    self.think_keep.extend([W_in_h, W_out_h, conv_w_omok, conv_w_pf, A_neg_exp, dt_bias, gdn_norm_w, gdn_norm_b])
                    q_norm_ptr = k_norm_ptr = 0
                    conv_ptr, A_ptr, dt_ptr, gnw_ptr = conv_w_omok.data_ptr(), A_neg_exp.data_ptr(), dt_bias.data_ptr(), gdn_norm_w.data_ptr()
                    meta = {"is_fa": False, "sub_idx": sub_idx, "W_in_t": W_in_h.transpose(0, 1), "W_out_t": W_out_h.transpose(0, 1),
                            "conv_w_pf": conv_w_pf, "A_neg_exp": A_neg_exp, "dt_bias": dt_bias, "gdn_norm_b": gdn_norm_b,
                            "norm_in_b": norm_in_b, "norm_post_b": norm_post_b}
                else:
                    sa = layer.self_attn
                    W_in_h = to_hif8(torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0))
                    W_out_h = to_hif8(sa.o_proj.weight)
                    q_norm_f = (1.0 + sa.q_norm.weight.detach().float()).contiguous()
                    k_norm_f = (1.0 + sa.k_norm.weight.detach().float()).contiguous()
                    q_norm_b = q_norm_f.to(torch.bfloat16).contiguous(); k_norm_b = k_norm_f.to(torch.bfloat16).contiguous()
                    sa.q_proj = sa.k_proj = sa.v_proj = sa.o_proj = None
                    self.think_keep.extend([W_in_h, W_out_h, q_norm_f, k_norm_f, q_norm_b, k_norm_b])
                    q_norm_ptr, k_norm_ptr = q_norm_f.data_ptr(), k_norm_f.data_ptr()
                    conv_ptr = A_ptr = dt_ptr = gnw_ptr = 0
                    meta = {"is_fa": True, "sub_idx": sub_idx, "W_in_t": W_in_h.transpose(0, 1), "W_out_t": W_out_h.transpose(0, 1),
                            "q_norm_b": q_norm_b, "k_norm_b": k_norm_b, "norm_in_b": norm_in_b, "norm_post_b": norm_post_b}
                mlp = layer.mlp
                W_r_bf16 = torch.zeros(320, 2048, dtype=torch.bfloat16, device=dev)
                W_r_bf16[:256] = mlp.gate.weight.detach(); W_r_bf16[256:257] = mlp.shared_expert_gate.weight.detach()
                W_router_h = to_hif8(W_r_bf16)
                W_gate_bf16 = mlp.gate.weight.detach().contiguous()
                W_sh_gate_bf16 = mlp.shared_expert_gate.weight.detach().contiguous()
                W_sh_gu_h = to_hif8(torch.cat([mlp.shared_expert.gate_proj.weight, mlp.shared_expert.up_proj.weight], dim=0))
                W_sh_dn_h = to_hif8(mlp.shared_expert.down_proj.weight)
                W_exp_gu_h = to_hif8(mlp.experts.gate_up_proj.data); mlp.experts.gate_up_proj = None
                W_exp_dn_h = to_hif8(mlp.experts.down_proj.data); mlp.experts.down_proj = None
                mlp.shared_expert = None
                self.think_keep.extend([W_router_h, W_gate_bf16, W_sh_gate_bf16, W_sh_gu_h, W_sh_dn_h, W_exp_gu_h, W_exp_dn_h])
                meta.update({"W_gate_bf16": W_gate_bf16, "W_sh_gate_bf16": W_sh_gate_bf16,
                             "W_sh_gu_t": W_sh_gu_h.transpose(0, 1), "W_sh_dn_t": W_sh_dn_h.transpose(0, 1),
                             "W_exp_gu_t": W_exp_gu_h.transpose(1, 2), "W_exp_dn_t": W_exp_dn_h.transpose(1, 2)})
                self.think_meta.append(meta)
                desc_bytes += struct.pack("<iiQQQQQQQQQQQQQQQ", is_fa, sub_idx,
                    norm_in_f.data_ptr(), norm_post_f.data_ptr(), W_in_h.data_ptr(), W_out_h.data_ptr(),
                    conv_ptr, A_ptr, dt_ptr, gnw_ptr, q_norm_ptr, k_norm_ptr,
                    W_router_h.data_ptr(), W_exp_gu_h.data_ptr(), W_exp_dn_h.data_ptr(), W_sh_gu_h.data_ptr(), W_sh_dn_h.data_ptr())
        gc.collect(); torch.npu.empty_cache(); torch.npu.synchronize()

        self.descs_dev = torch.frombuffer(bytearray(desc_bytes), dtype=torch.uint8).to(dev).contiguous()
        self.final_norm_f = (1.0 + self.llm.model.norm.weight.detach().float()).contiguous()
        self.final_norm_b = self.final_norm_f.to(torch.bfloat16).contiguous()
        rope_theta = float(self.llm.config.rope_parameters.get("rope_theta", 10000000.0)) if hasattr(self.llm.config, "rope_parameters") else 10000000.0
        inv_f = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))
        emb_r = torch.cat([torch.outer(torch.arange(self.MAX_SEQ, dtype=torch.float32, device=dev), inv_f)]*2, dim=-1)
        self.cos_table, self.sin_table = emb_r.cos().contiguous(), emb_r.sin().contiguous()

        self.conv_states = torch.zeros(30, self.B_MAX, 4, 8192, dtype=torch.float32, device=dev)
        self.rec_states  = torch.zeros(30, self.B_MAX, 32, 128, 128, dtype=torch.float32, device=dev)
        self.K_cache     = torch.zeros(10, self.B_MAX, 2, self.MAX_SEQ, 256, dtype=torch.bfloat16, device=dev)
        self.V_cache     = torch.zeros(10, self.B_MAX, 2, self.MAX_SEQ, 256, dtype=torch.bfloat16, device=dev)
        self.cgdr_s_buf  = torch.zeros(b_max, 32, 128, 128, dtype=torch.bfloat16, device=dev)

        self.ws_hidden      = torch.zeros(b_max, 2048, dtype=torch.bfloat16, device=dev)
        self.ws_xnorm       = torch.zeros(b_max, 2048, dtype=torch.uint8, device=dev)
        self.ws_final_bf16  = torch.zeros(b_max, 2048, dtype=torch.bfloat16, device=dev)
        self.ws_proj_in     = torch.zeros(b_max, 12352, dtype=torch.float32, device=dev)
        self.ws_attn_out    = torch.zeros(b_max, 4096, dtype=torch.uint8, device=dev)
        self.ws_delta       = torch.zeros(b_max, 2048, dtype=torch.float32, device=dev)
        self.ws_router      = torch.zeros(b_max, 320, dtype=torch.float32, device=dev)
        self.ws_num_active  = torch.zeros(16, dtype=torch.int32, device=dev)
        self.ws_active_eids = torch.zeros(512, dtype=torch.int32, device=dev)
        self.ws_exp_offsets = torch.zeros(512, dtype=torch.int32, device=dev)
        self.ws_exp_counts  = torch.zeros(512, dtype=torch.int32, device=dev)
        self.ws_tok_eids    = torch.zeros(b_max, 8, dtype=torch.int32, device=dev)
        self.ws_tok_slots   = torch.zeros(b_max, 8, dtype=torch.int32, device=dev)
        self.ws_tok_weights = torch.zeros(b_max, 8, dtype=torch.float32, device=dev)
        self.ws_moe_in      = torch.zeros(b_max * 8, 2048, dtype=torch.uint8, device=dev)
        self.ws_moe_gu      = torch.zeros(b_max * 8, 1024, dtype=torch.float32, device=dev)
        self.ws_moe_mid     = torch.zeros(b_max * 8, 512, dtype=torch.uint8, device=dev)
        self.ws_moe_down    = torch.zeros(b_max * 8, 2048, dtype=torch.float32, device=dev)
        self.ws_sh_gu       = torch.zeros(b_max, 1024, dtype=torch.float32, device=dev)
        self.ws_sh_mid      = torch.zeros(b_max, 512, dtype=torch.uint8, device=dev)
        self.ws_sh_down     = torch.zeros(b_max, 2048, dtype=torch.float32, device=dev)
        self.sc1       = torch.ones(1, dtype=torch.float32, device=dev)
        self.sc_e_1024 = torch.ones(256, 1024, dtype=torch.float32, device=dev)
        self.sc_e_2048 = torch.ones(256, 2048, dtype=torch.float32, device=dev)
        self.pt_max    = torch.ones(b_max * 88 * 8, dtype=torch.float32, device=dev)

        self.lib_think = ctypes.CDLL(str(kernel_dir / "libomok_thinker_40l_hif8_950dt.so"))
        self.lib_think.launch_omok_thinker_40l_hif8_950dt.argtypes = [ctypes.c_void_p]*29 + [ctypes.c_int32]*5 + [ctypes.c_void_p]
        self.lib_think.launch_omok_thinker_40l_hif8_950dt.restype = ctypes.c_int

        # Stage 3: 32-AIC Lossless BF16 Talker 20L OMOK
        T_L, T_H, T_I, T_V, T_VPAD = 20, 768, 3072, 6562, 6592
        W_qkv_l, W_o_l, W_gu_l, W_dn_l, n_in_l, n_post_l = [], [], [], [], [], []
        for layer in self.tts.model.layers:
            W_qkv_l.append(torch.cat([layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight], dim=0))
            W_o_l.append(layer.self_attn.o_proj.weight)
            W_gu_l.append(torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0))
            W_dn_l.append(layer.mlp.down_proj.weight)
            n_in_l.append(layer.input_layernorm.weight.float()); n_post_l.append(layer.post_attention_layernorm.weight.float())
        self.t_W_qkv_all   = torch.stack(W_qkv_l).contiguous()
        self.t_W_o_all     = torch.stack(W_o_l).contiguous()
        self.t_W_gu_all    = torch.stack(W_gu_l).contiguous()
        self.t_W_dn_all    = torch.stack(W_dn_l).contiguous()
        self.t_W_dn_packed = self.t_W_dn_all.view(T_L, 48, 16, 4, 768).permute(0, 1, 3, 2, 4).contiguous()
        self.t_norm_in     = torch.stack(n_in_l).contiguous()
        self.t_norm_post   = torch.stack(n_post_l).contiguous()
        self.t_final_norm  = self.tts.model.norm.weight.float().contiguous()
        self.t_W_head      = torch.zeros(T_VPAD, T_H, dtype=torch.bfloat16, device=dev)
        self.t_W_head[:T_V] = self.tts.head_code[0].weight.detach().to(torch.bfloat16).contiguous()
        self.t_emb_code    = self.tts.emb_code[0].weight.detach().to(torch.bfloat16).contiguous()
        t_inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))
        t_er = torch.cat([torch.outer(torch.arange(self.MAX_SEQ, dtype=torch.float32, device=dev), t_inv)]*2, dim=-1)
        self.t_cos, self.t_sin = t_er.cos().contiguous(), t_er.sin().contiguous()
        self.t_K_cache = torch.zeros(T_L, self.B_MAX, 12, self.MAX_SEQ, 64, dtype=torch.bfloat16, device=dev)
        self.t_V_cache = torch.zeros(T_L, self.B_MAX, 12, self.MAX_SEQ, 64, dtype=torch.bfloat16, device=dev)
        self.t_ws_h    = torch.zeros(b_max, T_H, dtype=torch.bfloat16, device=dev)
        self.t_ws_xn   = torch.zeros(b_max, T_H, dtype=torch.bfloat16, device=dev)
        self.t_ws_qkv  = torch.zeros(b_max, 2304, dtype=torch.float32, device=dev)
        self.t_ws_attn = torch.zeros(b_max, T_H, dtype=torch.bfloat16, device=dev)
        self.t_ws_o    = torch.zeros(b_max, T_H, dtype=torch.float32, device=dev)
        self.t_ws_gu   = torch.zeros(b_max, 6144, dtype=torch.float32, device=dev)
        self.t_ws_mid  = torch.zeros(b_max, T_I, dtype=torch.bfloat16, device=dev)
        self.t_ws_dn   = torch.zeros(b_max, T_H, dtype=torch.float32, device=dev)
        self.t_logits  = torch.zeros(b_max, T_VPAD, dtype=torch.float32, device=dev)
        self.t_tokens  = torch.zeros(b_max, 25, dtype=torch.int32, device=dev)
        self.lib_talk = ctypes.CDLL(str(kernel_dir / "libomok_talker_20l_950dt.so"))
        self.lib_talk.launch_omok_talker_20l_950dt.argtypes = [ctypes.c_void_p]*23 + [ctypes.c_int32]*7 + [ctypes.c_void_p]
        self.lib_talk.launch_omok_talker_20l_950dt.restype = ctypes.c_int

    @staticmethod
    def clone_cache(c): return {k: v.clone() for k, v in c.items()}

    def run_perception(self, pix, tgt, mel_in):
        vo = self.model.vpm(pix, target_sizes=tgt).last_hidden_state
        ve = self.model.resampler(vo, tgt // 2)
        ao = self.model.apm(mel_in, return_dict=False)[0]
        ae = self.model.audio_avg_pooler(self.model.audio_projection_layer(ao).transpose(1, 2)).transpose(1, 2)
        return ve, ae

    def _hif8_mm(self, x_bf16, w_h_t):
        sh = x_bf16.shape[:-1]
        xh = torch_npu.npu_dtype_cast(x_bf16.reshape(-1, x_bf16.shape[-1]), torch_npu.hifloat8)
        o = torch_npu.npu_quant_matmul(xh, w_h_t, scale=self.sc1, output_dtype=torch.bfloat16,
                                       x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        return o.view(*sh, w_h_t.shape[1])

    def _fast_moe_hif8(self, x_2d, meta):
        N_tok = x_2d.shape[0]
        x_h = torch_npu.npu_dtype_cast(x_2d, torch_npu.hifloat8)
        sh_gu = torch_npu.npu_quant_matmul(x_h, meta["W_sh_gu_t"], scale=self.sc1, output_dtype=torch.bfloat16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        sh_mid_h = torch_npu.npu_dtype_cast(torch_npu.npu_swiglu(sh_gu, dim=-1), torch_npu.hifloat8)
        sh_dn = torch_npu.npu_quant_matmul(sh_mid_h, meta["W_sh_dn_t"], scale=self.sc1, output_dtype=torch.bfloat16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        sh_out = sh_dn * torch.sigmoid(F.linear(x_2d, meta["W_sh_gate_bf16"]))
        r_log = F.linear(x_2d, meta["W_gate_bf16"])
        weights, expert_idx, _ = torch_npu.npu_moe_gating_top_k_softmax(r_log.float(), k=8)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        expanded_x, expanded_row_idx, expert_tokens_count, _ = torch_npu.npu_moe_init_routing_v2(
            x_2d, expert_idx, active_num=N_tok * 8, expert_capacity=0, expert_num=256,
            drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True, active_expert_range=[0, 256], quant_mode=-1)
        gl = expert_tokens_count.to(torch.int64); pt = self.pt_max[:N_tok * 8]
        exp_x_h = torch_npu.npu_dtype_cast(expanded_x, torch_npu.hifloat8)
        gu = torch_npu.npu_grouped_matmul([exp_x_h], [meta["W_exp_gu_t"]], bias=None, scale=[self.sc_e_1024], per_token_scale=[pt],
            group_list=gl, split_item=3, group_type=0, group_list_type=1, output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)[0]
        mid_h = torch_npu.npu_dtype_cast(torch_npu.npu_swiglu(gu, dim=-1), torch_npu.hifloat8)
        dn = torch_npu.npu_grouped_matmul([mid_h], [meta["W_exp_dn_t"]], bias=None, scale=[self.sc_e_2048], per_token_scale=[pt],
            group_list=gl, split_item=3, group_type=0, group_list_type=1, output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)[0]
        return torch_npu.npu_moe_finalize_routing(dn, skip1=sh_out, skip2=None, bias=None, scales=weights.to(dn.dtype),
            expanded_src_to_dst_row=expanded_row_idx, export_for_source_row=expert_idx, drop_pad_mode=2)

    def run_thinker_prefill(self, h_in, start_pos=0):
        B, T, _ = h_in.shape; h = h_in
        cos_t = self.cos_table[start_pos:start_pos+T][None, None, :, :]
        sin_t = self.sin_table[start_pos:start_pos+T][None, None, :, :]
        asl = torch.full((B,), T, dtype=torch.int32, device=self.device)
        s_in = self.cgdr_s_buf[:B]
        mask = torch.ones((T, start_pos + T), device=h.device, dtype=torch.bool).tril(start_pos) if start_pos else None
        for meta in self.think_meta:
            x = torch_npu.npu_rms_norm(h, meta["norm_in_b"], epsilon=1e-6)[0]
            proj = self._hif8_mm(x, meta["W_in_t"])
            if not meta["is_fa"]:
                qkv = proj[..., :8192].transpose(1, 2)
                z = proj[..., 8192:12288]; a = proj[..., 12288:12320]; b = proj[..., 12320:12352]
                if start_pos:
                    history = self.conv_states[meta["sub_idx"], :B, 1:].transpose(1, 2)
                    cs_pad = torch.cat((history.to(qkv.dtype), qkv), dim=-1)
                else:
                    cs_pad = F.pad(qkv, (3, 0))
                self.conv_states[meta["sub_idx"], :B].copy_(cs_pad[:, :, -4:].transpose(1, 2).float())
                qkv_conv = F.silu(F.conv1d(cs_pad, meta["conv_w_pf"], groups=8192)).transpose(1, 2).contiguous()
                q = F.normalize(qkv_conv[..., :2048].reshape(B*T, 16, 128).float(), dim=-1, eps=1e-6).to(torch.bfloat16)
                k = F.normalize(qkv_conv[..., 2048:4096].reshape(B*T, 16, 128).float(), dim=-1, eps=1e-6).to(torch.bfloat16)
                v = qkv_conv[..., 4096:].reshape(B*T, 32, 128).contiguous()
                g = (meta["A_neg_exp"][None, None, :] * F.softplus(a.float() + meta["dt_bias"][None, None, :])).reshape(B*T, 32).contiguous()
                beta = torch.sigmoid(b.float()).to(torch.bfloat16).reshape(B*T, 32).contiguous()
                if start_pos:
                    s_in.copy_(self.rec_states[meta["sub_idx"], :B].transpose(-1, -2))
                else:
                    s_in.zero_()
                ao, S_new = torch_npu.npu_chunk_gated_delta_rule(q, k, v, beta=beta, initial_state=s_in, actual_seq_lengths=asl, scale=128.0**-0.5, g=g)
                self.rec_states[meta["sub_idx"], :B].copy_(S_new.transpose(-1, -2))
                ao_norm = torch_npu.npu_rms_norm(ao.view(B, T, 32, 128), meta["gdn_norm_b"], epsilon=1e-6)[0]
                delta = self._hif8_mm((ao_norm * F.silu(z.view(B, T, 32, 128))).reshape(B, T, 4096), meta["W_out_t"])
            else:
                qg = proj[..., :8192].view(B, T, 16, 512); q, gate = qg[..., :256], qg[..., 256:]
                k = proj[..., 8192:8704].view(B, T, 2, 256); v = proj[..., 8704:9216].view(B, T, 2, 256).transpose(1, 2)
                q = torch_npu.npu_rms_norm(q, meta["q_norm_b"], epsilon=1e-6)[0].transpose(1, 2)
                k = torch_npu.npu_rms_norm(k, meta["k_norm_b"], epsilon=1e-6)[0].transpose(1, 2)
                def apply_r(t):
                    tr, tp = t[..., :64].float(), t[..., 64:]; r0, r1 = tr[..., :32], tr[..., 32:]
                    return torch.cat([torch.cat([r0*cos_t[...,:32]-r1*sin_t[...,:32], r1*cos_t[...,32:]+r0*sin_t[...,32:]], dim=-1).to(t.dtype), tp], dim=-1)
                q = apply_r(q); k = apply_r(k)
                self.K_cache[meta["sub_idx"], :B, :, start_pos:start_pos+T, :].copy_(k)
                self.V_cache[meta["sub_idx"], :B, :, start_pos:start_pos+T, :].copy_(v)
                if start_pos:
                    k = self.K_cache[meta["sub_idx"], :B, :, :start_pos+T]
                    v = self.V_cache[meta["sub_idx"], :B, :, :start_pos+T]
                ao = F.scaled_dot_product_attention(q, k.repeat_interleave(8, dim=1), v.repeat_interleave(8, dim=1),
                                                    attn_mask=mask, is_causal=not start_pos, scale=256.0**-0.5)
                delta = self._hif8_mm(ao.transpose(1, 2).reshape(B, T, 4096) * torch.sigmoid(gate.reshape(B, T, 4096)), meta["W_out_t"])
            h = h + delta
            x2 = torch_npu.npu_rms_norm(h, meta["norm_post_b"], epsilon=1e-6)[0]
            h = h + self._fast_moe_hif8(x2.view(-1, 2048), meta).view(B, T, 2048)
        return torch_npu.npu_rms_norm(h, self.final_norm_b, epsilon=1e-6)[0]

    def run_thinker_omok_step(self, x_emb, cur_pos):
        B = x_emb.shape[0]
        self.ws_hidden[:B].copy_(x_emb)
        self.lib_think.launch_omok_thinker_40l_hif8_950dt(
            self.descs_dev.data_ptr(), self.final_norm_f.data_ptr(), self.cos_table.data_ptr(), self.sin_table.data_ptr(),
            self.conv_states.data_ptr(), self.rec_states.data_ptr(), self.K_cache.data_ptr(), self.V_cache.data_ptr(),
            self.ws_hidden.data_ptr(), self.ws_xnorm.data_ptr(), self.ws_final_bf16.data_ptr(), self.ws_proj_in.data_ptr(), self.ws_attn_out.data_ptr(),
            self.ws_delta.data_ptr(), self.ws_router.data_ptr(),
            self.ws_num_active.data_ptr(), self.ws_active_eids.data_ptr(), self.ws_exp_offsets.data_ptr(), self.ws_exp_counts.data_ptr(),
            self.ws_tok_eids.data_ptr(), self.ws_tok_slots.data_ptr(), self.ws_tok_weights.data_ptr(),
            self.ws_moe_in.data_ptr(), self.ws_moe_gu.data_ptr(), self.ws_moe_mid.data_ptr(), self.ws_moe_down.data_ptr(),
            self.ws_sh_gu.data_ptr(), self.ws_sh_mid.data_ptr(), self.ws_sh_down.data_ptr(),
            B, self.B_MAX, self.MAX_SEQ, cur_pos, 40, torch.npu.current_stream().npu_stream)
        return self.ws_final_bf16[:B]

    def run_talker_prefill(self, emb_10, start=0):
        B, T, _ = emb_10.shape; h = emb_10
        mask = torch.ones((T, start + T), device=h.device, dtype=torch.bool).tril(start) if start else None
        cs = self.t_cos[start:start+T][None, None, :, :]; sn = self.t_sin[start:start+T][None, None, :, :]
        for l in range(20):
            xf = h.float()
            x = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.t_norm_in[l]).to(torch.bfloat16)
            qkv = F.linear(x, self.t_W_qkv_all[l])
            q = qkv[..., :768].view(B, T, 12, 64).transpose(1, 2).float()
            k = qkv[..., 768:1536].view(B, T, 12, 64).transpose(1, 2).float()
            v = qkv[..., 1536:].view(B, T, 12, 64).transpose(1, 2)
            q = torch.cat([q[..., :32]*cs[..., :32] - q[..., 32:]*sn[..., :32], q[..., 32:]*cs[..., 32:] + q[..., :32]*sn[..., 32:]], dim=-1).to(torch.bfloat16)
            k = torch.cat([k[..., :32]*cs[..., :32] - k[..., 32:]*sn[..., :32], k[..., 32:]*cs[..., 32:] + k[..., :32]*sn[..., 32:]], dim=-1).to(torch.bfloat16)
            self.t_K_cache[l, :B, :, start:start+T, :].copy_(k); self.t_V_cache[l, :B, :, start:start+T, :].copy_(v)
            if start:
                k = self.t_K_cache[l, :B, :, :start+T]
                v = self.t_V_cache[l, :B, :, :start+T]
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=not start, scale=64.0**-0.5)
            h = h + F.linear(ao.transpose(1, 2).reshape(B, T, 768), self.t_W_o_all[l])
            xf = h.float()
            x2 = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.t_norm_post[l]).to(torch.bfloat16)
            h = h + F.linear(torch_npu.npu_swiglu(F.linear(x2, self.t_W_gu_all[l]), dim=-1), self.t_W_dn_all[l])
        return h

    def run_talker_omok_25(self, x_init, start_pos=10, num_steps=25):
        B = x_init.shape[0]; M_pad = ((B + 15) // 16) * 16
        self.t_ws_h[:B].copy_(x_init)
        self.lib_talk.launch_omok_talker_20l_950dt(
            self.t_W_qkv_all.data_ptr(), self.t_W_o_all.data_ptr(), self.t_W_gu_all.data_ptr(), self.t_W_dn_packed.data_ptr(),
            self.t_norm_in.data_ptr(), self.t_norm_post.data_ptr(), self.t_final_norm.data_ptr(),
            self.t_W_head.data_ptr(), self.t_emb_code.data_ptr(), self.t_cos.data_ptr(), self.t_sin.data_ptr(),
            self.t_K_cache.data_ptr(), self.t_V_cache.data_ptr(),
            self.t_ws_h.data_ptr(), self.t_ws_xn.data_ptr(), self.t_ws_qkv.data_ptr(), self.t_ws_attn.data_ptr(),
            self.t_ws_o.data_ptr(), self.t_ws_gu.data_ptr(), self.t_ws_mid.data_ptr(), self.t_ws_dn.data_ptr(),
            self.t_logits.data_ptr(), self.t_tokens.data_ptr(),
            B, M_pad, self.B_MAX, self.MAX_SEQ, start_pos, num_steps, 25, torch.npu.current_stream().npu_stream)
        return self.t_tokens[:B]

    def run_flow_l2_safe(self, toks_list, spk, caches_b, n_steps):
        B = len(toks_list)
        if B <= 112: # Verified NO L2 cliff up to B=112 on 950DT!
            res = self.flow.inference_chunks(toks_list, spk, caches_b, [False]*B, n_timesteps=n_steps)
            return torch.cat([m for m, _ in res], dim=0)[:, :, :50].float().contiguous()
        mid = (B + 1) // 2
        r1 = self.flow.inference_chunks(toks_list[:mid], spk[:mid], caches_b[:mid], [False]*mid, n_timesteps=n_steps)
        r2 = self.flow.inference_chunks(toks_list[mid:], spk[mid:], caches_b[mid:], [False]*(B-mid), n_timesteps=n_steps)
        return torch.cat([m for m, _ in r1] + [m for m, _ in r2], dim=0)[:, :, :50].float().contiguous()

    def make_inputs(self, B):
        dev = self.device
        return (
            torch.randn(1, 3, 448, 448 * B, dtype=torch.bfloat16, device=dev),
            torch.tensor([[32, 32]] * B, dtype=torch.int64, device=dev),
            torch.randn(B, 80, 100, dtype=torch.bfloat16, device=dev),
            self.llm.model.embed_tokens(torch.randint(100, 10000, (B, 88), dtype=torch.long, device=dev)),
            torch.randn(B, 10, 768, dtype=torch.bfloat16, device=dev) * 0.5,
            self.t_emb_code[torch.randint(0, 6560, (B,), device=dev)],
            self.spk_base.expand(B, -1).contiguous(),
            torch.zeros(B, 3, dtype=torch.long, device=dev),
        )

    def run_full_cycle(self, inp, caches_b, n_steps, *, thinker_start=0, talker_start=0, return_hidden=False):
        pix, tgt, mel_in, pf_emb, talk_pf_emb, talk_init_e, spk, pad3 = inp
        B = mel_in.shape[0]
        _ = self.run_perception(pix, tgt, mel_in)
        h = self.run_thinker_prefill(pf_emb, start_pos=thinker_start)
        tok = self.llm.lm_head(h[:, -1, :]).argmax(dim=-1)
        for step in range(10):
            hn = self.run_thinker_omok_step(self.llm.model.embed_tokens(tok), cur_pos=thinker_start + 88 + step)
            tok = self.llm.lm_head(hn).argmax(dim=-1)
        _ = self.run_talker_prefill(talk_pf_emb, start=talker_start)
        t25 = self.run_talker_omok_25(talk_init_e, start_pos=talker_start + 10, num_steps=25)
        c28 = torch.cat([t25.long().clamp(0, 6560), pad3], dim=1)
        mel_b = self.run_flow_l2_safe([c28[i:i+1] for i in range(B)], spk, caches_b, n_steps)
        wav, _ = self.hift(mel_b)
        return (wav, hn) if return_hidden else wav

def run_1card():
    eng = OmniEngine950DT(dev_id=0, b_max=144)
    # Dispatch health check
    with torch.inference_mode():
        m1 = torch.randn(1, 80, 50, dtype=torch.float32, device=eng.device)
        for _ in range(3): _ = eng.hift(m1)
        torch.npu.synchronize(); t0 = time.perf_counter()
        for _ in range(5): _ = eng.hift(m1)
        torch.npu.synchronize()
        print(f"[DispatchCheck] HiFT B=1 = {(time.perf_counter()-t0)*200:.2f} ms (healthy ~10.7 ms)", flush=True)
        del m1

    res = {"steady_hbm_gb": eng.steady_hbm_gb, "duplex_sweep": {}}
    gc.collect(); gc.disable()
    with torch.inference_mode():
        for B in [1, 4, 8, 16, 32, 48, 64, 80, 88, 96, 104, 112, 120, 128]:
            t_pre = get_npu_temp(0)
            torch.npu.reset_peak_memory_stats()
            inp = eng.make_inputs(B)
            pix, tgt, mel_in, pf_emb, talk_pf_emb, talk_init_e, spk, pad3 = inp
            # Warmup
            _ = eng.run_full_cycle(inp, [eng.clone_cache(eng.base_cache_10) for _ in range(B)], 10)
            _ = eng.run_full_cycle(inp, [eng.clone_cache(eng.base_cache_5)  for _ in range(B)], 5)
            torch.npu.synchronize()

            reps = 3
            t0 = time.perf_counter()
            for _ in range(reps): _ = eng.run_perception(pix, tgt, mel_in)
            torch.npu.synchronize(); t_perc = (time.perf_counter()-t0)*1000/reps

            t0 = time.perf_counter()
            for _ in range(reps):
                h = eng.run_thinker_prefill(pf_emb, 0); tk0 = eng.llm.lm_head(h[:, -1, :]).argmax(-1)
            torch.npu.synchronize(); t_tpf = (time.perf_counter()-t0)*1000/reps

            t0 = time.perf_counter()
            for _ in range(reps):
                tk = tk0
                for s in range(10): tk = eng.llm.lm_head(eng.run_thinker_omok_step(eng.llm.model.embed_tokens(tk), 88+s)).argmax(-1)
            torch.npu.synchronize(); t_tdec = (time.perf_counter()-t0)*1000/reps

            t0 = time.perf_counter()
            for _ in range(reps): _ = eng.run_talker_prefill(talk_pf_emb)
            torch.npu.synchronize(); t_tkpf = (time.perf_counter()-t0)*1000/reps

            t0 = time.perf_counter()
            for _ in range(reps): t25 = eng.run_talker_omok_25(talk_init_e, 10, 25)
            torch.npu.synchronize(); t_tkomok = (time.perf_counter()-t0)*1000/reps

            c28 = torch.cat([t25.long().clamp(0, 6560), pad3], dim=1)
            tlist = [c28[i:i+1] for i in range(B)]
            t_fl10 = 0.0
            for _ in range(reps):
                cs = [eng.clone_cache(eng.base_cache_10) for _ in range(B)]
                torch.npu.synchronize(); t0 = time.perf_counter()
                mel50 = eng.run_flow_l2_safe(tlist, spk, cs, 10); torch.npu.synchronize()
                t_fl10 += (time.perf_counter()-t0)*1000; del cs
            t_fl10 /= reps
            t_fl5 = 0.0
            for _ in range(reps):
                cs = [eng.clone_cache(eng.base_cache_5) for _ in range(B)]
                torch.npu.synchronize(); t0 = time.perf_counter()
                _ = eng.run_flow_l2_safe(tlist, spk, cs, 5); torch.npu.synchronize()
                t_fl5 += (time.perf_counter()-t0)*1000; del cs
            t_fl5 /= reps

            t0 = time.perf_counter()
            for _ in range(reps): _ = eng.hift(mel50)
            torch.npu.synchronize(); t_hift = (time.perf_counter()-t0)*1000/reps

            t_ser10 = 0.0
            for _ in range(reps):
                cs = [eng.clone_cache(eng.base_cache_10) for _ in range(B)]
                torch.npu.synchronize(); t0 = time.perf_counter()
                _ = eng.run_full_cycle(inp, cs, 10); torch.npu.synchronize()
                t_ser10 += (time.perf_counter()-t0)*1000; del cs
            t_ser10 /= reps

            t_ser5 = 0.0
            for _ in range(reps):
                cs = [eng.clone_cache(eng.base_cache_5) for _ in range(B)]
                torch.npu.synchronize(); t0 = time.perf_counter()
                _ = eng.run_full_cycle(inp, cs, 5); torch.npu.synchronize()
                t_ser5 += (time.perf_counter()-t0)*1000; del cs
            t_ser5 /= reps

            t_post = get_npu_temp(0); pk = torch.npu.max_memory_allocated() / (1024**3)
            res["duplex_sweep"][str(B)] = {
                "temp_pre_c": t_pre, "temp_post_c": t_post,
                "perc_ms": t_perc, "think_pf_ms": t_tpf, "think_dec10_ms": t_tdec, "think_tpot_ms": t_tdec/10,
                "talk_pf_ms": t_tkpf, "talk_omok25_ms": t_tkomok,
                "flow10_ms": t_fl10, "flow5_ms": t_fl5, "hift_ms": t_hift,
                "serial10_ms": t_ser10, "serial5_ms": t_ser5,
                "rtf_serial10": t_ser10/1000, "rtf_serial5": t_ser5/1000, "peak_hbm_gb": pk,
            }
            f10 = "PASS" if t_ser10 < 1000 else "OVER"
            f5  = "PASS" if t_ser5  < 1000 else "OVER"
            print(f"  B={B:3d} [{t_pre:2d}->{t_post:2d}C] | Perc={t_perc:5.1f} | ThPF={t_tpf:5.1f} ThDec10={t_tdec:5.1f}({t_tdec/10:4.1f}/t) | TkPF={t_tkpf:4.1f} TkOMOK={t_tkomok:4.1f} | Flw10={t_fl10:5.1f} Flw5={t_fl5:5.1f} HiFT={t_hift:4.1f} | Ser10={t_ser10:6.1f} (RTF={t_ser10/1000:.3f} {f10}) | Ser5={t_ser5:6.1f} (RTF={t_ser5/1000:.3f} {f5}) | HBM={pk:.1f}G", flush=True)
            del inp, c28, tlist, mel50; torch.npu.empty_cache()
    gc.enable()
    with open("/workspace/minicpmo55_950dt/e2e_950dt_1card_clean.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Saved /workspace/minicpmo55_950dt/e2e_950dt_1card_clean.json", flush=True)

def dp2_worker(rank, barrier, out_q, b_per_card_list):
    # Pin each rank to its own half of NPU-local NUMA CPUs (288-335 vs 336-383)!
    os.sched_setaffinity(0, set(range(288 + rank * 48, 288 + (rank + 1) * 48)))
    torch.set_num_threads(4)
    eng = OmniEngine950DT(dev_id=rank, b_max=144)
    barrier.wait()

    # 1. Peak 2-Card Aggregate Non-Spec Thinker Decode Throughput (B_total = 256 = 2 x 128!)
    gc.collect(); gc.disable()
    with torch.inference_mode():
        xe128 = eng.llm.model.embed_tokens(torch.randint(100, 10000, (128,), dtype=torch.long, device=eng.device))
        for _ in range(3): _ = eng.llm.lm_head(eng.run_thinker_omok_step(xe128, 128))
        torch.npu.synchronize()
        barrier.wait()
        t0 = time.perf_counter()
        for _ in range(10): _ = eng.llm.lm_head(eng.run_thinker_omok_step(xe128, 128))
        torch.npu.synchronize()
        barrier.wait()
        dt_dec128 = (time.perf_counter() - t0) * 100.0 # ms/tok
        del xe128; torch.npu.empty_cache()

        dp2_rows = {}
        for B in b_per_card_list:
            inp = eng.make_inputs(B)
            torch.npu.reset_peak_memory_stats()
            # Warmup
            _ = eng.run_full_cycle(inp, [eng.clone_cache(eng.base_cache_10) for _ in range(B)], 10)
            _ = eng.run_full_cycle(inp, [eng.clone_cache(eng.base_cache_5)  for _ in range(B)], 5)
            torch.npu.synchronize()
            reps = 3

            # Hard-barriered 2-card parallel Wall Time for n=10!
            t_s10 = 0.0
            for _ in range(reps):
                cs = [eng.clone_cache(eng.base_cache_10) for _ in range(B)]
                torch.npu.synchronize()
                barrier.wait()
                t0 = time.perf_counter()
                w = eng.run_full_cycle(inp, cs, 10)
                torch.npu.synchronize()
                barrier.wait()
                t_s10 += (time.perf_counter() - t0) * 1000.0
                fin = bool(torch.isfinite(w).all().item())
                del cs, w
            t_s10 /= reps

            # Hard-barriered 2-card parallel Wall Time for n=5!
            t_s5 = 0.0
            for _ in range(reps):
                cs = [eng.clone_cache(eng.base_cache_5) for _ in range(B)]
                torch.npu.synchronize()
                barrier.wait()
                t0 = time.perf_counter()
                w = eng.run_full_cycle(inp, cs, 5)
                torch.npu.synchronize()
                barrier.wait()
                t_s5 += (time.perf_counter() - t0) * 1000.0
                del cs, w
            t_s5 /= reps

            pk = torch.npu.max_memory_allocated() / (1024**3)
            dp2_rows[str(B * 2)] = {
                "b_per_card": B, "b_total": B * 2,
                "wall10_ms": t_s10, "rtf10": t_s10 / 1000.0,
                "wall5_ms": t_s5,   "rtf5": t_s5 / 1000.0,
                "peak_hbm_gb_per_card": pk, "temp_c": get_npu_temp(rank), "finite": fin,
            }
            if rank == 0:
                f10 = "PASS" if t_s10 < 1000 else "OVER"
                f5  = "PASS" if t_s5  < 1000 else "OVER"
                print(f"  [2x 950DT DP=2] B_total={B*2:3d} (2x{B:3d}) | Wall10={t_s10:6.1f}ms (RTF={t_s10/1000:.3f} {f10}) | Wall5={t_s5:6.1f}ms (RTF={t_s5/1000:.3f} {f5}) | HBM={pk:.1f}G/card | Temp0={get_npu_temp(0)}C Temp1={get_npu_temp(1)}C | fin={fin}", flush=True)
            del inp; torch.npu.empty_cache()
    gc.enable()
    out_q.put((rank, eng.steady_hbm_gb, dt_dec128, dp2_rows))

def run_2card_dp2():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()
    b_list = [1, 16, 32, 48, 64, 80, 88, 92, 96, 100]
    print("=" * 94, flush=True)
    print("  STEP 5B: 2x ASCEND 950DT_9582 REAL MULTI-PROCESS DP=2 PARALLEL FULL-DUPLEX (B_total=2..224)", flush=True)
    print("=" * 94, flush=True)
    procs = [ctx.Process(target=dp2_worker, args=(r, barrier, q, b_list)) for r in range(2)]
    for p in procs: p.start()
    res_list = [q.get() for _ in range(2)]
    for p in procs: p.join()
    res_list.sort(key=lambda x: x[0])
    r0 = res_list[0]
    out = {
        "hardware": "2x Ascend950DT_9582 DP=2 (64 AIC / 128 AIV, 192 GB HiZQ 2.0 @ 8.45 TB/s, 1,730T HiF8)",
        "steady_hbm_gb_per_card": r0[1],
        "peak_2card_thinker_decode_b256_ms": r0[2],
        "peak_2card_thinker_decode_b256_tok_s": 256.0 * 1000.0 / r0[2],
        "dp2_sweep": r0[3],
    }
    print(f"\n  [2x 950DT Peak Non-Spec Thinker Decode B_total=256 (2x128)]: {r0[2]:.2f} ms/tok -> {256000.0/r0[2]:.1f} tok/s!!", flush=True)
    with open("/workspace/minicpmo55_950dt/e2e_950dt_2card_dp2.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved /workspace/minicpmo55_950dt/e2e_950dt_2card_dp2.json", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["1card", "2card"], required=True)
    args = ap.parse_args()
    if args.mode == "1card": run_1card()
    else: run_2card_dp2()
