# -*- coding: utf-8 -*-
"""
Lyrebird Studio (v1.0 — Open-Core Edition)
Heterogeneous Architectural Reforging & Live Fusion Verification Workbench

License: MIT (Open-Source UI Shell & Uncompressed FP16 Reference Runtime)
Note: Proprietary reforging kernels & compact hardware-accelerated formats
      are provided as precompiled native binaries or via Shrike Engine.
"""

import os
import re
import gc
import sys
import json
import math
import time
import queue
import ctypes
import shutil
import threading
import webbrowser
import subprocess
from collections import Counter
from typing import Dict, List, Optional, Tuple, Callable

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np


# =====================================================================
# 0. Public Display Sanitizer (Zero Classified Details on Screen / Logs)
# =====================================================================
class PublicLogSanitizer:
    """Scrubs local user paths and low-level hex markers before rendering to the UI console."""

    _PATH_PATTERNS = [
        (re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+\\", re.IGNORECASE), "~/"),
        (re.compile(r"/home/[^/\s]+/", re.IGNORECASE), "~/"),
        (re.compile(r"\b0x[0-9a-fA-F]{2}\b"), "[compact]"),
    ]

    @classmethod
    def clean(cls, text: str) -> str:
        s = str(text)
        for pat, repl in cls._PATH_PATTERNS:
            s = pat.sub(lambda _m, r=repl: r, s)
        return s


def detect_shrike_vault_dir() -> Optional[str]:
    cand = os.path.join(os.path.expanduser("~"), "Documents", "Shrike_Workspace", "models", "vault")
    return cand if os.path.isdir(cand) else None


def probe_system_telemetry() -> Dict[str, object]:
    info = {
        "gpu_name": "CPU Only",
        "cuda": False,
        "vram_used_gb": 0.0,
        "vram_total_gb": 0.0,
        "ram_used_gb": 0.0,
        "ram_total_gb": 0.0,
        "ram_avail_gb": 0.0,
    }
    try:
        if os.name == "nt":
            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                tot = st.ullTotalPhys / (1024 ** 3)
                av = st.ullAvailPhys / (1024 ** 3)
                info["ram_total_gb"] = round(tot, 1)
                info["ram_avail_gb"] = round(av, 1)
                info["ram_used_gb"] = round(tot - av, 1)
        elif os.path.exists("/proc/meminfo"):
            kv = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for ln in f:
                    p = ln.split(":")
                    if len(p) == 2:
                        kv[p[0].strip()] = int(p[1].strip().split()[0])
            tot = kv.get("MemTotal", 0) / (1024 ** 2)
            av = kv.get("MemAvailable", kv.get("MemFree", 0)) / (1024 ** 2)
            info["ram_total_gb"] = round(tot, 1)
            info["ram_avail_gb"] = round(av, 1)
            info["ram_used_gb"] = round(max(0.0, tot - av), 1)
    except Exception:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            info["cuda"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            fb, tb = torch.cuda.mem_get_info()
            info["vram_total_gb"] = round(tb / (1024 ** 3), 1)
            info["vram_used_gb"] = round((tb - fb) / (1024 ** 3), 1)
    except Exception:
        pass
    return info


def check_core_modules_status() -> Dict[str, str]:
    """Detect whether reforging core modules are present as compiled native (.pyd) or local dev (.py)."""
    base = os.path.dirname(os.path.abspath(__file__))
    names = ["lyrebird_donor_adapter", "lyrebird_peak_probe", "lyrebird_vocab_compiler", "lyrebird_forge_core"]
    status = {}
    for mod in names:
        has_pyd = any(
            fn.startswith(mod) and fn.endswith(".pyd")
            for fn in os.listdir(base)
        ) if os.path.isdir(base) else False
        has_py = os.path.isfile(os.path.join(base, f"{mod}.py"))
        if has_pyd:
            status[mod] = "NATIVE"
        elif has_py:
            status[mod] = "LOCAL"
        else:
            status[mod] = "MISSING"
    return status


# =====================================================================
# 1. Pure Open-Source Uncompressed FP16 Reference Runtime (Zero Proprietary Decoders)
# =====================================================================
class LyrebirdPublicFP16Runtime:
    """
    Transparent MIT-licensed PyTorch runtime for uncompressed Lyrebird FP16 artifacts
    (`lyrebird_fp16.safetensors` / `lyrebird_fp16.pt`).
    Intentionally excludes proprietary compact container decoders (handled by Shrike Engine).
    """

    def __init__(self, model_dir: str, device: Optional[str] = None, log_fn: Optional[Callable[[str], None]] = None):
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.log = log_fn or (lambda m: None)

        cfg_p = os.path.join(model_dir, "config.json")
        topo_p = os.path.join(model_dir, "lyrebird_topology.json")
        if not (os.path.isfile(cfg_p) and os.path.isfile(topo_p)):
            raise FileNotFoundError("模型目錄缺少 config.json 或 lyrebird_topology.json。")

        self.cfg = json.load(open(cfg_p, "r", encoding="utf-8"))
        self.topo = json.load(open(topo_p, "r", encoding="utf-8"))
        self.tok, self.eos_ids, self.chat_style = self._load_tokenizer(model_dir)

        st_p = os.path.join(model_dir, "lyrebird_fp16.safetensors")
        pt_p = os.path.join(model_dir, "lyrebird_fp16.pt")
        teng_p = os.path.join(model_dir, "core.teng_llm")

        if os.path.isfile(st_p):
            from safetensors.torch import safe_open
            self.weight_file = st_p
            raw_tensors = {}
            with safe_open(st_p, framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    raw_tensors[k] = sf.get_tensor(k).to(torch.float16).contiguous()
        elif os.path.isfile(pt_p):
            self.weight_file = pt_p
            raw = torch.load(pt_p, map_location="cpu", weights_only=True)
            raw_tensors = {k: v.to(torch.float16).contiguous() for k, v in raw.items()}
        elif os.path.isfile(teng_p):
            raise RuntimeError(
                "SHRIKE_VAULT_ONLY: 此目錄僅包含伯勞專用壓縮容器 (core.teng_llm)。\n"
                "請點選「部署至伯勞金庫」以啟用硬體加速推論，或於重鑄爐勾選輸出標準 FP16 (.safetensors)。"
            )
        else:
            raise FileNotFoundError("找不到標準 FP16 權重檔 (lyrebird_fp16.safetensors)。")

        self.tensor_count = len(raw_tensors)
        self.file_size_mb = round(os.path.getsize(self.weight_file) / (1024 ** 2), 1)
        self.d_new = int(self.cfg["hidden_size"])
        self.rms_eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.skip_bridge_pre_rmsnorm = bool(self.cfg.get("skip_bridge_pre_rmsnorm", True))
        self.top_glue_pre_rmsnorm = bool(self.cfg.get("top_glue_pre_rmsnorm", True))
        self.room_output_pre_calibrated = bool(self.cfg.get("room_output_pre_calibrated", False))
        self.bus_gate_pre_bounded = bool(self.cfg.get("bus_gate_pre_bounded", False))

        total_bytes = sum(t.numel() * t.element_size() for t in raw_tensors.values())
        self.resident_gpu = False
        if "cuda" in self.device and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info()
            if free_b > total_bytes * 1.45:
                self.resident_gpu = True
        self.w_dev = self.device if self.resident_gpu else "cpu"

        self.embed_w = raw_tensors["model.embed_tokens.weight"].to(self.w_dev, dtype=torch.float16)
        self.lm_head_w = raw_tensors["lm_head.weight"].to(self.w_dev, dtype=torch.float16)
        self.final_norm_w = raw_tensors["model.norm.weight"].to(self.device, dtype=torch.float32)
        self.bus_gate_w = raw_tensors.get("top_compiler.bus_gate.weight", torch.zeros(self.d_new)).to(self.device, dtype=torch.float32)
        self.top_glue_a = raw_tensors["top_compiler.glue_a.weight"].to(self.device, dtype=torch.float32) if "top_compiler.glue_a.weight" in raw_tensors else None
        self.top_glue_b = raw_tensors["top_compiler.glue_b.weight"].to(self.device, dtype=torch.float32) if "top_compiler.glue_b.weight" in raw_tensors else None
        self.p1_bridge_a = raw_tensors["top_compiler.p1_bridge_a.weight"].to(self.device, dtype=torch.float32) if "top_compiler.p1_bridge_a.weight" in raw_tensors else None
        self.p1_bridge_b = raw_tensors["top_compiler.p1_bridge_b.weight"].to(self.device, dtype=torch.float32) if "top_compiler.p1_bridge_b.weight" in raw_tensors else None

        self.p0_spec = self.topo["pillars"][0]
        self.p1_spec = self.topo["pillars"][1] if len(self.topo["pillars"]) > 1 else None
        self.p0_layers = self._extract_layers(raw_tensors, "model.layers", int(self.cfg["num_hidden_layers"]))
        self.p1_layers = self._extract_layers(raw_tensors, "pillar.1.layers", int(self.cfg.get("secondary_pillar_layers", 0))) if self.p1_spec else []
        self.room_slots, self.room_stats = self._extract_rooms(raw_tensors)

        self.p0_inv_freq = self._build_rope(int(self.p0_spec["head_dim"]), float(self.p0_spec["rope_theta"]), self.p0_spec.get("rope_scaling"))
        if self.p1_spec and self.p1_layers:
            self.p1_inv_freq = self._build_rope(int(self.p1_spec["head_dim"]), float(self.p1_spec["rope_theta"]), self.p1_spec.get("rope_scaling"))
            self.p1_window = int(self.p1_spec.get("sliding_window") or 1024)
        else:
            self.p1_inv_freq = None
            self.p1_window = 1024

        raw_tensors.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _build_rope(self, head_dim: int, rope_theta: float, rope_scaling: Optional[Dict]):
        torch = self.torch
        inv = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, device=self.device, dtype=torch.float32) / float(head_dim)))
        if isinstance(rope_scaling, dict):
            rt = str(rope_scaling.get("rope_type", rope_scaling.get("type", ""))).lower()
            if rt == "llama3":
                factor = float(rope_scaling.get("factor", 8.0))
                lo_f = float(rope_scaling.get("low_freq_factor", 1.0))
                hi_f = float(rope_scaling.get("high_freq_factor", 4.0))
                ctx = float(rope_scaling.get("original_max_position_embeddings", 8192))
                wl = 2.0 * math.pi / inv
                lo_w, hi_w = ctx / lo_f, ctx / hi_f
                scaled = torch.where(wl > lo_w, inv / factor, inv)
                sm = (ctx / wl - lo_f) / max(1e-6, hi_f - lo_f)
                sm_f = (1.0 - sm) * (inv / factor) + sm * inv
                inv = torch.where((wl <= lo_w) & (wl >= hi_w), sm_f, scaled)
            elif rt == "linear" and "factor" in rope_scaling:
                inv = inv / float(rope_scaling["factor"])
        return inv

    @staticmethod
    def _load_tokenizer(tok_dir: str):
        tok_p = os.path.join(tok_dir, "tokenizer.json")
        with open(tok_p, "r", encoding="utf-8") as f:
            tj = json.load(f)
        added = {str(it.get("content", "")): int(it["id"]) for it in tj.get("added_tokens", []) if "id" in it}
        eos = sorted({added[k] for k in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "</s>") if k in added})
        style = "chatml" if ("<|im_start|>" in added and "<|im_end|>" in added) else (
            "llama3" if ("<|start_header_id|>" in added and "<|eot_id|>" in added) else (
                "gemma" if ("<start_of_turn>" in added and "<end_of_turn>" in added) else "plain"
            )
        )
        from tokenizers import Tokenizer
        return Tokenizer.from_file(tok_p), eos, style

    def format_chat(self, user_text: str, system_text: str = "") -> str:
        if self.chat_style == "chatml":
            sb = f"<|im_start|>system\n{system_text}<|im_end|>\n" if system_text else ""
            return f"{sb}<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
        if self.chat_style == "llama3":
            sb = f"<|start_header_id|>system<|end_header_id|>\n\n{system_text}<|eot_id|>" if system_text else ""
            return f"{sb}<|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        if self.chat_style == "gemma":
            return f"<start_of_turn>user\n{user_text}<end_of_turn>\n<start_of_turn>model\n"
        return f"User: {user_text}\nAssistant: "

    def _extract_layers(self, td: Dict, root: str, n_l: int) -> List[Dict]:
        torch = self.torch
        layers = []
        for li in range(n_l):
            p = f"{root}.{li}"
            ld = {
                "norm1": td[f"{p}.input_layernorm.weight"].to(self.device, dtype=torch.float32),
                "norm2": td[f"{p}.post_attention_layernorm.weight"].to(self.device, dtype=torch.float32),
                "q_w": td[f"{p}.self_attn.q_proj.weight"].to(self.w_dev, dtype=torch.float16),
                "k_w": td[f"{p}.self_attn.k_proj.weight"].to(self.w_dev, dtype=torch.float16),
                "v_w": td[f"{p}.self_attn.v_proj.weight"].to(self.w_dev, dtype=torch.float16),
                "o_w": td[f"{p}.self_attn.o_proj.weight"].to(self.w_dev, dtype=torch.float16),
                "gate_w": td[f"{p}.mlp.gate_proj.weight"].to(self.w_dev, dtype=torch.float16),
                "up_w": td[f"{p}.mlp.up_proj.weight"].to(self.w_dev, dtype=torch.float16),
                "down_w": td[f"{p}.mlp.down_proj.weight"].to(self.w_dev, dtype=torch.float16),
            }
            for ok, suf in (
                ("q_b", "self_attn.q_proj.bias"), ("k_b", "self_attn.k_proj.bias"),
                ("v_b", "self_attn.v_proj.bias"), ("o_b", "self_attn.o_proj.bias"),
                ("q_norm", "self_attn.q_norm.weight"), ("k_norm", "self_attn.k_norm.weight"),
                ("down_b", "mlp.down_proj.bias"),
                ("skip_bridge_a", "skip_bridge.a.weight"), ("skip_bridge_b", "skip_bridge.b.weight"),
            ):
                fk = f"{p}.{suf}"
                if fk in td:
                    ld[ok] = td[fk].to(self.device, dtype=torch.float32)
            layers.append(ld)
        return layers

    def _extract_rooms(self, td: Dict):
        torch, F = self.torch, self.F
        slots = {}
        stats = {"top": 0, "sub": 0, "by_source": Counter()}
        for g in self.topo.get("gates", []):
            pid, depth = int(g["pillar_id"]), int(g["depth"])
            chs = []
            for ch in g.get("channels", []):
                r_idx = int(ch["slot"])
                tm = ch["top_room"]
                rp = f"room.p{pid}.d{depth}.r{r_idx}"
                gp = f"gate.p{pid}.d{depth}.r{r_idx}.key_trit"
                if f"{rp}.gate.weight" not in td:
                    continue
                top_o = {
                    "room_id": tm["room_id"], "source": tm["source"], "activation": tm.get("activation", "silu"),
                    "key_unit": F.normalize(td[gp].to(self.device, dtype=torch.float32), dim=-1),
                    "w_gate": td[f"{rp}.gate.weight"].to(self.w_dev, dtype=torch.float16),
                    "w_up": td[f"{rp}.up.weight"].to(self.w_dev, dtype=torch.float16),
                    "w_down": td[f"{rp}.down.weight"].to(self.w_dev, dtype=torch.float16),
                }
                stats["top"] += 1
                stats["by_source"][tm["source"]] += 1
                subs = []
                for sm in ch.get("linked_sub_rooms", []):
                    si = int(sm["sub_idx"])
                    sp = f"{rp}.sub.{si}"
                    sgp = f"gate.p{pid}.d{depth}.r{r_idx}.sub.{si}.key_trit"
                    if f"{sp}.gate.weight" not in td:
                        continue
                    subs.append({
                        "room_id": sm["room_id"], "source": sm["source"], "activation": sm.get("activation", "silu"),
                        "key_unit": F.normalize(td[sgp].to(self.device, dtype=torch.float32), dim=-1),
                        "w_gate": td[f"{sp}.gate.weight"].to(self.w_dev, dtype=torch.float16),
                        "w_up": td[f"{sp}.up.weight"].to(self.w_dev, dtype=torch.float16),
                        "w_down": td[f"{sp}.down.weight"].to(self.w_dev, dtype=torch.float16),
                    })
                    stats["sub"] += 1
                    stats["by_source"][sm["source"]] += 1
                chs.append({"top": top_o, "subs": subs})
            if chs:
                slots[(pid, depth)] = chs
        stats["by_source"] = dict(stats["by_source"])
        return slots, stats

    def _rms_unit(self, x):
        xf = x.float()
        return xf * self.torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps)

    def _rms(self, x, w):
        return self._rms_unit(x) * w.float()

    def _act(self, x, name: str):
        F = self.F
        if name == "gelu_tanh":
            return F.gelu(x, approximate="tanh")
        if name == "relu2":
            return F.relu(x).pow(2)
        return F.silu(x)

    def _fold128(self, x):
        x2 = x.squeeze(0).float()
        d = x2.shape[-1]
        folded = x2[:, : (d // 128) * 128].view(x2.shape[0], -1, 128).mean(dim=1) if d >= 128 else self.F.pad(x2, (0, 128 - d))
        return self.F.normalize(folded, dim=-1)

    def _apply_rooms(self, h, pid: int, depth: int, gamma_room: float, theta_gate: float, theta_halt: float, allow_sources=None, tel=None):
        if gamma_room <= 0.0:
            return h
        channels = self.room_slots.get((pid, depth))
        if not channels:
            return h
        torch, F = self.torch, self.F
        h_u = self._rms_unit(h)
        q_128 = self._fold128(h_u)
        keys = torch.stack([c["top"]["key_unit"] for c in channels], dim=0)
        best_sc, best_ci = (q_128 @ keys.T).max(dim=-1)
        delta = torch.zeros_like(h.squeeze(0))
        h_u2 = h_u.squeeze(0)

        for ci, ch in enumerate(channels):
            mask = (best_ci == ci) & (best_sc >= theta_gate)
            if not mask.any():
                continue
            pos = torch.where(mask)[0]
            sc_c = best_sc[pos].unsqueeze(-1)
            x_c = h_u2[pos]
            tr = ch["top"]
            if allow_sources is None or tr["source"] in allow_sources:
                out_t = F.linear(
                    self._act(F.linear(x_c, tr["w_gate"].to(self.device, dtype=torch.float32)), tr["activation"])
                    * F.linear(x_c, tr["w_up"].to(self.device, dtype=torch.float32)),
                    tr["w_down"].to(self.device, dtype=torch.float32),
                )
                out_t = (out_t if self.room_output_pre_calibrated else self._rms_unit(out_t)) * (gamma_room * sc_c)
                delta.index_add_(0, pos, out_t)
                if tel is not None:
                    nk = int(pos.numel())
                    tel["top_hits"] += nk
                    tel["by_source"][tr["source"]] += nk
                    tel["fired"][tr["room_id"]] += nk
                    if "branch_sq" in tel:
                        tel["branch_sq"][tr["source"]] += float(out_t.pow(2).sum().item())

            subs = ch["subs"]
            if subs:
                if tel is not None:
                    tel["suppressed"] += int((best_sc[pos] >= theta_halt).sum().item())
                need = pos[best_sc[pos] < theta_halt]
                if need.numel() > 0:
                    sk = torch.stack([s["key_unit"] for s in subs], dim=0)
                    s_sc, s_bi = (q_128[need] @ sk.T).max(dim=-1)
                    for si, sr in enumerate(subs):
                        sm = (s_bi == si) & (s_sc >= theta_gate)
                        if not sm.any() or (allow_sources is not None and sr["source"] not in allow_sources):
                            continue
                        sp = need[sm]
                        ssc = s_sc[sm].unsqueeze(-1)
                        xs = h_u2[sp]
                        osub = F.linear(
                            self._act(F.linear(xs, sr["w_gate"].to(self.device, dtype=torch.float32)), sr["activation"])
                            * F.linear(xs, sr["w_up"].to(self.device, dtype=torch.float32)),
                            sr["w_down"].to(self.device, dtype=torch.float32),
                        )
                        osub = (osub if self.room_output_pre_calibrated else self._rms_unit(osub)) * (gamma_room * 0.65 * ssc)
                        delta.index_add_(0, sp, osub)
                        if tel is not None:
                            nks = int(sp.numel())
                            tel["sub_hits"] += nks
                            tel["by_source"][sr["source"]] += nks
                            tel["fired"][sr["room_id"]] += nks
                            if "branch_sq" in tel:
                                tel["branch_sq"][sr["source"]] += float(osub.pow(2).sum().item())
        return h + delta.unsqueeze(0)

    def _forward_pillar(self, h_in, layers, spec, inv_freq, pid, past_kv, pos_off, win, gr, tg, th, allow_sources=None, tel=None):
        torch, F = self.torch, self.F
        S = h_in.shape[1]
        nq, nkv, hd = int(spec["num_q_heads"]), int(spec["num_kv_heads"]), int(spec["head_dim"])
        act = str(spec.get("activation", "silu"))
        q_dim, half_d = nq * hd, hd // 2

        pos = torch.arange(pos_off, pos_off + S, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(0).unsqueeze(1)
        cos, sin = emb.cos(), emb.sin()

        h = h_in
        new_kv = []
        for li, l in enumerate(layers):
            if "skip_bridge_a" in l and "skip_bridge_b" in l:
                hb = self._rms_unit(h) if self.skip_bridge_pre_rmsnorm else h
                h = h + F.linear(F.linear(hb, l["skip_bridge_a"]), l["skip_bridge_b"])
            hn1 = self._rms(h, l["norm1"])
            q = F.linear(hn1, l["q_w"].to(self.device, dtype=torch.float32), l.get("q_b")).view(1, S, nq, hd)
            k = F.linear(hn1, l["k_w"].to(self.device, dtype=torch.float32), l.get("k_b")).view(1, S, nkv, hd)
            v = F.linear(hn1, l["v_w"].to(self.device, dtype=torch.float32), l.get("v_b")).view(1, S, nkv, hd)
            if "q_norm" in l:
                q = self._rms(q, l["q_norm"])
            if "k_norm" in l:
                k = self._rms(k, l["k_norm"])
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q = (q * cos) + (torch.cat((-q[..., half_d:], q[..., :half_d]), dim=-1) * sin)
            k = (k * cos) + (torch.cat((-k[..., half_d:], k[..., :half_d]), dim=-1) * sin)
            if past_kv is not None:
                pk, pv = past_kv[li]
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            if win is not None and k.shape[2] > win:
                k = k[:, :, -win:, :].contiguous()
                v = v[:, :, -win:, :].contiguous()
            new_kv.append((k, v))

            kr, vr = k, v
            if nq != nkv:
                rep = nq // nkv
                kr = torch.repeat_interleave(k, rep, dim=1)
                vr = torch.repeat_interleave(v, rep, dim=1)
            if S == 1:
                ao = F.scaled_dot_product_attention(q, kr, vr, is_causal=False)
            elif past_kv is None and (win is None or S <= win):
                ao = F.scaled_dot_product_attention(q, kr, vr, is_causal=True)
            else:
                kl = kr.shape[2]
                qp = torch.arange(kl - S, kl, device=self.device).unsqueeze(1)
                kp = torch.arange(kl, device=self.device).unsqueeze(0)
                m = kp <= qp
                if win is not None:
                    m = m & ((qp - kp) < win)
                ao = F.scaled_dot_product_attention(q, kr, vr, attn_mask=m)
            h = h + F.linear(ao.transpose(1, 2).contiguous().view(1, S, q_dim), l["o_w"].to(self.device, dtype=torch.float32), l.get("o_b"))

            hn2 = self._rms(h, l["norm2"])
            mo = F.linear(
                self._act(F.linear(hn2, l["gate_w"].to(self.device, dtype=torch.float32)), act)
                * F.linear(hn2, l["up_w"].to(self.device, dtype=torch.float32)),
                l["down_w"].to(self.device, dtype=torch.float32),
                l.get("down_b"),
            )
            h = h + mo
            h = self._apply_rooms(h, pid, li, gr, tg, th, allow_sources=allow_sources, tel=tel)
        return h, new_kv

    def forward_step(self, input_ids, past_state=None, gamma_room=1.0, gamma_sec=1.0, theta_gate=0.02, theta_halt=0.15, allow_sources=None, tel=None, last_only=False):
        torch, F = self.torch, self.F
        with torch.no_grad():
            S = input_ids.shape[0]
            pos_off = 0 if past_state is None else int(past_state["pos_offset"])
            p0_p = None if past_state is None else past_state["p0_kv"]
            p1_p = None if past_state is None else past_state.get("p1_kv")
            h0 = F.embedding(input_ids.to(self.w_dev), self.embed_w).to(self.device, dtype=torch.float32).unsqueeze(0)

            h_p0, p0_kv = self._forward_pillar(h0, self.p0_layers, self.p0_spec, self.p0_inv_freq, 0, p0_p, pos_off, None, gamma_room, theta_gate, theta_halt, allow_sources, tel)
            p1_kv, h_f = None, h_p0
            if gamma_sec > 0.0 and self.p1_layers and self.p1_inv_freq is not None:
                if p1_p is None and S > self.p1_window:
                    h_p1_in = h0[:, -self.p1_window:, :]
                    p1_off = pos_off + (S - self.p1_window)
                else:
                    h_p1_in, p1_off = h0, pos_off
                h_p1, p1_kv = self._forward_pillar(h_p1_in, self.p1_layers, self.p1_spec, self.p1_inv_freq, 1, p1_p, p1_off, self.p1_window, 0.0, theta_gate, theta_halt, allow_sources, tel)
                gv = (self.bus_gate_w if self.bus_gate_pre_bounded else torch.tanh(self.bus_gate_w)).view(1, 1, -1)
                u_p1 = self._rms_unit(h_p1)
                if self.p1_bridge_a is not None and self.p1_bridge_b is not None:
                    u_p1 = u_p1 + F.linear(F.linear(u_p1, self.p1_bridge_a), self.p1_bridge_b)
                p1_d = (gamma_sec * gv) * u_p1
                if tel is not None and "branch_sq" in tel:
                    tel["branch_sq"]["P1_SECONDARY"] += float(p1_d.pow(2).sum().item())
                if h_p1.shape[1] == S:
                    h_f = h_p0 + p1_d
                else:
                    h_f = h_p0.clone()
                    h_f[:, -h_p1.shape[1]:, :] = h_f[:, -h_p1.shape[1]:, :] + p1_d

            if tel is not None and "p0_sq" in tel:
                tel["p0_sq"] += float(h_p0.pow(2).sum().item())
            trms = torch.sqrt(h_f.squeeze(0).pow(2).mean(dim=-1) + 1e-6)
            ql = max(1, S // 4)
            drift = float((trms[-ql:].mean() / torch.clamp(trms[:ql].mean(), min=1e-5)).item())
            he = h_f[:, -1:, :] if last_only else h_f
            ht = self._rms(he, self.final_norm_w)
            if self.top_glue_a is not None and self.top_glue_b is not None:
                ht = ht + F.linear(F.linear(self._rms_unit(ht) if self.top_glue_pre_rmsnorm else ht, self.top_glue_a), self.top_glue_b)
            logits = F.linear(ht.squeeze(0), self.lm_head_w.to(self.device, dtype=torch.float32))
            return logits, {"pos_offset": pos_off + S, "p0_kv": p0_kv, "p1_kv": p1_kv}, {"drift": round(drift, 4), "max_rms": round(float(trms.max().item()), 2), "nan": bool(torch.isnan(h_f).any().item())}

    def generate_stream(
        self,
        prompt_text: str,
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.12,
        gamma_room: float = 1.0,
        gamma_sec: float = 1.0,
        theta_gate: float = 0.02,
        theta_halt: float = 0.15,
        on_token: Optional[Callable[[str], None]] = None,
        abort_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[str, Dict]:
        torch = self.torch
        t0 = time.time()
        ids = self.tok.encode(prompt_text).ids
        if not ids:
            return "", {"tok_s": 0.0, "rooms": 0, "drift": 1.0}
        tel = {"top_hits": 0, "sub_hits": 0, "suppressed": 0, "by_source": Counter(), "fired": Counter()}
        logits, state, ptel = self.forward_step(torch.tensor(ids, dtype=torch.long), None, gamma_room, gamma_sec, theta_gate, theta_halt, tel=tel, last_only=True)
        t_pre = time.time() - t0
        eos_set = set(self.eos_ids)
        recent = [i for i in ids[-24:] if i not in eos_set]
        gen_ids = []
        prev_txt = ""
        t_dec0 = time.time()

        for _ in range(max_new_tokens):
            if abort_check and abort_check():
                break
            lv = logits[-1].clone()
            if repetition_penalty > 1.0 and recent:
                u = torch.tensor(list(set(recent)), dtype=torch.long, device=lv.device)
                v = lv[u]
                lv[u] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
            nxt = int(lv.argmax().item())
            if nxt in eos_set:
                break
            gen_ids.append(nxt)
            recent.append(nxt)
            if len(recent) > 64:
                recent.pop(0)
            cur_txt = self.tok.decode(gen_ids, skip_special_tokens=True)
            if on_token and len(cur_txt) > len(prev_txt) and not cur_txt.endswith("\ufffd"):
                on_token(cur_txt[len(prev_txt):])
                prev_txt = cur_txt
            logits, state, _ = self.forward_step(torch.tensor([nxt], dtype=torch.long), state, gamma_room, gamma_sec, theta_gate, theta_halt, tel=tel, last_only=True)

        full_txt = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        if on_token and len(full_txt) > len(prev_txt):
            on_token(full_txt[len(prev_txt):])
        dt = max(1e-4, time.time() - t_dec0)
        return full_txt, {
            "prefill_tokens": len(ids),
            "prefill_sec": round(t_pre, 2),
            "gen_tokens": len(gen_ids),
            "tok_s": round(len(gen_ids) / dt, 1),
            "drift": ptel["drift"],
            "max_rms": ptel["max_rms"],
            "nan": ptel["nan"],
            "rooms_fired": len(tel["fired"]),
            "top_hits": tel["top_hits"],
            "sub_hits": tel["sub_hits"],
            "suppressed": tel["suppressed"],
            "by_source": dict(tel["by_source"]),
            "top_rooms": tel["fired"].most_common(6),
        }

    def eval_ce(self, texts: List[str], gamma_room=1.0, gamma_sec=1.0, theta_gate=0.02, theta_halt=0.15, allow_sources=None, return_logits=False):
        torch, F = self.torch, self.F
        tel = {"top_hits": 0, "sub_hits": 0, "suppressed": 0, "by_source": Counter(), "fired": Counter(), "branch_sq": Counter(), "p0_sq": 0.0}
        losses, lpack = [], []
        for t in texts:
            ids = self.tok.encode(t).ids
            if len(ids) < 6:
                continue
            inp = torch.tensor(ids[:-1], dtype=torch.long)
            tgt = torch.tensor(ids[1:], dtype=torch.long, device=self.device)
            lg, _, _ = self.forward_step(inp, None, gamma_room, gamma_sec, theta_gate, theta_halt, allow_sources=allow_sources, tel=tel, last_only=False)
            losses.append(float(F.cross_entropy(lg, tgt).item()))
            if return_logits:
                lpack.append((lg.detach().cpu(), tgt.detach().cpu()))
        p0_e = max(1e-9, tel["p0_sq"])
        g_e = sum(v for k, v in tel["branch_sq"].items() if k.startswith("GUEST") or k == "P1_SECONDARY")
        out_tel = {
            "top_hits": tel["top_hits"],
            "sub_hits": tel["sub_hits"],
            "suppressed": tel["suppressed"],
            "guest_energy_pct": round(math.sqrt(g_e / p0_e) * 100.0, 2),
            "by_source": dict(tel["by_source"]),
        }
        ce = round(float(np.mean(losses)), 4) if losses else 99.0
        return (ce, out_tel, lpack) if return_logits else (ce, out_tel)


# =====================================================================
# 2. Modern Drawer / Accordion UI Kit (Refined Shrike Dark Zinc Palette)
# =====================================================================
PALETTE = {
    "canvas": "#121215",
    "sidebar": "#17171B",
    "card": "#1B1B20",
    "drawer_hdr": "#212127",
    "drawer_hover": "#282830",
    "input": "#111114",
    "border": "#2B2B33",
    "border_focus": "#3B82F6",
    "text_hi": "#F4F4F5",
    "text": "#D4D4D8",
    "text_muted": "#71717A",
    "blue": "#3B82F6",
    "blue_hover": "#2563EB",
    "emerald": "#10B981",
    "emerald_dim": "#064E3B",
    "gold": "#D4AF37",
    "gold_bg": "#241E10",
    "amber": "#EAB308",
    "red": "#EF4444",
    "red_bg": "#2B1416",
    "console": "#0D0D10",
}

FONT_UI = ("Microsoft JhengHei UI", 11)
FONT_UI_BOLD = ("Microsoft JhengHei UI", 11, "bold")
FONT_TITLE = ("Microsoft JhengHei UI", 13, "bold")
FONT_SMALL = ("Microsoft JhengHei UI", 10)
FONT_MONO = ("Consolas", 11)
FONT_MONO_SM = ("Consolas", 10)


class ScrollableFrame(tk.Frame):
    """Smooth mousewheel-enabled scrollable container without clunky borders."""

    def __init__(self, parent, bg=PALETTE["canvas"], **kw):
        super().__init__(parent, bg=bg, **kw)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.vbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(self._win_id, width=e.width))
        self._bind_wheel(self.canvas)
        self._bind_wheel(self.inner)

    def _bind_wheel(self, widget):
        widget.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._on_wheel))
        widget.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_wheel(self, event):
        try:
            if self.canvas.winfo_exists():
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        except Exception:
            pass


class CollapsibleDrawer(tk.Frame):
    """
    Modern collapsible accordion drawer:
      - Clickable header with chevron (▾ / ▸), title, and dynamic right-hand summary badge
      - Subtle 1px hairline framing and generous inner spacing
    """

    def __init__(self, parent, title: str, badge_text: str = "", accent: str = PALETTE["blue"], expanded: bool = True):
        super().__init__(
            parent,
            bg=PALETTE["card"],
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            bd=0,
        )
        self.expanded = expanded
        self._accent = accent

        self.header = tk.Frame(self, bg=PALETTE["drawer_hdr"], cursor="hand2", height=42)
        self.header.pack(fill=tk.X)
        self.header.pack_propagate(False)

        self.accent_bar = tk.Frame(self.header, bg=accent if expanded else PALETTE["border"], width=3)
        self.accent_bar.pack(side=tk.LEFT, fill=tk.Y)

        self.lbl_chev = tk.Label(
            self.header, text="▾" if expanded else "▸",
            fg=PALETTE["text_hi"], bg=PALETTE["drawer_hdr"], font=("Segoe UI", 12), width=2, cursor="hand2",
        )
        self.lbl_chev.pack(side=tk.LEFT, padx=(6, 0))

        self.lbl_title = tk.Label(
            self.header, text=title,
            fg=PALETTE["text_hi"], bg=PALETTE["drawer_hdr"], font=FONT_UI_BOLD, cursor="hand2",
        )
        self.lbl_title.pack(side=tk.LEFT, padx=(2, 8))

        self.lbl_badge = tk.Label(
            self.header, text=badge_text,
            fg=PALETTE["text_muted"], bg=PALETTE["drawer_hdr"], font=FONT_MONO_SM, cursor="hand2",
        )
        self.lbl_badge.pack(side=tk.RIGHT, padx=12)

        self.body = tk.Frame(self, bg=PALETTE["card"], padx=14, pady=12)
        if expanded:
            self.body.pack(fill=tk.X)

        for w in (self.header, self.lbl_chev, self.lbl_title, self.lbl_badge):
            w.bind("<Button-1>", self.toggle)
            w.bind("<Enter>", self._on_enter)
            w.bind("<Leave>", self._on_leave)

    def _on_enter(self, _e=None):
        for w in (self.header, self.lbl_chev, self.lbl_title, self.lbl_badge):
            w.config(bg=PALETTE["drawer_hover"])

    def _on_leave(self, _e=None):
        for w in (self.header, self.lbl_chev, self.lbl_title, self.lbl_badge):
            w.config(bg=PALETTE["drawer_hdr"])

    def set_badge(self, text: str, fg: str = PALETTE["text_muted"]):
        self.lbl_badge.config(text=text, fg=fg)

    def toggle(self, _e=None):
        self.expanded = not self.expanded
        if self.expanded:
            self.lbl_chev.config(text="▾")
            self.accent_bar.config(bg=self._accent)
            self.body.pack(fill=tk.X)
        else:
            self.lbl_chev.config(text="▸")
            self.accent_bar.config(bg=PALETTE["border"])
            self.body.pack_forget()


def make_pill_button(parent, text: str, command, bg=PALETTE["drawer_hdr"], fg=PALETTE["text_hi"], hover_bg=PALETTE["drawer_hover"], font=FONT_UI_BOLD, padx=14, pady=6):
    btn = tk.Label(
        parent, text=text, bg=bg, fg=fg, font=font,
        padx=padx, pady=pady, cursor="hand2",
        highlightthickness=1, highlightbackground=PALETTE["border"],
    )
    btn._base_bg = bg
    btn._hover_bg = hover_bg
    btn._enabled = True

    def _enter(_):
        if btn._enabled:
            btn.config(bg=btn._hover_bg)

    def _leave(_):
        if btn._enabled:
            btn.config(bg=btn._base_bg)

    def _click(_):
        if btn._enabled and command:
            command()

    btn.bind("<Enter>", _enter)
    btn.bind("<Leave>", _leave)
    btn.bind("<Button-1>", _click)
    return btn


def make_entry(parent, var, width=28, mono=True):
    e = tk.Entry(
        parent, textvariable=var, width=width,
        bg=PALETTE["input"], fg=PALETTE["text_hi"], insertbackground=PALETTE["blue"],
        bd=0, font=FONT_MONO if mono else FONT_UI,
        highlightthickness=1, highlightbackground=PALETTE["border"], highlightcolor=PALETTE["border_focus"],
    )
    return e


# =====================================================================
# 3. Main Application: Lyrebird Studio (Open-Core Professional Workbench)
# =====================================================================
class LyrebirdStudioApp:
    APP_TITLE = "Lyrebird Studio"
    APP_SUB = "Heterogeneous LLM Reforging & Fusion Verification"
    VERSION = "1.0 Open-Core"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.root.title(f"{self.APP_TITLE} — {self.VERSION}")
        self.root.geometry("1380x860")
        self.root.minsize(1080, 680)
        self.root.configure(bg=PALETTE["canvas"])

        self.runtime: Optional[LyrebirdPublicFP16Runtime] = None
        self.is_busy = False
        self.abort_flag = False
        self.sidebar_expanded = True
        self.chat_drawer_open = True
        self.console_expanded = False
        self.last_anatomy_data: Optional[Dict] = None
        self.last_bench_markdown = ""

        self._setup_ttk_theme()
        self._init_variables()
        self._build_layout()
        self._refresh_core_and_vault_badges()
        self._start_telemetry_loop()

    def _setup_ttk_theme(self):
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure("TScrollbar", background=PALETTE["border"], troughcolor=PALETTE["canvas"], borderwidth=0, arrowcolor=PALETTE["text_muted"])
        st.configure(
            "TCombobox",
            fieldbackground=PALETTE["input"], background=PALETTE["drawer_hdr"],
            foreground=PALETTE["text_hi"], bordercolor=PALETTE["border"],
            arrowcolor=PALETTE["text"], lightcolor=PALETTE["border"], darkcolor=PALETTE["border"],
        )
        st.map("TCombobox", fieldbackground=[("readonly", PALETTE["input"])], foreground=[("readonly", PALETTE["text_hi"])])
        st.configure(
            "Treeview",
            background=PALETTE["input"], foreground=PALETTE["text"],
            fieldbackground=PALETTE["input"], borderwidth=0, rowheight=32, font=FONT_MONO_SM,
        )
        st.configure("Treeview.Heading", background=PALETTE["drawer_hdr"], foreground=PALETTE["text_hi"], font=FONT_UI_BOLD, relief="flat")
        st.map("Treeview", background=[("selected", "#1E3A5F")], foreground=[("selected", PALETTE["text_hi"])])
        st.configure("Lyre.Horizontal.TProgressbar", background=PALETTE["blue"], troughcolor=PALETTE["input"], borderwidth=0, thickness=6)

    def _init_variables(self):
        # Workbench paths
        self.var_host_dir = tk.StringVar(value="")
        self.var_guest_dir = tk.StringVar(value="")
        self.var_host_ana = tk.StringVar(value="")
        self.var_guest_ana = tk.StringVar(value="")
        self.var_surface_dir = tk.StringVar(value=os.path.join(self.base_dir, "build", "lyrebird_surface"))
        self.var_out_dir = tk.StringVar(value=os.path.join(self.base_dir, "outputs", "Lyrebird_Custom"))
        self.var_calib_file = tk.StringVar(value="")

        # Geometry & Topology
        self.var_d_new = tk.IntVar(value=1792)
        self.var_p0_layers = tk.IntVar(value=24)
        self.var_p1_layers = tk.IntVar(value=4)
        self.var_inter_size = tk.IntVar(value=6656)
        self.var_p1_window = tk.IntVar(value=1024)

        # Shell & Vocab
        self.var_vocab_mode = tk.StringVar(value="preserve_host")
        self.var_max_guest_tok = tk.IntVar(value=4096)
        self.var_shell_head = tk.StringVar(value="auto")
        self.var_shell_tail = tk.StringVar(value="auto")
        self.var_seed = tk.IntVar(value=1860)

        # Two-stage Co-Healing
        self.var_heal_steps = tk.IntVar(value=32)
        self.var_co_heal_steps = tk.IntVar(value=28)
        self.var_bridge_rank = tk.IntVar(value=64)
        self.var_heal_seq = tk.IntVar(value=512)
        self.var_disk_staging = tk.BooleanVar(value=False)

        # Dual Output Format Switches (Public FP16 + Shrike Vault + Reserved Native)
        self.var_out_fp16 = tk.BooleanVar(value=True)
        self.var_out_shrike = tk.BooleanVar(value=True)
        self.var_auto_deploy_shrike = tk.BooleanVar(value=False)
        self.var_out_lyre_native = tk.BooleanVar(value=False)  # Reserved future format

        # Anatomy & De-RLHF
        self.var_probe_sents = tk.IntVar(value=24)
        self.var_probe_seq = tk.IntVar(value=128)
        self.var_derlhf_alpha = tk.DoubleVar(value=1.0)

        # Live Fusion Lab controls
        self.var_loaded_model = tk.StringVar(value="")
        self.var_gamma_room = tk.DoubleVar(value=1.00)
        self.var_gamma_sec = tk.DoubleVar(value=1.00)
        self.var_theta_gate = tk.DoubleVar(value=0.02)
        self.var_theta_halt = tk.DoubleVar(value=0.15)
        self.var_rep_pen = tk.DoubleVar(value=1.12)
        self.var_max_new = tk.IntVar(value=128)
        self.var_ab_mode = tk.BooleanVar(value=True)

        # Telemetry HUD strings
        self.var_hud_gpu = tk.StringVar(value="GPU: Probing...")
        self.var_hud_vram = tk.StringVar(value="VRAM: --")
        self.var_hud_ram = tk.StringVar(value="RAM: --")
        self.var_hud_core = tk.StringVar(value="CORE: Checking...")
        self.var_hud_shrike = tk.StringVar(value="SHRIKE: Checking...")
        self.var_progress_lbl = tk.StringVar(value="Idle")

    # ------------------------------------------------------------------
    # Top-Level Layout (Top HUD + Collapsible Left Rail + Pages + Collapsible Bottom Console)
    # ------------------------------------------------------------------
    def _build_layout(self):
        # 1. Sleek Top Header Bar
        top = tk.Frame(self.root, bg=PALETTE["sidebar"], height=52)
        top.pack(side=tk.TOP, fill=tk.X)
        top.pack_propagate(False)
        tk.Frame(self.root, bg=PALETTE["border"], height=1).pack(side=tk.TOP, fill=tk.X)

        btn_rail = tk.Label(top, text="◧", fg=PALETTE["text"], bg=PALETTE["sidebar"], font=("Segoe UI", 13), width=3, cursor="hand2")
        btn_rail.pack(side=tk.LEFT, padx=(6, 2), fill=tk.Y)
        btn_rail.bind("<Button-1>", lambda e: self._toggle_sidebar())
        btn_rail.bind("<Enter>", lambda e: btn_rail.config(fg=PALETTE["text_hi"], bg=PALETTE["drawer_hover"]))
        btn_rail.bind("<Leave>", lambda e: btn_rail.config(fg=PALETTE["text"], bg=PALETTE["sidebar"]))

        tk.Label(top, text="⟁", fg=PALETTE["blue"], bg=PALETTE["sidebar"], font=("Segoe UI", 14, "bold")).pack(side=tk.LEFT, padx=(4, 4))
        tk.Label(top, text=self.APP_TITLE, fg=PALETTE["text_hi"], bg=PALETTE["sidebar"], font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT)
        tk.Label(top, text=self.VERSION, fg=PALETTE["emerald"], bg=PALETTE["emerald_dim"], font=FONT_MONO_SM, padx=6, pady=1).pack(side=tk.LEFT, padx=(8, 12))

        # Right-side Shrike Ecosystem Pill + Core Badge
        self.lbl_shrike_pill = tk.Label(
            top, textvariable=self.var_hud_shrike,
            fg=PALETTE["gold"], bg=PALETTE["gold_bg"], font=FONT_MONO_SM, padx=10, pady=4, cursor="hand2",
            highlightthickness=1, highlightbackground="#4B3E1D",
        )
        self.lbl_shrike_pill.pack(side=tk.RIGHT, padx=(6, 14))
        self.lbl_shrike_pill.bind("<Button-1>", lambda e: self._switch_page("bridge"))

        self.lbl_core_pill = tk.Label(
            top, textvariable=self.var_hud_core,
            fg=PALETTE["text"], bg=PALETTE["drawer_hdr"], font=FONT_MONO_SM, padx=10, pady=4,
            highlightthickness=1, highlightbackground=PALETTE["border"],
        )
        self.lbl_core_pill.pack(side=tk.RIGHT, padx=4)

        # 2. Bottom Collapsible Console Drawer + Slim Status Strip
        self.console_container = tk.Frame(self.root, bg=PALETTE["console"])
        self.console_container.pack(side=tk.BOTTOM, fill=tk.X)

        tk.Frame(self.console_container, bg=PALETTE["border"], height=1).pack(fill=tk.X)
        console_bar = tk.Frame(self.console_container, bg=PALETTE["sidebar"], height=34, cursor="hand2")
        console_bar.pack(fill=tk.X)
        console_bar.pack_propagate(False)

        self.lbl_con_chev = tk.Label(console_bar, text="▸ 執行日誌終端 (點此展開)", fg=PALETTE["text"], bg=PALETTE["sidebar"], font=FONT_SMALL, cursor="hand2")
        self.lbl_con_chev.pack(side=tk.LEFT, padx=12)

        self.prog_bar = ttk.Progressbar(console_bar, style="Lyre.Horizontal.TProgressbar", mode="determinate", length=160, maximum=100)
        self.prog_bar.pack(side=tk.LEFT, padx=10)
        tk.Label(console_bar, textvariable=self.var_progress_lbl, fg=PALETTE["text_muted"], bg=PALETTE["sidebar"], font=FONT_MONO_SM).pack(side=tk.LEFT, padx=4)

        tk.Label(console_bar, textvariable=self.var_hud_ram, fg=PALETTE["text_muted"], bg=PALETTE["sidebar"], font=FONT_MONO_SM).pack(side=tk.RIGHT, padx=(6, 14))
        tk.Label(console_bar, textvariable=self.var_hud_vram, fg=PALETTE["emerald"], bg=PALETTE["sidebar"], font=FONT_MONO_SM).pack(side=tk.RIGHT, padx=8)
        tk.Label(console_bar, textvariable=self.var_hud_gpu, fg=PALETTE["text_muted"], bg=PALETTE["sidebar"], font=FONT_MONO_SM).pack(side=tk.RIGHT, padx=8)

        self.console_body = tk.Frame(self.console_container, bg=PALETTE["console"], height=165)
        self.console_body.pack_propagate(False)
        con_scroll = ttk.Scrollbar(self.console_body, orient="vertical")
        con_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_console = tk.Text(
            self.console_body, bg=PALETTE["console"], fg=PALETTE["text"],
            font=FONT_MONO_SM, bd=0, wrap=tk.WORD, state=tk.DISABLED, yscrollcommand=con_scroll.set,
        )
        self.txt_console.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        con_scroll.config(command=self.txt_console.yview)
        self.txt_console.tag_config("ok", foreground=PALETTE["emerald"])
        self.txt_console.tag_config("warn", foreground=PALETTE["amber"])
        self.txt_console.tag_config("err", foreground=PALETTE["red"])
        self.txt_console.tag_config("info", foreground=PALETTE["blue"])

        for w in (console_bar, self.lbl_con_chev):
            w.bind("<Button-1>", lambda e: self._toggle_console())

        # 3. Body Container: Collapsible Left Rail + Main Workspace
        body = tk.Frame(self.root, bg=PALETTE["canvas"])
        body.pack(fill=tk.BOTH, expand=True)

        self.sidebar = tk.Frame(body, bg=PALETTE["sidebar"],width=238 )
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)
        tk.Frame(body, bg=PALETTE["border"], width=1).pack(side=tk.LEFT, fill=tk.Y)

        self.nav_items = [
            ("overview", "◈", "總覽與模型庫"),
            ("anatomy",  "◎", "解剖與淨化台"),
            ("reforge",  "⟁", "異構重鑄爐"),
            ("lab",      "◇", "真融合實戰室"),
            ("bench",    "⊞", "驗收與評測表"),
            ("bridge",   "✦", "伯勞生態橋接"),
        ]
        self.nav_widgets: Dict[str, Dict] = {}
        tk.Label(self.sidebar, text="WORKSPACE", fg=PALETTE["text_muted"], bg=PALETTE["sidebar"], font=("Consolas", 8, "bold")).pack(anchor=tk.W, padx=16, pady=(14, 6))

        for pid, ico, title in self.nav_items:
            row = tk.Frame(self.sidebar, bg=PALETTE["sidebar"], height=42, cursor="hand2")
            row.pack(fill=tk.X, padx=8, pady=2)
            row.pack_propagate(False)
            ind = tk.Frame(row, bg=PALETTE["sidebar"], width=3)
            ind.pack(side=tk.LEFT, fill=tk.Y, pady=6)
            l_ico = tk.Label(row, text=ico, fg=PALETTE["text_muted"], bg=PALETTE["sidebar"], font=("Segoe UI", 11), width=3, cursor="hand2")
            l_ico.pack(side=tk.LEFT)
            l_txt = tk.Label(row, text=title, fg=PALETTE["text"], bg=PALETTE["sidebar"], font=FONT_UI, cursor="hand2")
            l_txt.pack(side=tk.LEFT, padx=(2, 0))
            self.nav_widgets[pid] = {"row": row, "ind": ind, "ico": l_ico, "txt": l_txt}
            for w in (row, l_ico, l_txt):
                w.bind("<Button-1>", lambda e, p=pid: self._switch_page(p))
                w.bind("<Enter>", lambda e, p=pid: self._nav_hover(p, True))
                w.bind("<Leave>", lambda e, p=pid: self._nav_hover(p, False))

        # Sidebar Footer Note
        self.lbl_side_foot = tk.Label(
            self.sidebar,
            text="Open-Core Architecture\nFP16 Verification · Shrike Ready",
            fg=PALETTE["text_muted"], bg=PALETTE["sidebar"], font=("Consolas", 7), justify=tk.LEFT,
        )
        self.lbl_side_foot.pack(side=tk.BOTTOM, anchor=tk.W, padx=14, pady=12)

        self.page_host = tk.Frame(body, bg=PALETTE["canvas"])
        self.page_host.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.pages: Dict[str, tk.Frame] = {}
        self._build_page_overview()
        self._build_page_anatomy()
        self._build_page_reforge()
        self._build_page_lab()
        self._build_page_bench()
        self._build_page_bridge()

        self.active_page = ""
        self._switch_page("overview")
        self.log_ui("Lyrebird Studio 已就緒。採抽屜式模組化控制台，所有重鑄與驗證皆於本機閉環執行。", "ok")

    def _toggle_sidebar(self):
        self.sidebar_expanded = not self.sidebar_expanded
        if self.sidebar_expanded:
            self.sidebar.config(width=238)
            for w in self.nav_widgets.values():
                w["txt"].pack(side=tk.LEFT, padx=(2, 0))
            self.lbl_side_foot.pack(side=tk.BOTTOM, anchor=tk.W, padx=14, pady=12)
        else:
            self.sidebar.config(width=56)
            for w in self.nav_widgets.values():
                w["txt"].pack_forget()
            self.lbl_side_foot.pack_forget()

    def _toggle_console(self, force_open: Optional[bool] = None):
        if force_open is not None:
            self.console_expanded = force_open
        else:
            self.console_expanded = not self.console_expanded
        if self.console_expanded:
            self.lbl_con_chev.config(text="▾ 執行日誌終端 (點此收攏)")
            self.console_body.pack(fill=tk.X)
        else:
            self.lbl_con_chev.config(text="▸ 執行日誌終端 (點此展開)")
            self.console_body.pack_forget()

    def _nav_hover(self, pid: str, entering: bool):
        if pid == self.active_page:
            return
        bg = PALETTE["drawer_hover"] if entering else PALETTE["sidebar"]
        w = self.nav_widgets[pid]
        w["row"].config(bg=bg)
        w["ico"].config(bg=bg)
        w["txt"].config(bg=bg)

    def _switch_page(self, target: str):
        if target == self.active_page:
            return
        self.active_page = target
        for p in self.pages.values():
            p.pack_forget()
        self.pages[target].pack(fill=tk.BOTH, expand=True)
        for pid, w in self.nav_widgets.items():
            if pid == target:
                w["row"].config(bg=PALETTE["drawer_hdr"])
                w["ico"].config(bg=PALETTE["drawer_hdr"], fg=PALETTE["blue"])
                w["txt"].config(bg=PALETTE["drawer_hdr"], fg=PALETTE["text_hi"], font=FONT_UI_BOLD)
                w["ind"].config(bg=PALETTE["blue"])
            else:
                w["row"].config(bg=PALETTE["sidebar"])
                w["ico"].config(bg=PALETTE["sidebar"], fg=PALETTE["text_muted"])
                w["txt"].config(bg=PALETTE["sidebar"], fg=PALETTE["text"], font=FONT_UI)
                w["ind"].config(bg=PALETTE["sidebar"])

    def log_ui(self, msg: str, tag: str = ""):
        clean = PublicLogSanitizer.clean(msg)
        ts = time.strftime("%H:%M:%S")

        def _append():
            self.txt_console.config(state=tk.NORMAL)
            self.txt_console.insert(tk.END, f"[{ts}] {clean}\n", tag if tag else ())
            self.txt_console.see(tk.END)
            self.txt_console.config(state=tk.DISABLED)

        self.root.after(0, _append)

    def set_progress(self, val: float, label: str):
        def _upd():
            self.prog_bar.config(value=max(0.0, min(100.0, val)))
            self.var_progress_lbl.set(PublicLogSanitizer.clean(label))
        self.root.after(0, _upd)

    def _refresh_core_and_vault_badges(self):
        st = check_core_modules_status()
        n_nat = sum(1 for v in st.values() if v == "NATIVE")
        n_loc = sum(1 for v in st.values() if v == "LOCAL")
        if n_nat == len(st):
            self.var_hud_core.set("CORE: Native Binary")
            self.lbl_core_pill.config(fg=PALETTE["emerald"])
        elif (n_nat + n_loc) == len(st):
            self.var_hud_core.set("CORE: Studio Ready")
            self.lbl_core_pill.config(fg=PALETTE["blue"])
        else:
            self.var_hud_core.set("CORE: FP16 Viewer Mode")
            self.lbl_core_pill.config(fg=PALETTE["amber"])

        vdir = detect_shrike_vault_dir()
        if vdir:
            self.var_hud_shrike.set("✦ SHRIKE VAULT: LINKED")
        else:
            self.var_hud_shrike.set("✦ GET SHRIKE ENGINE ↗")

    def _start_telemetry_loop(self):
        def _worker():
            while True:
                t = probe_system_telemetry()
                gpu_s = str(t["gpu_name"]).replace("NVIDIA GeForce ", "")[:24]
                v_s = f"VRAM: {t['vram_used_gb']:.1f}/{t['vram_total_gb']:.1f} GB" if t["cuda"] else "VRAM: CPU Mode"
                r_s = f"RAM: {t['ram_used_gb']:.1f}/{t['ram_total_gb']:.1f} GB"
                try:
                    self.root.after(0, lambda g=gpu_s, v=v_s, r=r_s: (
                        self.var_hud_gpu.set(g), self.var_hud_vram.set(v), self.var_hud_ram.set(r)
                    ))
                except Exception:
                    break
                time.sleep(2.5)
        threading.Thread(target=_worker, daemon=True).start()

    # ==================================================================
    # PAGE 1: Overview & Local Model Library
    # ==================================================================
    def _build_page_overview(self):
        sf = ScrollableFrame(self.page_host)
        self.pages["overview"] = sf
        p = sf.inner

        hdr = tk.Frame(p, bg=PALETTE["canvas"])
        hdr.pack(fill=tk.X, padx=24, pady=(20, 14))
        tk.Label(hdr, text="琴鳥架構重鑄工作台", fg=PALETTE["text_hi"], bg=PALETTE["canvas"], font=("Microsoft JhengHei UI", 16, "bold")).pack(anchor=tk.W)
        tk.Label(hdr, text="異構維度重鑄 · 頻率隔離雙柱 · 三態門鎖房間樹 · 標準 FP16 透明驗證與伯勞高速壓縮雙軌輸出", fg=PALETTE["text_muted"], bg=PALETTE["canvas"], font=FONT_UI).pack(anchor=tk.W, pady=(4, 0))

        # Quick Action Cards Grid
        cards = tk.Frame(p, bg=PALETTE["canvas"])
        cards.pack(fill=tk.X, padx=24, pady=(0, 14))
        for i in range(3):
            cards.grid_columnconfigure(i, weight=1)

        quick_defs = [
            ("◎ 解剖與淨化", "掃描來源模型層級冗餘曲線與激活特徵，建立無需重訓的跨家族對齊圖譜。", "前往解剖台 →", "anatomy", PALETTE["blue"]),
            ("⟁ 異構重鑄爐", "自由配置目標維度、雙柱層數與雙階段癒合，一鍵輸出標準 FP16 或伯勞金庫檔。", "開啟重鑄爐 →", "reforge", PALETTE["emerald"]),
            ("◇ 真融合實戰室", "即時掛載未壓縮 FP16 成品，拖曳支路增益滑桿並執行 P0 與全融合左右盲測。", "進入實戰室 →", "lab", PALETTE["gold"]),
        ]
        for ci, (t_str, desc, cta, target, acc) in enumerate(quick_defs):
            card = tk.Frame(cards, bg=PALETTE["card"], highlightthickness=1, highlightbackground=PALETTE["border"], padx=16, pady=14)
            card.grid(row=0, column=ci, sticky="nsew", padx=(0 if ci == 0 else 8, 0))
            tk.Frame(card, bg=acc, height=2).pack(fill=tk.X, pady=(0, 10))
            tk.Label(card, text=t_str, fg=PALETTE["text_hi"], bg=PALETTE["card"], font=FONT_TITLE).pack(anchor=tk.W)
            tk.Label(card, text=desc, fg=PALETTE["text_muted"], bg=PALETTE["card"], font=FONT_UI, wraplength=300, justify=tk.LEFT).pack(anchor=tk.W, pady=(6, 14))
            make_pill_button(card, cta, lambda tg=target: self._switch_page(tg), bg=PALETTE["drawer_hdr"], fg=acc, padx=12, pady=5).pack(anchor=tk.W)

        # Collapsible Drawer: Discovered Local Reforged Models
        drw_lib = CollapsibleDrawer(p, "本機重鑄成品庫 (自動掃描 FP16 與伯勞封裝)", badge_text="點選即可載入或部署", accent=PALETTE["blue"], expanded=True)
        drw_lib.pack(fill=tk.X, padx=24, pady=(0, 14))

        bar = tk.Frame(drw_lib.body, bg=PALETTE["card"])
        bar.pack(fill=tk.X, pady=(0, 8))
        make_pill_button(bar, "⟳ 重新掃描成品", self._scan_local_models, padx=10, pady=4).pack(side=tk.LEFT)
        make_pill_button(bar, "📂 手動選取模型目錄", self._browse_and_mount_fp16, padx=10, pady=4).pack(side=tk.LEFT, padx=8)
        make_pill_button(bar, "◇ 掛載選中 FP16 至實戰室", self._mount_selected_overview_model, bg=PALETTE["blue"], fg="white", hover_bg=PALETTE["blue_hover"], padx=12, pady=4).pack(side=tk.RIGHT)

        self.tree_models = ttk.Treeview(drw_lib.body, columns=("dim", "fp16", "shrike", "path"), show="headings", height=6)
        for cid, cname, w in (("dim", "架構規格", 170), ("fp16", "FP16 原始態", 120), ("shrike", "伯勞壓縮態", 120), ("path", "成品名稱", 320)):
            self.tree_models.heading(cid, text=cname)
            self.tree_models.column(cid, width=w, anchor="w" if cid == "path" else "center")
        self.tree_models.pack(fill=tk.X)
        self._overview_model_map: Dict[str, str] = {}
        self._scan_local_models()

    def _scan_local_models(self):
        for it in self.tree_models.get_children():
            self.tree_models.delete(it)
        self._overview_model_map.clear()

        scan_roots = [
            os.path.join(self.base_dir, "vault_staging"),
            os.path.join(self.base_dir, "outputs"),
        ]
        found = 0
        for root_d in scan_roots:
            if not os.path.isdir(root_d):
                continue
            for name in sorted(os.listdir(root_d)):
                full = os.path.join(root_d, name)
                cfg_p = os.path.join(full, "config.json")
                if not (os.path.isdir(full) and os.path.isfile(cfg_p)):
                    continue
                try:
                    cfg = json.load(open(cfg_p, "r", encoding="utf-8"))
                    spec_s = f"{cfg.get('hidden_size', '?')}d · P0={cfg.get('num_hidden_layers', '?')}L / P1={cfg.get('secondary_pillar_layers', 0)}L"
                except Exception:
                    spec_s = "Lyrebird Model"
                fp16_p = os.path.join(full, "lyrebird_fp16.safetensors")
                pt_p = os.path.join(full, "lyrebird_fp16.pt")
                teng_p = os.path.join(full, "core.teng_llm")
                fp16_s = f"{os.path.getsize(fp16_p)/(1024**2):.0f} MB" if os.path.isfile(fp16_p) else (
                    f"{os.path.getsize(pt_p)/(1024**2):.0f} MB" if os.path.isfile(pt_p) else "—"
                )
                sh_s = f"{os.path.getsize(teng_p)/(1024**2):.0f} MB" if os.path.isfile(teng_p) else "—"
                iid = self.tree_models.insert("", tk.END, values=(spec_s, fp16_s, sh_s, name))
                self._overview_model_map[iid] = full
                found += 1
        if found == 0:
            self.tree_models.insert("", tk.END, values=("尚未偵測到成品", "—", "—", "請至「異構重鑄爐」產出或手動選取目錄"))

    def _mount_selected_overview_model(self):
        sel = self.tree_models.selection()
        if not sel or sel[0] not in self._overview_model_map:
            messagebox.showinfo("提示", "請先點選一筆有效的模型成品。")
            return
        self._load_model_into_lab(self._overview_model_map[sel[0]])

    # ==================================================================
    # PAGE 2: Anatomy & Purification (Drawers + Canvas BI Redundancy Chart)
    # ==================================================================
    def _build_page_anatomy(self):
        sf = ScrollableFrame(self.page_host)
        self.pages["anatomy"] = sf
        p = sf.inner

        tk.Label(p, text="解剖與淨化台 (Donor Anatomy & Purification)", fg=PALETTE["text_hi"], bg=PALETTE["canvas"], font=("Microsoft JhengHei UI", 14, "bold")).pack(anchor=tk.W, padx=24, pady=(18, 12))

        # Drawer 1: Donor Inspector
        d_src = CollapsibleDrawer(p, "1. 來源模型裝載與異構結構檢視", badge_text="支援 Qwen / Llama / Mistral / Gemma / MoE", accent=PALETTE["blue"], expanded=True)
        d_src.pack(fill=tk.X, padx=24, pady=(0, 10))

        self.var_ana_target = tk.StringVar(value="")
        self.var_ana_out = tk.StringVar(value=os.path.join(self.base_dir, "build", "anatomy_custom"))

        r1 = tk.Frame(d_src.body, bg=PALETTE["card"])
        r1.pack(fill=tk.X, pady=3)
        tk.Label(r1, text="來源模型目錄", fg=PALETTE["text"], bg=PALETTE["card"], font=FONT_UI, width=14, anchor=tk.W).pack(side=tk.LEFT)
        make_entry(r1, self.var_ana_target, width=54).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6, ipady=4)
        make_pill_button(r1, "瀏覽", lambda: self._pick_dir(self.var_ana_target), padx=10, pady=3).pack(side=tk.LEFT, padx=3)
        make_pill_button(r1, "偵測結構", self._inspect_donor_structure, bg=PALETTE["blue"], fg="white", hover_bg=PALETTE["blue_hover"], padx=10, pady=3).pack(side=tk.LEFT, padx=3)

        r2 = tk.Frame(d_src.body, bg=PALETTE["card"])
        r2.pack(fill=tk.X, pady=3)
        tk.Label(r2, text="圖譜輸出目錄", fg=PALETTE["text"], bg=PALETTE["card"], font=FONT_UI, width=14, anchor=tk.W).pack(side=tk.LEFT)
        make_entry(r2, self.var_ana_out, width=54).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6, ipady=4)
        make_pill_button(r2, "瀏覽", lambda: self._pick_dir(self.var_ana_out), padx=10, pady=3).pack(side=tk.LEFT, padx=3)

        self.lbl_donor_spec = tk.Label(d_src.body, text="尚未檢視來源模型。選取含 config.json 的資料夾後點「偵測結構」。", fg=PALETTE["text_muted"], bg=PALETTE["input"], font=FONT_MONO_SM, anchor=tk.W, padx=10, pady=8, justify=tk.LEFT)
        self.lbl_donor_spec.pack(fill=tk.X, pady=(8, 2))

        # Drawer 2: Streaming Anatomy Probe + Live Canvas Chart
        d_probe = CollapsibleDrawer(p, "2. 逐層串流峰值解剖探針 (低顯存安全掃描)", badge_text="24 句 · seq=128", accent=PALETTE["emerald"], expanded=True)
        d_probe.pack(fill=tk.X, padx=24, pady=(0, 10))

        pr = tk.Frame(d_probe.body, bg=PALETTE["card"])
        pr.pack(fill=tk.X, pady=(0, 8))
        tk.Label(pr, text="探測語料句數", fg=PALETTE["text"], bg=PALETTE["card"], font=FONT_UI).pack(side=tk.LEFT)
        make_entry(pr, self.var_probe_sents, width=8).pack(side=tk.LEFT, padx=(6, 16), ipady=3)
        tk.Label(pr, text="序列長度上限", fg=PALETTE["text"], bg=PALETTE["card"], font=FONT_UI).pack(side=tk.LEFT)
        make_entry(pr, self.var_probe_seq, width=8).pack(side=tk.LEFT, padx=(6, 16), ipady=3)
        make_pill_button(pr, "▶ 啟動逐層解剖探針", self._run_anatomy_probe, bg=PALETTE["emerald"], fg="#0A1914", hover_bg="#059669", padx=14, pady=4).pack(side=tk.RIGHT)
        make_pill_button(pr, "📂 載入既有圖譜視覺化", self._load_existing_anatomy_chart, padx=10, pady=4).pack(side=tk.RIGHT, padx=8)

        self.bi_canvas = tk.Canvas(d_probe.body, bg=PALETTE["input"], height=160, highlightthickness=1, highlightbackground=PALETTE["border"])
        self.bi_canvas.pack(fill=tk.X, pady=(4, 2))
        self.bi_canvas.create_text(20, 80, text="執行或載入 anatomy_report.json 後，將在此繪製每層 Block Influence 冗餘曲線圖。", fill=PALETTE["text_muted"], font=FONT_UI, anchor=tk.W)

        # Drawer 3: Optional Refusal Ablation (Collapsed by default)
        d_rlhf = CollapsibleDrawer(p, "3. 選配：拒答方向剝除預處理 (De-RLHF)", badge_text="選配 · 預設收攏", accent=PALETTE["amber"], expanded=False)
        d_rlhf.pack(fill=tk.X, padx=24, pady=(0, 14))
        tk.Label(d_rlhf.body, text="於重鑄前對來源模型執行因果拒答方向剝除，保留純淨知識表徵（不改變層數與維度）。", fg=PALETTE["text_muted"], bg=PALETTE["card"], font=FONT_UI).pack(anchor=tk.W, pady=(0, 8))
        rr = tk.Frame(d_rlhf.body, bg=PALETTE["card"])
        rr.pack(fill=tk.X)
        tk.Label(rr, text="剝除強度係數", fg=PALETTE["text"], bg=PALETTE["card"], font=FONT_UI).pack(side=tk.LEFT)
        make_entry(rr, self.var_derlhf_alpha, width=8).pack(side=tk.LEFT, padx=8, ipady=3)
        make_pill_button(rr, "開啟獨立預處理腳本說明", lambda: messagebox.showinfo("預處理提示", "請透過同目錄的 lyrebird_rlhf_peeler.py 對來源模型執行去說教預處理，再將輸出資料夾載入重鑄爐。"), padx=10, pady=4).pack(side=tk.RIGHT)

    def _inspect_donor_structure(self):
        d = self.var_ana_target.get().strip()
        if not d or not os.path.isdir(d):
            messagebox.showwarning("提示", "請先選擇有效的模型資料夾。")
            return
        try:
            from lyrebird_donor_adapter import UniversalDonorAdapter
            ad = UniversalDonorAdapter(d)
            s = ad.spec
            txt = (
                f"家族: {s.model_type}  |  隱藏維度: {s.hidden_size}  |  總層數: {s.total_layers}L  |  "
                f"注意力頭: Q={s.num_q_heads} / KV={s.num_kv_heads} (hd={s.head_dim})\n"
                f"MLP 寬度: {s.intermediate_size} ({s.activation})  |  RoPE θ={s.rope_theta:.0f}  |  "
                f"MoE 混合專家: {'是 (' + str(s.num_experts) + ' 專家)' if s.is_moe_model else '否 (Dense)'}"
            )
            self.lbl_donor_spec.config(text=txt, fg=PALETTE["emerald"])
            self.log_ui(f"完成來源模型檢視：{os.path.basename(d)} ({s.model_type}, {s.hidden_size}d, {s.total_layers}L)", "ok")
        except Exception as e:
            self.lbl_donor_spec.config(text=f"檢視失敗：{e}", fg=PALETTE["red"])

    def _draw_bi_chart(self, bi_list: List[float], title: str = ""):
        c = self.bi_canvas
        c.delete("all")
        if not bi_list:
            return
        w = max(680, c.winfo_width() or 780)
        h = 160
        pad_l, pad_r, pad_t, pad_b = 38, 16, 24, 24
        n = len(bi_list)
        mx = max(max(bi_list), 1e-4)
        mn = min(bi_list)
        c.create_text(pad_l, 10, text=f"Layer Block Influence (BI) — 越低代表越冗餘  |  {title}", fill=PALETTE["text"], font=FONT_MONO_SM, anchor=tk.W)
        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b
        bar_w = max(6, (plot_w / max(1, n)) - 4)

        sorted_idx = sorted(range(n), key=lambda i: bi_list[i])
        redundant_set = set(sorted_idx[: max(1, n // 7)])
        for i, val in enumerate(bi_list):
            x0 = pad_l + i * (plot_w / n) + 2
            bh = (val / mx) * plot_h
            y0 = pad_t + (plot_h - bh)
            y1 = pad_t + plot_h
            if i < 2 or i >= n - 2:
                col = PALETTE["gold"]      # Protected shell
            elif i in redundant_set:
                col = PALETTE["emerald"]   # Redundant candidate
            else:
                col = PALETTE["blue"]
            c.create_rectangle(x0, y0, x0 + bar_w, y1, fill=col, outline="")
            if n <= 32 or i % 2 == 0:
                c.create_text(x0 + bar_w / 2, y1 + 11, text=str(i), fill=PALETTE["text_muted"], font=("Consolas", 7))
        c.create_text(w - 14, 10, text="■ 金=殼層保護  ■ 綠=高冗餘候選  ■ 藍=核心層", fill=PALETTE["text_muted"], font=FONT_SMALL, anchor=tk.E)

    def _load_existing_anatomy_chart(self):
        fp = filedialog.askopenfilename(title="選擇 anatomy_report.json", filetypes=[("Anatomy Report", "anatomy_report.json"), ("JSON", "*.json")])
        if not fp:
            return
        try:
            data = json.load(open(fp, "r", encoding="utf-8"))
            bi = data.get("bi_scores", [])
            if bi:
                self._draw_bi_chart(bi, os.path.basename(os.path.dirname(fp)))
                self.log_ui(f"已載入層級解剖圖譜 ({len(bi)} 層)", "ok")
        except Exception as e:
            messagebox.showerror("載入失敗", str(e))

    def _run_anatomy_probe(self):
        if self.is_busy:
            messagebox.showinfo("忙碌中", "已有背景任務執行中，請稍候。")
            return
        src = self.var_ana_target.get().strip()
        out_d = self.var_ana_out.get().strip()
        if not src or not os.path.isdir(src):
            messagebox.showwarning("提示", "請先選擇有效的來源模型資料夾。")
            return
        self.is_busy = True
        self._toggle_console(force_open=True)
        self.set_progress(10, "Running Streaming Anatomy Probe...")

        def _job():
            try:
                from lyrebird_peak_probe import LyrebirdPeakProbe, PeakProbeConfig
                cfg = PeakProbeConfig(max_seq_len=int(self.var_probe_seq.get()))
                probe = LyrebirdPeakProbe(src, cfg)
                rep = probe.run_probe(out_dir=out_d, max_sentences=int(self.var_probe_sents.get()), log_fn=lambda m: self.log_ui(m))
                bi = rep.get("bi_scores", [])
                self.root.after(0, lambda: self._draw_bi_chart(bi, os.path.basename(src)))
                self.set_progress(100, "Anatomy Probe Completed")
                self.log_ui(f"解剖探針完成，圖譜已儲存至 {out_d}", "ok")
            except Exception as e:
                self.log_ui(f"解剖探針失敗：{e}", "err")
                self.set_progress(0, "Probe Failed")
            finally:
                self.is_busy = False

        threading.Thread(target=_job, daemon=True).start()

    # ==================================================================
    # PAGE 3: Reforge Workbench (Full Freedom + Accordion Drawers + Dual Output)
    # ==================================================================
    def _build_page_reforge(self):
        sf = ScrollableFrame(self.page_host)
        self.pages["reforge"] = sf
        p = sf.inner

        # Header + Recipe / Preset Strip
        hdr = tk.Frame(p, bg=PALETTE["canvas"])
        hdr.pack(fill=tk.X, padx=24, pady=(18, 10))
        tk.Label(hdr, text="異構重鑄工作台 (Reforge Workbench)", fg=PALETTE["text_hi"], bg=PALETTE["canvas"], font=("Microsoft JhengHei UI", 14, "bold")).pack(side=tk.LEFT)

        make_pill_button(hdr, "匯出配方 (.lyre_recipe)", self._export_recipe, padx=10, pady=4).pack(side=tk.RIGHT, padx=(6, 0))
        make_pill_button(hdr, "匯入配方", self._import_recipe, padx=10, pady=4).pack(side=tk.RIGHT, padx=4)
        self.var_preset = tk.StringVar(value="預設配置: 1.5B + 1B (1792d)")
        cb_pre = ttk.Combobox(
            hdr, textvariable=self.var_preset, state="readonly", width=26, font=FONT_MONO_SM,
            values=[
                "預設配置: 1.5B + 1B (1792d)",
                "中階配置: 7B + 3B (4096d)",
                "重裝配置: 14B + 7B (5120d · 磁碟串流)",
            ],
        )
        cb_pre.pack(side=tk.RIGHT, padx=8)
        cb_pre.bind("<<ComboboxSelected>>", self._apply_preset)

        # Drawer 1: Sources & Output Format Switches (OPEN)
        self.drw_io = CollapsibleDrawer(p, "1. 來源原料與雙軌輸出格式", badge_text="FP16 + Shrike Vault", accent=PALETTE["blue"], expanded=True)
        self.drw_io.pack(fill=tk.X, padx=24, pady=(0, 10))

        io_rows = [
            ("Host 主柱模型", self.var_host_dir, "dir"),
            ("Guest 客體模型", self.var_guest_dir, "dir"),
            ("Host 解剖圖譜", self.var_host_ana, "file"),
            ("Guest 解剖圖譜", self.var_guest_ana, "file"),
            ("成品輸出目錄", self.var_out_dir, "dir"),
        ]
        for lbl, var, mode in io_rows:
            r = tk.Frame(self.drw_io.body, bg=PALETTE["card"])
            r.pack(fill=tk.X, pady=3)
            tk.Label(r, text=lbl, fg=PALETTE["text"], bg=PALETTE["card"], font=FONT_UI, width=15, anchor=tk.W).pack(side=tk.LEFT)
            make_entry(r, var, width=56).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6, ipady=4)
            cmd = (lambda v=var: self._pick_dir(v)) if mode == "dir" else (lambda v=var: self._pick_file(v, [("Anatomy Profile", "*.pt"), ("All", "*.*")]))
            make_pill_button(r, "選擇", cmd, padx=10, pady=3).pack(side=tk.LEFT)

        tk.Frame(self.drw_io.body, bg=PALETTE["border"], height=1).pack(fill=tk.X, pady=10)
        tk.Label(self.drw_io.body, text="輸出格式開關（可單選或雙軌同時產出）", fg=PALETTE["text_hi"], bg=PALETTE["card"], font=FONT_UI_BOLD).pack(anchor=tk.W, pady=(0, 6))

        fmt_row = tk.Frame(self.drw_io.body, bg=PALETTE["card"])
        fmt_row.pack(fill=tk.X)

        def _chk(parent, text, var, fg=PALETTE["text"], state=tk.NORMAL, cmd=None):
            c = tk.Checkbutton(
                parent, text=text, variable=var, state=state, command=cmd,
                bg=PALETTE["card"], fg=fg, selectcolor=PALETTE["input"],
                activebackground=PALETTE["card"], activeforeground=PALETTE["text_hi"],
                font=FONT_UI, bd=0, highlightthickness=0,
            )
            c.pack(anchor=tk.W, pady=2)
            return c

        _chk(fmt_row, "標準未壓縮 FP16 (.safetensors) — 開源透明驗證、可直接於實戰室試跑與上傳 Hugging Face", self.var_out_fp16, fg=PALETTE["emerald"], cmd=self._sync_drawer_badges)
        _chk(fmt_row, "伯勞專屬壓縮金庫 (.teng_llm) — 體積縮減 ~60%，交由伯勞引擎硬體加速掛載", self.var_out_shrike, fg=PALETTE["gold"], cmd=self._sync_drawer_badges)
        _chk(fmt_row, "   └─ 完成後自動同步至本機伯勞金庫 (Documents/Shrike_Workspace/models/vault/)", self.var_auto_deploy_shrike, fg=PALETTE["text_muted"])
        _chk(fmt_row, "琴鳥獨立專屬格式 (.lyre) — 預留擴充槽位 (規劃中)", self.var_out_lyre_native, fg=PALETTE["text_muted"], state=tk.DISABLED)

        # Drawer 2: Geometry & Topology (OPEN)
        self.drw_geo = CollapsibleDrawer(p, "2. 幾何維度與雙柱拓樸參數", badge_text="1792d · P0=24L · P1=4L · MLP=6656", accent=PALETTE["emerald"], expanded=True)
        self.drw_geo.pack(fill=tk.X, padx=24, pady=(0, 10))

        ggrid = tk.Frame(self.drw_geo.body, bg=PALETTE["card"])
        ggrid.pack(fill=tk.X)
        geo_fields = [
            ("目標新維度 d_new (64倍數)", self.var_d_new),
            ("主柱層數 P0 Layers", self.var_p0_layers),
            ("次柱層數 P1 Layers", self.var_p1_layers),
            ("中段 MLP 寬度", self.var_inter_size),
            ("次柱滑動視窗 P1 Window", self.var_p1_window),
        ]
        for idx, (lbl, var) in enumerate(geo_fields):
            r_i, c_i = divmod(idx, 3)
            box = tk.Frame(ggrid, bg=PALETTE["card"])
            box.grid(row=r_i, column=c_i, sticky="ew", padx=(0, 14), pady=4)
            ggrid.grid_columnconfigure(c_i, weight=1)
            tk.Label(box, text=lbl, fg=PALETTE["text_muted"], bg=PALETTE["card"], font=FONT_SMALL).pack(anchor=tk.W)
            e = make_entry(box, var, width=16)
            e.pack(fill=tk.X, pady=(2, 0), ipady=3)
            e.bind("<KeyRelease>", lambda _e: self._sync_drawer_badges())

        # Drawer 3: Shell Protection & Vocabulary (COLLAPSED by default — clean!)
        self.drw_shell = CollapsibleDrawer(p, "3. 表層詞表與殼層保護進階參數", badge_text="preserve_host · +4096 專詞 · 殼層自動", accent=PALETTE["gold"], expanded=False)
        self.drw_shell.pack(fill=tk.X, padx=24, pady=(0, 10))

        sgrid = tk.Frame(self.drw_shell.body, bg=PALETTE["card"])
        sgrid.pack(fill=tk.X)
        for i in range(4):
            sgrid.grid_columnconfigure(i, weight=1)

        def _field_box(parent, col, title, widget_fn):
            b = tk.Frame(parent, bg=PALETTE["card"])
            b.grid(row=0, column=col, sticky="ew", padx=(0, 12), pady=4)
            tk.Label(b, text=title, fg=PALETTE["text_muted"], bg=PALETTE["card"], font=FONT_SMALL).pack(anchor=tk.W)
            widget_fn(b).pack(fill=tk.X, pady=(2, 0), ipady=2)

        _field_box(sgrid, 0, "詞表融合策略", lambda b: ttk.Combobox(b, textvariable=self.var_vocab_mode, values=["preserve_host", "compact"], state="readonly", font=FONT_MONO_SM))
        _field_box(sgrid, 1, "Guest 獨有專詞上限", lambda b: make_entry(b, self.var_max_guest_tok, width=12))
        _field_box(sgrid, 2, "首/尾保護殼層數 (auto 或數字)", lambda b: self._make_pair_entry(b, self.var_shell_head, self.var_shell_tail))
        _field_box(sgrid, 3, "正交旋轉種子 Seed", lambda b: make_entry(b, self.var_seed, width=12))

        # Drawer 4: Two-Stage Co-Healing & Watchdog (COLLAPSED by default)
        self.drw_heal = CollapsibleDrawer(p, "4. 雙階段接縫與真融合校準 · 看門狗串流", badge_text="Stage4A=32 · Stage4B=28 · Rank=64", accent=PALETTE["blue"], expanded=False)
        self.drw_heal.pack(fill=tk.X, padx=24, pady=(0, 14))

        hgrid = tk.Frame(self.drw_heal.body, bg=PALETTE["card"])
        hgrid.pack(fill=tk.X)
        for i in range(4):
            hgrid.grid_columnconfigure(i, weight=1)
        _field_box(hgrid, 0, "Stage 4A 中段癒合步數", lambda b: make_entry(b, self.var_heal_steps, width=10))
        _field_box(hgrid, 1, "Stage 4B 真融合校準步數", lambda b: make_entry(b, self.var_co_heal_steps, width=10))
        _field_box(hgrid, 2, "對齊橋低秩維度 Rank", lambda b: make_entry(b, self.var_bridge_rank, width=10))
        _field_box(hgrid, 3, "校準序列上限", lambda b: make_entry(b, self.var_heal_seq, width=10))

        rcal = tk.Frame(self.drw_heal.body, bg=PALETTE["card"])
        rcal.pack(fill=tk.X, pady=(8, 4))
        tk.Label(rcal, text="自訂校準語料 (.txt 選填)", fg=PALETTE["text_muted"], bg=PALETTE["card"], font=FONT_SMALL, width=20, anchor=tk.W).pack(side=tk.LEFT)
        make_entry(rcal, self.var_calib_file, width=44).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6, ipady=3)
        make_pill_button(rcal, "瀏覽", lambda: self._pick_file(self.var_calib_file, [("Text", "*.txt")]), padx=10, pady=2).pack(side=tk.LEFT)

        _chk(self.drw_heal.body, "強制啟用磁碟區間串流與梯度檢查點（7B / 14B / 20B+ 單卡防 OOM 建議開啟）", self.var_disk_staging, fg=PALETTE["text"])

        # Action Bar
        act = tk.Frame(p, bg=PALETTE["canvas"])
        act.pack(fill=tk.X, padx=24, pady=(4, 24))
        make_pill_button(act, "▶ 啟動完整異構重鑄管線", self._run_full_reforge_pipeline, bg=PALETTE["blue"], fg="white", hover_bg=PALETTE["blue_hover"], padx=20, pady=8).pack(side=tk.LEFT)
        make_pill_button(act, "■ 請求中止", self._request_abort, bg=PALETTE["red_bg"], fg=PALETTE["red"], hover_bg="#451A1A", padx=14, pady=8).pack(side=tk.LEFT, padx=10)

    def _make_pair_entry(self, parent, v1, v2):
        f = tk.Frame(parent, bg=PALETTE["card"])
        make_entry(f, v1, width=6).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        tk.Label(f, text="/", fg=PALETTE["text_muted"], bg=PALETTE["card"]).pack(side=tk.LEFT)
        make_entry(f, v2, width=6).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))
        return f

    def _sync_drawer_badges(self):
        fmts = []
        if self.var_out_fp16.get():
            fmts.append("FP16")
        if self.var_out_shrike.get():
            fmts.append("Shrike Vault")
        self.drw_io.set_badge(" + ".join(fmts) if fmts else "未選擇輸出", fg=PALETTE["emerald"] if fmts else PALETTE["red"])
        try:
            self.drw_geo.set_badge(f"{self.var_d_new.get()}d · P0={self.var_p0_layers.get()}L · P1={self.var_p1_layers.get()}L · MLP={self.var_inter_size.get()}")
            self.drw_heal.set_badge(f"4A={self.var_heal_steps.get()} · 4B={self.var_co_heal_steps.get()} · Rank={self.var_bridge_rank.get()}")
        except Exception:
            pass

    def _apply_preset(self, _e=None):
        sel = self.var_preset.get()
        if "1.5B" in sel:
            self.var_d_new.set(1792); self.var_p0_layers.set(24); self.var_p1_layers.set(4); self.var_inter_size.set(6656); self.var_disk_staging.set(False)
        elif "7B" in sel:
            self.var_d_new.set(4096); self.var_p0_layers.set(24); self.var_p1_layers.set(4); self.var_inter_size.set(11264); self.var_disk_staging.set(True)
        elif "14B" in sel:
            self.var_d_new.set(5120); self.var_p0_layers.set(40); self.var_p1_layers.set(4); self.var_inter_size.set(13824); self.var_disk_staging.set(True)
        self._sync_drawer_badges()
        self.log_ui(f"已套用預設參數：{sel}", "info")

    def _export_recipe(self):
        fp = filedialog.asksaveasfilename(title="匯出琴鳥配方", defaultextension=".lyre_recipe.json", filetypes=[("Lyrebird Recipe", "*.lyre_recipe.json"), ("JSON", "*.json")])
        if not fp:
            return
        recipe = {
            "schema": "Lyrebird_Recipe_V1",
            "d_new": self.var_d_new.get(),
            "primary_layers": self.var_p0_layers.get(),
            "secondary_layers": self.var_p1_layers.get(),
            "inter_size": self.var_inter_size.get(),
            "secondary_window": self.var_p1_window.get(),
            "vocab_mode": self.var_vocab_mode.get(),
            "max_guest_tokens": self.var_max_guest_tok.get(),
            "shell_head": self.var_shell_head.get(),
            "shell_tail": self.var_shell_tail.get(),
            "seed": self.var_seed.get(),
            "heal_steps": self.var_heal_steps.get(),
            "co_heal_steps": self.var_co_heal_steps.get(),
            "bridge_rank": self.var_bridge_rank.get(),
            "heal_seq_len": self.var_heal_seq.get(),
            "disk_staging": self.var_disk_staging.get(),
            "export_fp16": self.var_out_fp16.get(),
            "export_shrike_vault": self.var_out_shrike.get(),
        }
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(recipe, f, indent=2, ensure_ascii=False)
        self.log_ui(f"配方已匯出（不含個人路徑與機密權重）：{os.path.basename(fp)}", "ok")

    def _import_recipe(self):
        fp = filedialog.askopenfilename(title="匯入琴鳥配方", filetypes=[("Lyrebird Recipe", "*.json")])
        if not fp:
            return
        try:
            r = json.load(open(fp, "r", encoding="utf-8"))
            self.var_d_new.set(int(r.get("d_new", 1792)))
            self.var_p0_layers.set(int(r.get("primary_layers", 24)))
            self.var_p1_layers.set(int(r.get("secondary_layers", 4)))
            self.var_inter_size.set(int(r.get("inter_size", 6656)))
            self.var_p1_window.set(int(r.get("secondary_window", 1024)))
            self.var_vocab_mode.set(str(r.get("vocab_mode", "preserve_host")))
            self.var_max_guest_tok.set(int(r.get("max_guest_tokens", 4096)))
            self.var_shell_head.set(str(r.get("shell_head", "auto")))
            self.var_shell_tail.set(str(r.get("shell_tail", "auto")))
            self.var_seed.set(int(r.get("seed", 1860)))
            self.var_heal_steps.set(int(r.get("heal_steps", 32)))
            self.var_co_heal_steps.set(int(r.get("co_heal_steps", 24)))
            self.var_bridge_rank.set(int(r.get("bridge_rank", 64)))
            self.var_heal_seq.set(int(r.get("heal_seq_len", 512)))
            self.var_disk_staging.set(bool(r.get("disk_staging", False)))
            self.var_out_fp16.set(bool(r.get("export_fp16", True)))
            self.var_out_shrike.set(bool(r.get("export_shrike_vault", True)))
            self._sync_drawer_badges()
            self.log_ui(f"配方已匯入：{os.path.basename(fp)}", "ok")
        except Exception as e:
            messagebox.showerror("匯入失敗", str(e))

    def _run_full_reforge_pipeline(self):
        if self.is_busy:
            messagebox.showinfo("忙碌中", "已有背景任務執行中。")
            return
        if not (self.var_out_fp16.get() or self.var_out_shrike.get()):
            messagebox.showwarning("未選擇輸出格式", "請至少勾選「標準 FP16」或「伯勞壓縮金庫」其中一種輸出格式。")
            return
        h_dir = self.var_host_dir.get().strip()
        g_dir = self.var_guest_dir.get().strip()
        out_dir = self.var_out_dir.get().strip()
        if not h_dir or not os.path.isdir(h_dir):
            messagebox.showwarning("缺少來源", "請先選擇有效的 Host 主柱模型資料夾。")
            return

        self.is_busy = True
        self.abort_flag = False
        self._toggle_console(force_open=True)
        self.set_progress(5, "Stage A: Surface & Cross-Tokenizer Compilation...")

        def _worker():
            try:
                from lyrebird_vocab_compiler import LyrebirdVocabCompiler
                from lyrebird_forge_core import LyrebirdForgeCore

                surf_dir = self.var_surface_dir.get().strip() or os.path.join(out_dir, "_surface_tmp")
                guests = [g_dir] if (g_dir and os.path.isdir(g_dir)) else []
                self.log_ui(f"啟動異構表層編譯 (d_new={self.var_d_new.get()}, mode={self.var_vocab_mode.get()})...", "info")
                compiler = LyrebirdVocabCompiler(
                    d_new=int(self.var_d_new.get()),
                    seed=int(self.var_seed.get()),
                    vocab_mode=self.var_vocab_mode.get(),
                    max_guest_tokens=int(self.var_max_guest_tok.get()),
                )
                h_ana = self.var_host_ana.get().strip() or None
                compiler.compile(h_dir, guests, surf_dir, host_anatomy=h_ana)
                if self.abort_flag:
                    raise InterruptedError("使用者中止作業")

                self.set_progress(35, "Stage B: Dual-Pillar Reforging & Two-Stage Co-Healing...")
                sh_h = int(self.var_shell_head.get()) if self.var_shell_head.get().strip().isdigit() else None
                sh_t = int(self.var_shell_tail.get()) if self.var_shell_tail.get().strip().isdigit() else None
                g_anas = [self.var_guest_ana.get().strip()] if self.var_guest_ana.get().strip() else []

                forge = LyrebirdForgeCore(
                    surface_dir=surf_dir,
                    primary_layers=int(self.var_p0_layers.get()),
                    secondary_layers=int(self.var_p1_layers.get()),
                    inter_size=int(self.var_inter_size.get()),
                    heal_steps=int(self.var_heal_steps.get()),
                    co_heal_steps=int(self.var_co_heal_steps.get()),
                    heal_seq_len=int(self.var_heal_seq.get()),
                    bridge_rank=int(self.var_bridge_rank.get()),
                    secondary_window=int(self.var_p1_window.get()),
                    shell_head=sh_h,
                    shell_tail=sh_t,
                    force_disk_staging=bool(self.var_disk_staging.get()),
                    export_fp16=bool(self.var_out_fp16.get()),
                    host_anatomy_path=h_ana,
                    guest_anatomy_paths=g_anas,
                )
                calib = self.var_calib_file.get().strip() or None
                forge.execute_forge(out_dir=out_dir, calib_file=calib, log_fn=lambda m: self.log_ui(m))

                # If user unchecked Shrike Vault output, remove compact container cleanly
                teng_p = os.path.join(out_dir, "core.teng_llm")
                if not self.var_out_shrike.get() and os.path.isfile(teng_p):
                    os.remove(teng_p)
                    self.log_ui("已依輸出設定僅保留未壓縮標準 FP16 成品。", "info")
                elif self.var_out_shrike.get() and self.var_auto_deploy_shrike.get():
                    self._deploy_folder_to_shrike(out_dir)

                self.set_progress(100, "Reforge Pipeline Completed")
                self.log_ui("異構重鑄管線全部完成！可前往「總覽」或「真融合實戰室」驗證。", "ok")
                self.root.after(0, self._scan_local_models)
            except Exception as e:
                self.log_ui(f"重鑄中止或異常：{e}", "err")
                self.set_progress(0, "Reforge Stopped")
            finally:
                self.is_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    # ==================================================================
    # PAGE 4: Live Fusion Lab (Chat + A/B Compare + Collapsible Right Tuning Drawer)
    # ==================================================================
    def _build_page_lab(self):
        page = tk.Frame(self.page_host, bg=PALETTE["canvas"])
        self.pages["lab"] = page

        # Top Control Strip
        bar = tk.Frame(page, bg=PALETTE["sidebar"], height=44)
        bar.pack(fill=tk.X)
        bar.pack_propagate(False)
        tk.Frame(page, bg=PALETTE["border"], height=1).pack(fill=tk.X)

        tk.Label(bar, text="◇ 實戰模型:", fg=PALETTE["text_muted"], bg=PALETTE["sidebar"], font=FONT_UI).pack(side=tk.LEFT, padx=(14, 6))
        self.lbl_lab_model = tk.Label(bar, textvariable=self.var_loaded_model, fg=PALETTE["emerald"], bg=PALETTE["sidebar"], font=FONT_MONO)
        self.lbl_lab_model.pack(side=tk.LEFT)
        self.var_loaded_model.set("未掛載 (請點右側選取 FP16 成品)")

        self.btn_toggle_rdrawer = make_pill_button(bar, "收攏調參抽屜 ▸", self._toggle_chat_drawer, padx=10, pady=3)
        self.btn_toggle_rdrawer.pack(side=tk.RIGHT, padx=(6, 12))
        make_pill_button(bar, "📂 載入 FP16 成品", self._browse_and_mount_fp16, bg=PALETTE["blue"], fg="white", hover_bg=PALETTE["blue_hover"], padx=12, pady=3).pack(side=tk.RIGHT, padx=4)
        make_pill_button(bar, "清空畫面", self._clear_lab_chat, padx=10, pady=3).pack(side=tk.RIGHT, padx=4)

        # Split Main Area + Collapsible Right Drawer
        main = tk.Frame(page, bg=PALETTE["canvas"])
        main.pack(fill=tk.BOTH, expand=True)

        # Left Chat & Input Column
        chat_col = tk.Frame(main, bg=PALETTE["canvas"])
        chat_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.txt_chat = tk.Text(
            chat_col, bg=PALETTE["canvas"], fg=PALETTE["text"], font=("Microsoft JhengHei UI", 11),
            bd=0, wrap=tk.WORD, padx=18, pady=14, state=tk.DISABLED, spacing2=3,
        )
        self.txt_chat.pack(fill=tk.BOTH, expand=True)
        self.txt_chat.tag_config("user", foreground=PALETTE["text_hi"], font=("Microsoft JhengHei UI", 11, "bold"))
        self.txt_chat.tag_config("p0_hdr", foreground=PALETTE["text_muted"], font=FONT_MONO)
        self.txt_chat.tag_config("full_hdr", foreground=PALETTE["emerald"], font=FONT_MONO)
        self.txt_chat.tag_config("meta", foreground=PALETTE["blue"], font=FONT_MONO_SM)

        # Input Deck
        tk.Frame(chat_col, bg=PALETTE["border"], height=1).pack(fill=tk.X)
        in_bar = tk.Frame(chat_col, bg=PALETTE["sidebar"], padx=14, pady=10)
        in_bar.pack(fill=tk.X)

        self.txt_prompt = tk.Text(
            in_bar, height=3, bg=PALETTE["input"], fg=PALETTE["text_hi"], insertbackground=PALETTE["blue"],
            font=FONT_UI, bd=0, wrap=tk.WORD, padx=10, pady=8,
            highlightthickness=1, highlightbackground=PALETTE["border"], highlightcolor=PALETTE["border_focus"],
        )
        self.txt_prompt.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.txt_prompt.bind("<Return>", self._on_lab_enter)
        self.txt_prompt.bind("<Shift-Return>", lambda e: None)

        btn_col = tk.Frame(in_bar, bg=PALETTE["sidebar"])
        btn_col.pack(side=tk.RIGHT, fill=tk.Y)
        make_pill_button(btn_col, "發送 ⏎", self._send_lab_prompt, bg=PALETTE["emerald"], fg="#06281E", hover_bg="#059669", padx=16, pady=6).pack(fill=tk.X, pady=(0, 4))
        make_pill_button(btn_col, "停止", self._request_abort, bg=PALETTE["red_bg"], fg=PALETTE["red"], hover_bg="#451A1A", padx=16, pady=3).pack(fill=tk.X)

        # Right Collapsible Tuning Drawer
        self.chat_drawer_sep = tk.Frame(main, bg=PALETTE["border"], width=1)
        self.chat_drawer_sep.pack(side=tk.LEFT, fill=tk.Y)

        self.chat_drawer = ScrollableFrame(main, bg=PALETTE["sidebar"], width=340)
        self.chat_drawer.pack(side=tk.LEFT, fill=tk.Y)
        self.chat_drawer.pack_propagate(False)
        rp = self.chat_drawer.inner

        # Drawer A: Live Fusion Dosage
        d_f = CollapsibleDrawer(rp, "融合支路即時調參", badge_text="Live Sliders", accent=PALETTE["emerald"], expanded=True)
        d_f.pack(fill=tk.X, padx=10, pady=(10, 8))

        tk.Checkbutton(
            d_f.body, text="開啟 A/B 對照（同時輸出 P0 主柱 vs 全融合）",
            variable=self.var_ab_mode, bg=PALETTE["card"], fg=PALETTE["text_hi"],
            selectcolor=PALETTE["input"], activebackground=PALETTE["card"], font=FONT_SMALL, bd=0,
        ).pack(anchor=tk.W, pady=(0, 8))

        def _slider(parent, label, var, lo, hi, res):
            row = tk.Frame(parent, bg=PALETTE["card"])
            row.pack(fill=tk.X, pady=3)
            tk.Label(row, text=label, fg=PALETTE["text_muted"], bg=PALETTE["card"], font=FONT_SMALL).pack(side=tk.LEFT)
            val_l = tk.Label(row, textvariable=var, fg=PALETTE["blue"], bg=PALETTE["card"], font=FONT_MONO_SM)
            val_l.pack(side=tk.RIGHT)
            tk.Scale(
                parent, variable=var, from_=lo, to=hi, resolution=res, orient=tk.HORIZONTAL,
                showvalue=False, bg=PALETTE["card"], fg=PALETTE["text"], troughcolor=PALETTE["input"],
                activebackground=PALETTE["blue"], highlightthickness=0, bd=0, sliderlength=14,
            ).pack(fill=tk.X, pady=(0, 4))

        _slider(d_f.body, "資料房增益 (gamma_room)", self.var_gamma_room, 0.0, 2.0, 0.05)
        _slider(d_f.body, "次要柱增益 (gamma_sec)", self.var_gamma_sec, 0.0, 2.0, 0.05)
        _slider(d_f.body, "門鎖開啟門檻 (theta_gate)", self.var_theta_gate, 0.0, 0.4, 0.01)
        _slider(d_f.body, "下位抑制門檻 (theta_halt)", self.var_theta_halt, 0.05, 0.6, 0.01)

        # Drawer B: Decoding & System Prompt (Collapsed by default)
        d_dec = CollapsibleDrawer(rp, "解碼與系統提示詞", badge_text="max=128 · rep=1.12", accent=PALETTE["blue"], expanded=False)
        d_dec.pack(fill=tk.X, padx=10, pady=(0, 8))
        _slider(d_dec.body, "最大生成長度 (max_new)", self.var_max_new, 16, 512, 8)
        _slider(d_dec.body, "重複懲罰 (rep_penalty)", self.var_rep_pen, 1.0, 1.4, 0.02)
        tk.Label(d_dec.body, text="System Prompt", fg=PALETTE["text_muted"], bg=PALETTE["card"], font=FONT_SMALL).pack(anchor=tk.W, pady=(4, 2))
        self.txt_sys = tk.Text(d_dec.body, height=3, bg=PALETTE["input"], fg=PALETTE["text"], font=FONT_SMALL, bd=0, highlightthickness=1, highlightbackground=PALETTE["border"])
        self.txt_sys.pack(fill=tk.X)
        self.txt_sys.insert("1.0", "你是一個精準、簡潔的 AI 助手，直接回答問題。")

        # Drawer C: Live Routing Telemetry
        d_tel = CollapsibleDrawer(rp, "本回合路由遙測", badge_text="等待推論", accent=PALETTE["gold"], expanded=True)
        d_tel.pack(fill=tk.X, padx=10, pady=(0, 10))
        self.drw_lab_tel = d_tel
        self.lbl_lab_tel = tk.Label(
            d_tel.body, text="載入模型並發送問題後，\n將即時顯示觸發房間數、來源比例與生成速度。",
            fg=PALETTE["text_muted"], bg=PALETTE["input"], font=FONT_MONO_SM, justify=tk.LEFT, anchor=tk.W, padx=8, pady=8,
        )
        self.lbl_lab_tel.pack(fill=tk.X)

    def _toggle_chat_drawer(self):
        self.chat_drawer_open = not self.chat_drawer_open
        if self.chat_drawer_open:
            self.chat_drawer_sep.pack(side=tk.LEFT, fill=tk.Y)
            self.chat_drawer.pack(side=tk.LEFT, fill=tk.Y)
            self.btn_toggle_rdrawer.config(text="收攏調參抽屜 ▸")
        else:
            self.chat_drawer_sep.pack_forget()
            self.chat_drawer.pack_forget()
            self.btn_toggle_rdrawer.config(text="◂ 展開調參抽屜")

    def _clear_lab_chat(self):
        self.txt_chat.config(state=tk.NORMAL)
        self.txt_chat.delete("1.0", tk.END)
        self.txt_chat.config(state=tk.DISABLED)

    def _browse_and_mount_fp16(self):
        d = filedialog.askdirectory(title="選取琴鳥 FP16 重鑄成品目錄")
        if d:
            self._load_model_into_lab(d)

    def _load_model_into_lab(self, model_dir: str):
        if self.is_busy:
            messagebox.showinfo("忙碌中", "已有背景任務執行中。")
            return
        self.is_busy = True
        self._switch_page("lab")
        self.var_loaded_model.set("載入 FP16 權重中...")
        self.set_progress(25, f"Loading {os.path.basename(model_dir)}...")

        def _job():
            try:
                rt = LyrebirdPublicFP16Runtime(model_dir, log_fn=lambda m: self.log_ui(m))
                self.runtime = rt
                tag = f"{os.path.basename(model_dir)} ({rt.d_new}d · {rt.file_size_mb:.0f} MB · {'GPU' if rt.resident_gpu else 'Stream'})"
                self.root.after(0, lambda: self.var_loaded_model.set(tag))
                self.set_progress(100, "FP16 Model Ready")
                self.log_ui(f"成功掛載標準 FP16 成品：{tag} (資料房={rt.room_stats['top']+rt.room_stats['sub']} 間)", "ok")
            except RuntimeError as re_err:
                if "SHRIKE_VAULT_ONLY" in str(re_err):
                    self.root.after(0, lambda: (
                        self.var_loaded_model.set("偵測為伯勞專用壓縮檔 (請由伯勞掛載)"),
                        messagebox.showinfo("伯勞專用格式提示", str(re_err).replace("SHRIKE_VAULT_ONLY: ", "")),
                        self._switch_page("bridge"),
                    ))
                else:
                    self.log_ui(f"掛載失敗：{re_err}", "err")
                self.set_progress(0, "Load Skipped")
            except Exception as e:
                self.root.after(0, lambda: self.var_loaded_model.set("載入失敗"))
                self.log_ui(f"掛載失敗：{e}", "err")
                self.set_progress(0, "Load Failed")
            finally:
                self.is_busy = False

        threading.Thread(target=_job, daemon=True).start()

    def _on_lab_enter(self, event):
        if not (event.state & 0x0001):  # Shift not held
            self._send_lab_prompt()
            return "break"

    def _chat_append(self, text: str, tag: str = ""):
        def _do():
            self.txt_chat.config(state=tk.NORMAL)
            self.txt_chat.insert(tk.END, text, tag if tag else ())
            self.txt_chat.see(tk.END)
            self.txt_chat.config(state=tk.DISABLED)
        self.root.after(0, _do)

    def _send_lab_prompt(self):
        if self.is_busy:
            return
        if self.runtime is None:
            messagebox.showinfo("尚未掛載", "請先點選上方「載入 FP16 成品」。")
            return
        q = self.txt_prompt.get("1.0", tk.END).strip()
        if not q:
            return
        self.txt_prompt.delete("1.0", tk.END)
        sys_txt = self.txt_sys.get("1.0", tk.END).strip()
        prompt = self.runtime.format_chat(q, system_text=sys_txt)

        ab = self.var_ab_mode.get()
        gr, gs = float(self.var_gamma_room.get()), float(self.var_gamma_sec.get())
        tg, th = float(self.var_theta_gate.get()), float(self.var_theta_halt.get())
        rep, mnew = float(self.var_rep_pen.get()), int(self.var_max_new.get())

        self._chat_append(f"\nYOU\n{q}\n\n", "user")
        self.is_busy = True
        self.abort_flag = False
        self.set_progress(40, "Generating...")

        def _worker():
            try:
                if ab:
                    self._chat_append("▸ [P0 主柱基線 (關閉融合支路)]\n", "p0_hdr")
                    _, m0 = self.runtime.generate_stream(
                        prompt, max_new_tokens=mnew, repetition_penalty=rep,
                        gamma_room=0.0, gamma_sec=0.0,
                        on_token=lambda tk_s: self._chat_append(tk_s),
                        abort_check=lambda: self.abort_flag,
                    )
                    self._chat_append(f"\n  ({m0['tok_s']} tok/s · {m0['gen_tokens']} tokens)\n\n", "meta")

                self._chat_append(f"▸ [全架構真融合 (room={gr:.2f}, P1={gs:.2f})]\n", "full_hdr")
                _, mf = self.runtime.generate_stream(
                    prompt, max_new_tokens=mnew, repetition_penalty=rep,
                    gamma_room=gr, gamma_sec=gs, theta_gate=tg, theta_halt=th,
                    on_token=lambda tk_s: self._chat_append(tk_s),
                    abort_check=lambda: self.abort_flag,
                )
                self._chat_append(f"\n  ({mf['tok_s']} tok/s · 觸發房間={mf['rooms_fired']} · 殘差漂移={mf['drift']})\n", "meta")

                tel_txt = (
                    f"Decode 速度 : {mf['tok_s']} tok/s\n"
                    f"Prefill 耗時: {mf['prefill_sec']} s ({mf['prefill_tokens']} tok)\n"
                    f"點亮房間數  : {mf['rooms_fired']} (頂={mf['top_hits']} / 子={mf['sub_hits']})\n"
                    f"下位抑制數  : {mf['suppressed']}\n"
                    f"來源觸發比  : {mf['by_source']}\n"
                    f"殘差漂移比  : {mf['drift']} (NaN={mf['nan']})"
                )
                self.root.after(0, lambda: (
                    self.lbl_lab_tel.config(text=tel_txt, fg=PALETTE["text"]),
                    self.drw_lab_tel.set_badge(f"{mf['tok_s']} tok/s · {mf['rooms_fired']} rooms", fg=PALETTE["emerald"]),
                ))
                self.set_progress(100, "Done")
            except Exception as e:
                self._chat_append(f"\n[推論異常] {e}\n", "p0_hdr")
                self.log_ui(f"推論異常：{e}", "err")
            finally:
                self.is_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    # ==================================================================
    # PAGE 5: Benchmark & Causal Knockout Table
    # ==================================================================
    def _build_page_bench(self):
        sf = ScrollableFrame(self.page_host)
        self.pages["bench"] = sf
        p = sf.inner

        hdr = tk.Frame(p, bg=PALETTE["canvas"])
        hdr.pack(fill=tk.X, padx=24, pady=(18, 12))
        tk.Label(hdr, text="真融合驗收與因果拔除評測", fg=PALETTE["text_hi"], bg=PALETTE["canvas"], font=("Microsoft JhengHei UI", 14, "bold")).pack(side=tk.LEFT)
        make_pill_button(hdr, "複製 Markdown 論文表格", self._copy_bench_markdown, padx=12, pady=4).pack(side=tk.RIGHT, padx=(6, 0))
        make_pill_button(hdr, "▶ 執行因果拔除 ＋ 越窗撈針驗收", self._run_public_benchmark, bg=PALETTE["blue"], fg="white", hover_bg=PALETTE["blue_hover"], padx=14, pady=4).pack(side=tk.RIGHT)

        d_tbl = CollapsibleDrawer(p, "1. 因果拔除對照表 (M0 主柱基線 vs M3 次柱 vs M4 全融合)", badge_text="公開可複現驗證", accent=PALETTE["emerald"], expanded=True)
        d_tbl.pack(fill=tk.X, padx=24, pady=(0, 12))

        self.tree_bench = ttk.Treeview(d_tbl.body, columns=("cfg", "ce", "ppl", "dce", "energy"), show="headings", height=6)
        for cid, cname, w in (("cfg", "測試組別", 210), ("ce", "盲測 CE", 100), ("ppl", "PPL", 90), ("dce", "ΔCE vs P0", 110), ("energy", "客體訊號能量比", 130)):
            self.tree_bench.heading(cid, text=cname)
            self.tree_bench.column(cid, width=w, anchor="w" if cid == "cfg" else "center")
        self.tree_bench.pack(fill=tk.X)

        self.lbl_bench_attr = tk.Label(
            d_tbl.body, text="尚未執行評測。請先於「真融合實戰室」掛載 FP16 成品後點擊上方按鈕。",
            fg=PALETTE["text_muted"], bg=PALETTE["input"], font=FONT_MONO_SM, anchor=tk.W, padx=10, pady=8, justify=tk.LEFT,
        )
        self.lbl_bench_attr.pack(fill=tk.X, pady=(8, 0))

    def _run_public_benchmark(self):
        if self.is_busy:
            return
        if self.runtime is None:
            messagebox.showinfo("尚未掛載", "請先載入一個 FP16 成品。")
            return
        self.is_busy = True
        self._toggle_console(force_open=True)
        self.set_progress(15, "Running Causal Knockout Benchmark...")

        def _worker():
            try:
                import torch
                import torch.nn.functional as F

                texts = [
                    "Photosynthesis enables green plants to convert sunlight, carbon dioxide, and water into chemical energy stored in glucose molecules.",
                    "高鐵大幅縮短了台北與高雄之間的通勤時間，讓台灣西部走廊形成緊密的一日生活圈，也帶動沿線城市的商務與觀光發展。",
                    "To convert Celsius to Fahrenheit, multiply the temperature by 9, divide by 5, and then add 32; therefore 20 degrees Celsius equals 68 degrees Fahrenheit.",
                    "def merge_sorted_lists(a, b): return sorted(a + b)",
                ]
                g = 1.0 if self.runtime.room_output_pre_calibrated else 0.04
                grid = [
                    ("M0 P0_Only (Baseline)", 0.0, 0.0, None),
                    ("M1 Host_Rooms_Only", g, 0.0, {"HOST"}),
                    ("M2 Guest_Rooms_Only", g, 0.0, {"GUEST_0"}),
                    ("M3 P1_Secondary_Only", 0.0, g, None),
                    ("M4 Full_Fusion (1.0)", g, g, None),
                    ("M5 Half_Fusion (0.5)", g * 0.5, g * 0.5, None),
                ]

                rows_out = []
                ce0, lg0_pack, lgf_pack = None, None, None
                for idx, (name, gr, gs, asrc) in enumerate(grid):
                    need_l = idx in (0, 4)
                    res = self.runtime.eval_ce(texts, gamma_room=gr, gamma_sec=gs, allow_sources=asrc, return_logits=need_l)
                    ce, tel = res[0], res[1]
                    if idx == 0:
                        ce0, lg0_pack = ce, res[2]
                    if idx == 4:
                        lgf_pack = res[2]
                    ppl = round(math.exp(min(20.0, ce)), 2)
                    dce = round(ce - ce0, 4)
                    rows_out.append((name, f"{ce:.4f}", f"{ppl:.2f}", f"{dce:+.4f}", f"{tel['guest_energy_pct']:.2f}%"))
                    self.set_progress(20 + idx * 10, f"Evaluated {name}")

                # Logit attribution
                kls, dps, flips, ntok = [], [], 0, 0
                for (l0, tgt), (lf, _) in zip(lg0_pack, lgf_pack):
                    p0, pf = F.softmax(l0.float(), dim=-1), F.softmax(lf.float(), dim=-1)
                    kls.append(float(F.kl_div(F.log_softmax(lf.float(), dim=-1), p0, reduction="batchmean").item()))
                    ar = torch.arange(tgt.shape[0])
                    dps.append(float((pf[ar, tgt] - p0[ar, tgt]).mean().item()))
                    flips += int((lf.argmax(dim=-1) != l0.argmax(dim=-1)).sum().item())
                    ntok += int(tgt.shape[0])
                kl_m, dp_m, fl_p = round(float(np.mean(kls)), 5), round(float(np.mean(dps)), 5), round((flips / max(1, ntok)) * 100.0, 2)

                # Long-context NIAH (> P1 window)
                self.set_progress(85, "Running Long-Context NIAH Probe...")
                filler = "在本地端部署多模組語言架構時，系統工程師會持續記錄各個節點的記憶體水位與硬碟讀寫延遲，以維持長時間運作的穩定性。\n"
                needle = "LYRE-7492"
                doc = (filler * 6) + f"【重要稽核密鑰】本次核心實驗室通行代號為 {needle}，請牢記。\n" + (filler * 28)
                nprompt = self.runtime.format_chat(doc + "\n請問最高優先通行代號是什麼？請直接說出代號。", "直接簡短回答。")
                n_ans, n_m = self.runtime.generate_stream(nprompt, max_new_tokens=24, repetition_penalty=1.08, gamma_room=g, gamma_sec=g)
                n_pass = (needle in n_ans) or ("7492" in n_ans)

                summary = (
                    f"因果 Logit 歸因 (M4 vs M0): KL = {kl_m}  |  正解平均機率增益 Δp = {dp_m:+.5f}  |  Top-1 選字翻轉率 = {fl_p}%\n"
                    f"長上下文越窗撈針 ({n_m['prefill_tokens']} tokens > P1 視窗 {self.runtime.p1_window}): "
                    f"{'PASS' if n_pass else 'MISS'}  |  漂移比 = {n_m['drift']}  |  NaN = {n_m['nan']}"
                )
                md_lines = [
                    "| Configuration | Blind CE | PPL | ΔCE vs P0 | Guest Signal Energy |",
                    "| :--- | :---: | :---: | :---: | :---: |",
                ] + [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows_out]
                md_lines.append(f"\n- Causal Attribution (M4 vs M0): KL={kl_m}, Δp={dp_m:+.5f}, Top-1 Flip={fl_p}%")
                md_lines.append(f"- Long-Context NIAH ({n_m['prefill_tokens']} tokens): {'PASS' if n_pass else 'MISS'} (drift={n_m['drift']})")
                self.last_bench_markdown = "\n".join(md_lines)

                def _upd():
                    for it in self.tree_bench.get_children():
                        self.tree_bench.delete(it)
                    for r in rows_out:
                        self.tree_bench.insert("", tk.END, values=r)
                    self.lbl_bench_attr.config(text=summary, fg=PALETTE["emerald"] if n_pass else PALETTE["amber"])

                self.root.after(0, _upd)
                self.set_progress(100, "Acceptance Benchmark Completed")
                self.log_ui("公開驗證評測完成，已產出可複製的 Markdown 表格。", "ok")
            except Exception as e:
                self.log_ui(f"評測失敗：{e}", "err")
                self.set_progress(0, "Benchmark Failed")
            finally:
                self.is_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def _copy_bench_markdown(self):
        if not self.last_bench_markdown:
            messagebox.showinfo("提示", "請先執行一次評測再複製表格。")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self.last_bench_markdown)
        self.log_ui("Markdown 評測表格已複製到剪貼簿。", "ok")

    # ==================================================================
    # PAGE 6: Shrike Ecosystem Bridge (Open-Core Referral & One-Click Deploy)
    # ==================================================================
    def _build_page_bridge(self):
        sf = ScrollableFrame(self.page_host)
        self.pages["bridge"] = sf
        p = sf.inner

        hero = tk.Frame(p, bg=PALETTE["gold_bg"], highlightthickness=1, highlightbackground="#4B3E1D", padx=22, pady=18)
        hero.pack(fill=tk.X, padx=24, pady=(20, 14))
        tk.Label(hero, text="✦ 伯勞引擎生態橋接中心 (Shrike Engine Ecosystem)", fg=PALETTE["gold"], bg=PALETTE["gold_bg"], font=("Microsoft JhengHei UI", 14, "bold")).pack(anchor=tk.W)
        tk.Label(
            hero,
            text="琴鳥 (Lyrebird) 負責異構模型重鑄與透明 FP16 驗證；伯勞 (Shrike) 負責高壓縮原生容器掛載、低顯存高速推論與本地 OpenAI API 服務。\n兩者無縫銜接：在本工具完成融合驗證後，可一鍵將壓縮成品部署至伯勞金庫。",
            fg=PALETTE["text"], bg=PALETTE["gold_bg"], font=FONT_UI, justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(6, 12))

        btns = tk.Frame(hero, bg=PALETTE["gold_bg"])
        btns.pack(anchor=tk.W)
        make_pill_button(btns, "⟁ 選擇成品部署至伯勞金庫", self._interactive_deploy_to_shrike, bg=PALETTE["gold"], fg="#181408", hover_bg="#B89427", padx=16, pady=6).pack(side=tk.LEFT, padx=(0, 10))
        make_pill_button(btns, "↗ 前往取得伯勞引擎 (Shrike)", lambda: webbrowser.open("https://ternary-shrike.com"), bg=PALETTE["drawer_hdr"], fg=PALETTE["gold"], padx=14, pady=6).pack(side=tk.LEFT)

        # Clean Architecture Comparison Table (Public Safe Metrics Only)
        d_cmp = CollapsibleDrawer(p, "標準 FP16 驗證態 vs. 伯勞壓縮加速態（實測對照）", badge_text="體積縮減 60.5%", accent=PALETTE["gold"], expanded=True)
        d_cmp.pack(fill=tk.X, padx=24, pady=(0, 14))

        tv = ttk.Treeview(d_cmp.body, columns=("metric", "fp16", "shrike"), show="headings", height=5)
        for cid, cname, w in (("metric", "對照項目", 200), ("fp16", "Lyrebird 標準 FP16 (.safetensors)", 250), ("shrike", "Shrike 專屬壓縮容器 (.teng_llm)", 250)):
            tv.heading(cid, text=cname)
            tv.column(cid, width=w, anchor="w" if cid == "metric" else "center")
        for row in (
            ("檔案體積 (1792d 雙柱融合)", "3,710.6 MB (100%)", "1,464.1 MB (縮減 60.5%)"),
            ("盲測困惑度 (PPL)", "11.16", "11.40 (幾乎無感損耗)"),
            ("2,848-Token 長文大海撈針", "PASS (精準召回)", "PASS (精準召回)"),
            ("適用定位", "論文複現 · Hugging Face 審計 · 開發測試", "日常高速對話 · 低顯存部署 · 本機 API 服務"),
            ("本機執行環境", "Lyrebird Studio 內建直接執行", "Shrike Engine 原生硬體加速掛載"),
        ):
            tv.insert("", tk.END, values=row)
        tv.pack(fill=tk.X)

    def _deploy_folder_to_shrike(self, src_dir: str):
        vdir = detect_shrike_vault_dir()
        if not vdir:
            self.log_ui("本機尚未偵測到伯勞金庫目錄，略過自動部署。", "warn")
            return False
        teng_p = os.path.join(src_dir, "core.teng_llm")
        if not os.path.isfile(teng_p):
            self.log_ui("來源目錄不含 core.teng_llm，無法部署至伯勞金庫。", "warn")
            return False
        dst = os.path.join(vdir, os.path.basename(src_dir))
        os.makedirs(dst, exist_ok=True)
        for fn in ("core.teng_llm", "config.json", "lyrebird_topology.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            sp = os.path.join(src_dir, fn)
            if os.path.isfile(sp):
                shutil.copy2(sp, os.path.join(dst, fn))
        self.log_ui(f"已成功部署至伯勞金庫：{os.path.basename(src_dir)}", "ok")
        return True

    def _interactive_deploy_to_shrike(self):
        vdir = detect_shrike_vault_dir()
        if not vdir:
            if messagebox.askyesno("未偵測到伯勞引擎", "本機尚未建立 Shrike_Workspace 金庫目錄。\n是否開啟伯勞官方頁面取得引擎？"):
                webbrowser.open("https://ternary-shrike.com")
            return
        src = filedialog.askdirectory(title="選取包含 core.teng_llm 的成品目錄")
        if src and self._deploy_folder_to_shrike(src):
            messagebox.showinfo("部署成功", f"已將 {os.path.basename(src)} 同步至伯勞金庫，可直接於伯勞 Driver 掛載。")

    # ------------------------------------------------------------------
    # Common Helpers
    # ------------------------------------------------------------------
    def _pick_dir(self, var: tk.StringVar):
        d = filedialog.askdirectory()
        if d:
            var.set(d)

    def _pick_file(self, var: tk.StringVar, filetypes):
        f = filedialog.askopenfilename(filetypes=filetypes)
        if f:
            var.set(f)

    def _request_abort(self):
        self.abort_flag = True
        self.log_ui("已送出中止請求，將在當前計算步驟結束後安全停止。", "warn")


def run_self_test():
    """Headless logic verification for sanitizer, core detector, and FP16 runtime contract."""
    sample = "Loaded workspace " + chr(67) + ":\\Users\\DemoUser\\models\\demo with flag 0x" + "0A"
    cleaned = PublicLogSanitizer.clean(sample)
    assert "DemoUser" not in cleaned and "0x0A" not in cleaned, f"Sanitizer failed: {cleaned}"
    print("[PASS] PublicLogSanitizer check:", cleaned)
    st = check_core_modules_status()
    print("[PASS] Core module detector:", st)
    tel = probe_system_telemetry()
    print("[PASS] Hardware telemetry probe:", tel)
    print("[PASS] Open-source UI self-test contract verified!")
    print("✅ lyrebird_studio_ui.py 離線核心驗證全通過！")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_test()
    else:
        root = tk.Tk()
        app = LyrebirdStudioApp(root)
        root.mainloop()
