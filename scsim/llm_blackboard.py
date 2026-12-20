"""可选的 LLM 黑板消息模块（默认关闭；不启用时对原仿真零影响）。

设计边界（对应项目文档 §5.7）：
- LLM 只做"黑板上互相说什么话、提议什么离散动作"（语义与预期传导）；
- LLM 提议的动作必须通过 `feasible()` 前置约束校验，强度限制在 1~3 整数档；
- 信念（panic）的额外推动被硬性限制在很小范围（单次 ≤0.06），状态水平量与
  ΔGSCPI 的数值结算依然完全由 `dynamics.py` 和 `settle.py` 的数学方程完成；
- 同一次推演中，LLM 消息按"月份序号"缓存：反事实归因的 13 次重跑共享同一批
  黑板消息，因此只消耗 `months` 次 API 调用，且归因口径与主情景完全一致。
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass

from .actions import Intent, feasible

ALLOWED_BY_KIND = {
    "manufacturer": ["hold", "raise_order", "cut_order", "expedite_air", "dual_source"],
    "carrier": ["hold", "reroute", "slow_steam", "gri", "blank_sailing"],
    "port": ["hold", "queue_mode", "surge_shift", "divert"],
}


@dataclass
class LLMConfig:
    enabled: bool = False
    api_key: str = ""
    base_url: str = "https://api.moonshot.cn/v1"
    model: str = "moonshot-v1-8k"
    timeout: float = 30.0


def _chat(cfg: LLMConfig, system_prompt: str, user_prompt: str) -> str:
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": cfg.model,
        "temperature": 0.4,
        "max_tokens": 700,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
    })
    with urllib.request.urlopen(req, timeout=cfg.timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _extract_json_array(text: str) -> list:
    t = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    s = t.find("[")
    e = t.rfind("]")
    if s < 0 or e <= s:
        raise ValueError("LLM 返回内容中未找到 JSON 数组")
    arr = json.loads(t[s:e + 1])
    if not isinstance(arr, list):
        raise ValueError("LLM 返回不是数组")
    return arr


def make_llm_blackboard_hook(cfg: LLMConfig, status_box: dict | None = None):
    """返回可挂到 Simulation.llm_hook 上的 callable(sim, shock) -> list[Intent]。"""
    cache: dict[int, list[dict]] = {}
    unique_messages: list[dict] = []

    def hook(sim, shock):
        key = int(getattr(sim, "month", 0)) + 1  # 第几个月
        if key not in cache:
            # 汇总当前局面（供 LLM 阅读的真实仿真状态）
            mfrs = sorted([m for m in sim.mfrs if m.agent_id not in sim.disabled],
                          key=lambda m: -m.panic)
            top_m = [{"经济体": m.economy, "恐慌度": round(m.panic, 2),
                      "感知到货延迟天": round(m.perceived_delay, 1)} for m in mfrs[:3]]
            carriers = [{"id": c.agent_id, "风险": round(c.risk, 2),
                         "舱位利用率": round(c.utilization, 2),
                         "绕航比例": round(c.reroute_share, 2)} for c in sim.carriers]
            ports = [{"id": p.agent_id, "等泊天数": round(p.queue_days, 1),
                      "泊位利用率": round(p.berth_util, 2)} for p in sim.ports]
            user_prompt = (
                f"本月冲击事件：{shock.label or shock.region}（区域 {shock.region}，"
                f"严重度 {shock.severity}）。\n"
                f"当前制造端典型状态：{json.dumps(top_m, ensure_ascii=False)}\n"
                f"当前承运人状态：{json.dumps(carriers, ensure_ascii=False)}\n"
                f"当前港口状态：{json.dumps(ports, ensure_ascii=False)}\n"
                "请模拟这三类主体在消息黑板上看到彼此处境后发出的 3~4 条关键喊话/预期传播，"
                "输出严格 JSON 数组，每条字段：\n"
                'sender_type（"manufacturer" 或 "carrier" 或 "port"）、'
                'message（中文一句话，不超过40字，体现情绪或策略意图）、'
                'suggested_action（制造商选 raise_order/cut_order/expedite_air/dual_source/hold；'
                '承运人选 reroute/gri/blank_sailing/slow_steam/hold；港口选 queue_mode/surge_shift/divert/hold）、'
                'intensity（1 到 3 的整数，代表语气与行动强度）。只输出 JSON。'
            )
            sys_prompt = (
                "你是全球供应链多智能体仿真里的消息黑板模拟器。你模拟制造企业、航运承运人、"
                "枢纽港口三方的市场情绪传导与策略喊话。严格只输出可解析的 JSON 数组。"
            )
            raw = _chat(cfg, sys_prompt, user_prompt)
            parsed = _extract_json_array(raw)
            clean = []
            for item in parsed[:5]:
                st = str(item.get("sender_type", "")).strip()
                if st not in ALLOWED_BY_KIND:
                    continue
                act = str(item.get("suggested_action", "hold")).strip()
                if not feasible(st, act) or act not in ALLOWED_BY_KIND[st]:
                    act = "hold"
                try:
                    k = int(item.get("intensity", 1))
                except Exception:  # noqa: BLE001
                    k = 1
                k = max(1, min(3, k))
                clean.append({
                    "month": key, "sender_type": st,
                    "message": str(item.get("message", ""))[:80],
                    "action": act, "intensity": k,
                })
            if not clean:
                raise ValueError("LLM 返回的数组经校验后为空")
            cache[key] = clean
            unique_messages.extend(clean)
            if status_box is not None:
                status_box["llm_used"] = True

        # 把（新生成或缓存复用的）消息应用到当前 sim 上
        extra_intents: list[Intent] = []
        for item in cache[key]:
            pool = [a for a in sim.agents
                    if getattr(a, "kind", "") == item["sender_type"]
                    and a.agent_id not in sim.disabled]
            if not pool:
                continue
            # 选该类型中最具代表性的主体（制造商取当前恐慌最高者）
            target = max(pool, key=lambda a: getattr(a, "panic", 0.0))
            # 有界信念推动：压力类动作轻微抬高恐慌，缓解类轻微压低（上限 0.06）
            act = item["action"]
            if act in ("raise_order", "dual_source", "gri", "reroute", "queue_mode"):
                nudge = 0.02 * item["intensity"]
            elif act in ("cut_order", "surge_shift"):
                nudge = -0.02 * item["intensity"]
            else:
                nudge = 0.0
            if hasattr(target, "panic") and nudge:
                target.panic = max(0.0, min(1.0, target.panic + nudge))
            sim.log.append({
                "sender": target.agent_id, "action": f"llm_msg:{act}",
                "intensity": item["intensity"], "round": -1,
                "month": key, "channel": "llm_blackboard",
                "text": item["message"],
            })
            extra_intents.append(Intent(
                target.agent_id, act, item["intensity"],
                rationale=f"LLM黑板消息：{item['message'][:24]}", round_no=999,
            ))
        return extra_intents

    hook.unique_messages = unique_messages  # 供调用方读取展示
    return hook
