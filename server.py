"""SupplyChainSim-GSCPI 本地交互看板服务器（零第三方 Web 依赖，仅标准库）。

用法：
    python server.py                 # 默认 http://127.0.0.1:7100
    python server.py --port 8080     # 指定端口
    npm run dev                      # 等价于 python3 server.py（透传 --port/--host）
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from scsim import demo
from scsim.dynamics import Shock, SHOCK_ROUTES

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

PRESETS = {
    "red_sea": {
        "label": "红海危机 / 绕航好望角（2023-12）",
        "shock": {"region": "Suez/Red Sea", "channel": "canal_transit", "severity": 0.7,
                  "capacity_delta": -0.30, "horizon_months": 3, "label": "红海袭船"},
        "months": 3, "rounds": 2, "gains": [0.30, 0.30],
    },
    "suez_block": {
        "label": "苏伊士运河堵船（2021-03）",
        "shock": {"region": "Suez/Red Sea", "channel": "canal_transit", "severity": 0.85,
                  "capacity_delta": -0.45, "horizon_months": 1, "label": "长赐号搁浅"},
        "months": 3, "rounds": 2, "gains": [0.30, 0.30],
    },
    "covid": {
        "label": "新冠疫情需求与港口冲击（2020-03）",
        "shock": {"region": "EastAsia", "channel": "port_capacity", "severity": 0.8,
                  "capacity_delta": -0.35, "horizon_months": 4, "label": "疫情封控"},
        "months": 4, "rounds": 2, "gains": [0.30, 0.30],
    },
    "panama": {
        "label": "巴拿马运河干旱限航",
        "shock": {"region": "Panama", "channel": "canal_transit", "severity": 0.6,
                  "capacity_delta": -0.25, "horizon_months": 4, "label": "运河干旱"},
        "months": 3, "rounds": 2, "gains": [0.30, 0.30],
    },
    "uswc": {
        "label": "美西港口拥堵与劳资风险",
        "shock": {"region": "USWC", "channel": "port_capacity", "severity": 0.65,
                  "capacity_delta": -0.25, "horizon_months": 3, "label": "美西拥堵"},
        "months": 3, "rounds": 2, "gains": [0.30, 0.30],
    },
}


def run_simulation(payload: dict) -> dict:
    p = PRESETS.get(payload.get("preset", "red_sea"), PRESETS["red_sea"])
    sh = dict(p["shock"])
    if "shock" in payload and isinstance(payload["shock"], dict):
        sh.update(payload["shock"])
    sh["severity"] = max(0.0, min(1.0, float(sh.get("severity", 0.6))))
    sh["capacity_delta"] = max(-0.9, min(0.2, float(sh.get("capacity_delta", -0.3))))
    routes = tuple(sh.get("routes_affected") or SHOCK_ROUTES.get(sh["region"], ()))
    shock = Shock(sh["region"], sh["channel"], sh["severity"], sh["capacity_delta"],
                  int(sh.get("horizon_months", 3)), routes, sh.get("label", "自定义冲击"))
    months = max(1, min(6, int(payload.get("months", p["months"]))))
    rounds = max(1, min(5, int(payload.get("rounds", p["rounds"]))))
    gains = tuple(float(x) for x in payload.get("gains", p["gains"]))
    gains = (max(0.0, min(1.0, gains[0])), max(0.0, min(1.0, gains[1])))

    llm_cfg = payload.get("llm") or {}
    llm_enabled = bool(llm_cfg.get("enabled", False))
    llm_status = {"enabled": llm_enabled, "used": False, "message": "未开启 LLM 黑板，当前为纯数学规则黑板。"}
    llm_messages = []
    llm_hook = None

    if llm_enabled and llm_cfg.get("api_key"):
        from scsim.llm_blackboard import LLMConfig, make_llm_blackboard_hook
        cfg = LLMConfig(
            enabled=True,
            api_key=str(llm_cfg.get("api_key", "")).strip(),
            base_url=str(llm_cfg.get("base_url") or "https://api.moonshot.cn/v1").strip(),
            model=str(llm_cfg.get("model") or "moonshot-v1-8k").strip(),
            timeout=float(llm_cfg.get("timeout", 30.0)),
        )
        llm_hook = make_llm_blackboard_hook(cfg)

    try:
        out = demo.run_scenario(shock, months=months, rounds=rounds, gains=gains, llm_hook=llm_hook)
        attr, total, residual = demo.attribution_by_agent(shock, months=months, gains=gains, llm_hook=llm_hook)
        if llm_hook is not None:
            llm_messages = llm_hook.unique_messages
            llm_status = {
                "enabled": True, "used": True,
                "message": f"LLM 黑板已生效：{cfg.model} 生成了 {len(llm_messages)} 条黑板广播。"
                           f"实际 API 调用 {months} 次（反事实归因重跑共享同一批缓存消息，不额外消耗额度）。",
            }
    except Exception as e:  # noqa: BLE001  LLM 网络/鉴权/解析失败自动回退纯数学模式
        out = demo.run_scenario(shock, months=months, rounds=rounds, gains=gains, llm_hook=None)
        attr, total, residual = demo.attribution_by_agent(shock, months=months, gains=gains, llm_hook=None)
        reason = str(e)[:200]
        llm_status = {
            "enabled": True, "used": False,
            "message": f"LLM 调用未成功，已自动回退到纯数学黑板（结果仍可正常查看）：{reason}",
        }

    # 首月 27 个指标变化量最大的 10 个（单月独立重算）
    from scsim import settle
    prev = settle.baseline_indicators()
    sim1 = out["sim"].__class__()
    sim1.step(shock, rounds=rounds)
    dz1 = settle.delta_z(prev, settle.indicators_from_state(sim1))
    top_ind = [{"indicator": k, "delta_z": round(float(v), 4)}
               for k, v in dz1.reindex(dz1.abs().sort_values(ascending=False).index).head(10).items()]

    # 汇总动作频次与代表性动作
    act_counts = {}
    sample_actions = []
    for m_idx, acts in enumerate(out["intents"]):
        for a in acts:
            key = a["action"]
            act_counts[key] = act_counts.get(key, 0) + 1
            if m_idx == 0 and len(sample_actions) < 14:
                sample_actions.append({
                    "month": m_idx + 1, "agent": a.get("agent_id", ""),
                    "action": a["action"], "intensity": a.get("intensity"),
                })


    cum = []
    acc = 0.0
    for v in out["path"]:
        acc += v
        cum.append(round(acc, 4))

    actual_ref = None
    rs_path = RES / "red_sea.json"
    if payload.get("preset") == "red_sea" and rs_path.exists():
        rs = json.loads(rs_path.read_text(encoding="utf-8"))
        actual_ref = rs.get("actual_delta")

    return {
        "path": [round(v, 4) for v in out["path"]],
        "cumulative": cum,
        "total_delta": round(total, 4),
        "gains": list(gains),
        "attribution": attr.head(10).to_dict("records"),
        "interaction_residual": residual,
        "top_indicators": top_ind,
        "action_counts": sorted([{"action": k, "count": v} for k, v in act_counts.items()],
                                key=lambda x: -x["count"]),
        "sample_actions": sample_actions,
        "actual_ref": actual_ref,
        "llm_status": llm_status,
        "llm_messages": llm_messages,
    }


def _json_safe(obj):
    """把 NaN / ±Inf 递归转成 None（浏览器 JSON.parse 不支持 NaN 字面量）。"""
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return _json_safe(obj.item())
        except Exception:  # noqa: BLE001
            pass
    return obj


def _dumps(obj) -> bytes:
    return json.dumps(_json_safe(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")


DOWNLOAD_FILES = {
    "gscpi_official.csv": ROOT / "data" / "gscpi_official.csv",
    "panel_monthly.csv": ROOT / "data" / "panel_monthly.csv",
    "test_predictions.csv": RES / "test_predictions.csv",
    "benchmark_test.csv": RES / "benchmark_test.csv",
}


def load_summary() -> dict:
    bt = pd.read_csv(RES / "benchmark_test.csv")
    bt = bt.rename(columns={bt.columns[0]: "model"})
    preds = pd.read_csv(RES / "test_predictions.csv")
    preds = preds[preds["Date"] >= "2020-01-01"].copy()
    bj = json.loads((RES / "benchmark_summary.json").read_text(encoding="utf-8"))
    pc = json.loads((RES / "pipeline_check.json").read_text(encoding="utf-8"))
    series = []
    for _, r in preds.iterrows():
        series.append({
            "date": r["Date"][:7],
            "gscpi": None if pd.isna(r["gscpi"]) else round(float(r["gscpi"]), 3),
            "naive": None if pd.isna(r["naive"]) else round(float(r["naive"]), 3),
            "ours": None if pd.isna(r["ours_mas_da"]) else round(float(r["ours_mas_da"]), 3),
        })
    # 官方历史全序列（画图背景用）
    g_all = pd.read_csv(ROOT / "data" / "gscpi_official.csv")
    cols = list(g_all.columns)
    hist = [{"date": str(r[cols[0]])[:7], "gscpi": round(float(r[cols[1]]), 3)}
            for _, r in g_all.iterrows() if pd.notna(r[cols[1]])]
    return {
        "benchmark_rows": bt.to_dict("records"),
        "test_series": series,
        "history_series": hist,
        "benchmark_meta": bj,
        "pipeline_check": pc,
        "presets": {k: v["label"] for k, v in PRESETS.items()},
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra_headers: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                body = (ROOT / "dashboard.html").read_bytes()
                self._send(200, body, "text/html; charset=utf-8")
            elif path == "/api/summary":
                self._send(200, _dumps(load_summary()), "application/json; charset=utf-8")
            elif path.startswith("/download/") and path.split("/")[-1] in DOWNLOAD_FILES:
                name = path.split("/")[-1]
                fp = DOWNLOAD_FILES[name]
                self._send(200, fp.read_bytes(), "text/csv; charset=utf-8",
                           {"Content-Disposition": f'attachment; filename="{name}"'})
            else:
                self._send(404, b'{"error":"not found"}', "application/json")
        except Exception as e:  # noqa: BLE001
            self._send(500, _dumps({"error": str(e)}), "application/json")

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/simulate":
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            res = run_simulation(payload)
            self._send(200, _dumps(res), "application/json; charset=utf-8")
        except Exception as e:  # noqa: BLE001
            self._send(500, _dumps({"error": str(e)}), "application/json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7100)
    args, _ = ap.parse_known_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"SupplyChainSim-GSCPI 本地看板已启动: http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
