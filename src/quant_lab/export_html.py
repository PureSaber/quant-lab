"""Export experiment index to static HTML dashboard."""

from __future__ import annotations

import html
import json
from pathlib import Path

from quant_lab.store import ExperimentStore


def _esc(text: str) -> str:
    return html.escape(str(text))


def render_dashboard(store: ExperimentStore) -> str:
    rows = store.list_runs()
    cards = []
    factor_cards = []
    for row in rows[:200]:
        metrics = json.loads(row.metrics_json) if row.metrics_json else {}
        if metrics.get("factor_count"):
            factor_cards.append(
                f"<li><b>{_esc(row.project)}</b> / {_esc(row.run_id)} — "
                f"factors={_esc(metrics.get('factor_count'))}, "
                f"mean_ic={_esc(metrics.get('mean_ic', 'n/a'))}</li>"
            )
        metric_bits = []
        for key in ("total_return", "max_drawdown", "calmar", "sharpe", "strategy"):
            if key in metrics:
                metric_bits.append(f"<li><b>{_esc(key)}</b>: {_esc(metrics[key])}</li>")
        if row.run_type == "equity_backtest" and metrics.get("strategies"):
            metric_bits = [
                f"<li>{_esc(name)} · 累计收益 {values['total_return']:.2%} · 最大回撤 {values['max_drawdown']:.2%}</li>"
                for name, values in metrics["strategies"].items()
            ]
            metric_bits.insert(
                0,
                f"<li>{_esc(metrics['start_date'][:10])} 至 {_esc(metrics['end_date'][:10])} · {metrics['observations']} 条净值</li>",
            )
        comparison = (
            "可进入可比性校验" if metrics.get("rankable") is True else "仅供查看，未纳入排名"
        )
        if row.run_type == "equity_backtest" and not metrics.get("strategies"):
            metric_bits = []
            comparison = (
                "仅一天净值，无法计算区间收益"
                if metrics.get("observations") == 1
                else "旧索引尚未核对日期顺序，请重新扫描原始净值"
            )
        cards.append(
            f"""
            <article class="card">
              <h3>{_esc(row.project)} / {_esc(row.run_id)}</h3>
              <p>{comparison}</p>
              <p class="meta">{_esc(row.run_type)} · 索引更新时间 {_esc(row.scanned_at)}</p>
              <details><summary>查看来源目录</summary><p class="path">{_esc(row.run_path)}</p></details>
              <ul>{"".join(metric_bits) or "<li>暂无已核对指标</li>"}</ul>
            </article>
            """
        )

    body = (
        "\n".join(cards)
        or "<p>尚无记录，请先指定输出目录运行 <code>quant-lab scan --root 目录</code>。</p>"
    )
    factor_panel = ""
    if factor_cards:
        factor_panel = f"""
  <section>
    <h2>Factor Runs</h2>
    <ul>{"".join(factor_cards)}</ul>
  </section>
"""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <title>quant-lab dashboard</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0b1020; color: #e8ecf4; }}
    h1 {{ margin-bottom: 0.2rem; }}
    .sub {{ color: #9aa7bd; margin-bottom: 1.5rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 1rem; }}
    .card {{ background: #151b2e; border: 1px solid #24304a; border-radius: 12px; padding: 1rem; }}
    .meta, .path {{ color: #9aa7bd; font-size: 0.85rem; word-break: break-all; }}
    ul {{ margin: 0.5rem 0 0; padding-left: 1.2rem; }}
  </style>
</head>
<body>
  <h1>研究记录</h1>
  <p class="sub">共 {len(rows)} 条记录，按索引更新时间展示最近 200 条。更新时间与研究区间分开标注。</p>
  {factor_panel}
  <div class="grid">
    {body}
  </div>
</body>
</html>
"""


def export_html(db_path: Path, out_path: Path) -> Path:
    store = ExperimentStore(db_path)
    content = render_dashboard(store)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path
