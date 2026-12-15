# quant-lab

Cross-project experiment indexer.

## Commands

按 README 的 Install 安装锁定依赖。先用 `tests/test_trials.py` 和 `tests/test_scanner.py` 核对登记和索引。
查询已有登记用 `TrialRegistry(path, read_only=True)`，scan 会写索引。Studio 的后台研究另需
[滚动研究环境](docs/rolling-research.md)、Worker 和共享快照。

```bash
quant-lab init
quant-lab scan --workspace configs/default.yaml
quant-lab list
pytest -q
```

## Related

- [quant-research-notes](../quant-research-notes)
