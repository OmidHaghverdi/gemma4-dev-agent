# Cloud environment connectivity check — 2026-10-24

Read-only check. No Kaggle resources were changed; the token value was never printed.

## Run 2 (after allowing Kaggle domains in the environment's network policy)

| Check | Result |
|---|---|
| `KAGGLE_API_TOKEN` set | yes (length 37) |
| `pip install -q "kaggle>=2"` (PyPI) | OK, exit 0 — Kaggle CLI 2.2.5 |
| `curl https://www.kaggle.com/` | OK, exit 0 — HTTP `200` |
| `kaggle config view` | OK, exit 0 — `username: omidhaghverdi` |
| `kaggle kernels status omidhaghverdi/g4-gold-check` | OK, exit 0 — `KernelWorkerStatus.RUNNING` |
| `kaggle kernels status omidhaghverdi/g4-smoke-31b` | OK, exit 0 — `KernelWorkerStatus.RUNNING` |
| `kaggle competitions files gemma-4-developer-agent \| head -5` | OK — lists `HARNESS_README.md` (55940 B), `docker/Dockerfile.public` (988 B), ... (exit 1 under pipefail is only `Broken pipe` from `head` closing early) |

Kaggle auth works.

## Run 1 (before the network change)

The egress proxy answered `403` to `CONNECT` for `www.kaggle.com:443` and
`api.kaggle.com:443`; `curl` exited 56 and every `kaggle` command failed with
`requests.exceptions.ProxyError`. PyPI was already reachable.
