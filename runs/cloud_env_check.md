# Cloud environment connectivity check — 2026-10-24

Read-only check. No Kaggle resources were changed; the token value was never printed.

| Check | Result |
|---|---|
| `KAGGLE_API_TOKEN` set | yes (length 37) |
| `pip install -q "kaggle>=2"` (PyPI) | OK, exit 0 — Kaggle CLI 2.2.5 |
| `curl https://www.kaggle.com/` | **FAIL**, exit 56 — `CONNECT tunnel failed, response 403`, http_code `000` |
| `kaggle config view` | **FAIL**, exit 1 — `requests.exceptions.ProxyError` |
| `kaggle kernels status omidhaghverdi/g4-gold-check` | **FAIL**, exit 1 — `ProxyError` |
| `kaggle kernels status omidhaghverdi/g4-smoke-31b` | **FAIL**, exit 1 — `ProxyError` |
| `kaggle competitions files gemma-4-developer-agent \| head -5` | **FAIL** — `ProxyError` (exit 0 is from `head`) |

## Cause
The environment's egress proxy answers `403` to `CONNECT` for `www.kaggle.com:443`
and `api.kaggle.com:443` (policy denial, see `$HTTPS_PROXY/__agentproxy/status`).
PyPI (`pypi.org`, `files.pythonhosted.org`) is allowed.

## Fix
In the cloud environment settings → Network access, either pick a broader level or
add `www.kaggle.com`, `api.kaggle.com` (and probably `storage.googleapis.com`,
used for kernel output/dataset downloads) under Allowed domains, keeping
"Allow package managers" ticked. Docs:
https://code.claude.com/docs/en/cloud-environments#network-access

Kaggle auth (token validity) could not be tested until the network is open.
