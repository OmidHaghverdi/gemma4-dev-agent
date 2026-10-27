#!/bin/sh
# Rebuild kaggle/kit/{agent,agent_e4b,agent_cap5,agent_terse} from agent/ and upload a new g4-agent-kit version.
# usage: sh tools/refresh_kit.sh "message"
set -e
cd "$(dirname "$0")/.."
python3 tools/make_variant.py 31b kaggle/kit/agent
python3 tools/make_variant.py e4b kaggle/kit/agent_e4b
python3 tools/make_variant.py 31b-cap5 kaggle/kit/agent_cap5
python3 tools/make_variant.py 31b-terse kaggle/kit/agent_terse
kaggle datasets version -p kaggle/kit --dir-mode zip -m "$1 ($(git rev-parse --short HEAD))"
