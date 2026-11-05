#!/bin/sh
# Rebuild kaggle/kit/{agent,agent_e4b,agent_cap5,agent_terse} from agent/ and upload a new g4-agent-kit version.
# usage: sh tools/refresh_kit.sh "message"
set -e
cd "$(dirname "$0")/.."
python3 tools/make_variant.py 31b kaggle/kit/agent
python3 tools/make_variant.py e4b kaggle/kit/agent_e4b
python3 tools/make_variant.py 31b-cap5 kaggle/kit/agent_cap5
python3 tools/make_variant.py 31b-terse kaggle/kit/agent_terse
python3 tools/make_variant.py v24 kaggle/kit/agent_v24
python3 tools/make_variant.py v24-loc kaggle/kit/agent_v24loc
python3 tools/make_variant.py e4b-2try kaggle/kit/agent_e4b2try
python3 tools/make_variant.py e4b-mx kaggle/kit/agent_e4bmx
# A trained E4B adapter (PEFT dir from tools/mlx_to_peft.py, gitignored) adds agent_e4b_lora.
rm -rf kaggle/kit/agent_e4b_lora
if [ -d adapters/e4b_lora_peft/e4b_lora ]; then
  python3 tools/make_variant.py e4b kaggle/kit/agent_e4b_lora --adapter adapters/e4b_lora_peft/e4b_lora
fi
kaggle datasets version -p kaggle/kit --dir-mode zip -m "$1 ($(git rev-parse --short HEAD))"
