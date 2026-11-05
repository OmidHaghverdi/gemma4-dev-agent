# "Maximal" scaffold from the scaffold-capacity study (third-party)

Source: github.com/mobius-style/gemma4-scaffold-capacity, tag v1.0.5 (Zenodo 10.5281/zenodo.23834104,
by taikotoeda / mobius-style), Apache-2.0. Files used unchanged except the model alias:
- prompts/system.md   = prompts/system_full.md (the nine-rule instruction)
- agent.yaml          = configs/max/agent.yaml, MODEL_ALIAS -> gemma-4-e4b-it-qat-w4a16-ct
- configs/sampling.yaml, eval_config.yaml = configs/sampling.yaml, configs/eval_config.yaml
The analyzer sub-agent is the competition's sample_submission (sub_agents/code_analyzer.yaml,
prompts/analyzer.md), as in the study; model set to E4B, its toy `tool_lora` adapter removed.
Study result (104 public tasks, 5 seeds, llama.cpp): E4B 10.0% (minimal) -> 15.4% (this scaffold),
paired 95% CI +2.3..+8.8 points; no effect for 12B / 26B-A4B.
