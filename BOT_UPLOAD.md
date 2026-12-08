# Bot upload spec — inference deploy only

Give this file (or the repo URL) to a bot that has **HPC SSH + GitHub write**.
Repo: https://github.com/cyw1971/alphaquanter-csi1000-infer

## Goal

Upload the **latest complete GRPO actor** that can be used for **inference / vLLM deploy**, plus keep tools and prompts in git.

Current complete checkpoint (as of 2026-12-08 22:23):

- Exp: `csi1000_3b_rl_top5_full109_a800x2split`
- Step: **12048** / 23985 (~50%)
- Cluster: `/gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace/verl/checkpoint/csi1000_3b_rl_top5_full109_a800x2split/global_step_12048/actor`
- Actor `model_world_size_1_rank_0.pt` ≈ 12G (fp32 FSDP). Adam `optim_*.pt` ≈ 23G — **do not upload Adam**.
- After `verl.model_merger` + bf16: HuggingFace folder ≈ 6.4G. **GitHub git cannot hold this.** Put weights in a **GitHub Release**, not in the git tree.

If a newer **complete** `global_step_*` exists (has `huggingface/config.json` + `model_world_size_*.pt` + `extra_state_world_size_*.pt`), use that step instead of 12048. Skip empty `pt=0` dirs.

## GitHub target

| What | Where |
|---|---|
| tools, prompts, parquet, OHLCV pkl, README | git `main` (already seeded) |
| HF bf16 weights (`hf_model/`) | **GitHub Release** `step-<N>` assets, split ≤ 900 MiB |
| FSDP `.pt`, Adam, full `verl/`, Qwen base, dumps, logs | **never** |

Do **not** `git add` `*.safetensors` / `*.pt` / `*.zip` larger than 50MB.

## Do not upload (protocol)

- `trader_eval_loop.py` (force-answer)
- force-answer / nudge / ansprompt patches
- `free_cache_engine=false` configs
- HPC passwords, SSH keys, `.env`
- old GBM universe `SH601869 SH688235 SH688347 SZ000657 SZ300773` as the primary five
- full CSI1000 1000-stock parquet
- train trajectories / jsonl dumps (too big, not needed to serve)

## Must upload / keep

From cluster workspace `/gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace`:

```
verl/recipe/langgraph_agent/stock_trading/agent.yaml
verl/recipe/langgraph_agent/stock_trading/trader.py
verl/recipe/langgraph_agent/stock_trading/my_reward_fn.py
verl/recipe/langgraph_agent/react_agent_loop.py
verl/data/dataset_csi1000/test_top5_mcap.parquet
verl/data/dataset_csi1000/test_top5_mcap_full109.parquet
verl/data/dataset_csi1000/valid_top5_full109.parquet
collected_data/market_metrics/price_volumn/{SH688616,SH600768,SZ300743,SZ003011,SZ300169}.pkl
```

Overlay those onto this repo’s `recipe/`, `data/`, `collected_data/`. Keep `DATA_PATH` overridable via `AQ_COLLECTED_DATA`.

## Weights pipeline (cluster)

SSH: `ssh -4 xeclogin` as `chuyangwang23`, workspace above. Use `aq_conda`. UTF-8 scripts only.

```bash
WS=/gpfs/work/apm/chuyangwang23/AlphaQuanter_workspace
CK=$WS/verl/checkpoint/csi1000_3b_rl_top5_full109_a800x2split
STEP=$(cat $CK/latest_checkpointed_iteration.txt)
ACTOR=$CK/global_step_${STEP}/actor
OUT=$WS/deploy_bundles/aq_infer_step${STEP}_hf_bf16
PY=$WS/aq_conda/bin/python

# 1) merge FSDP actor -> HF (CPU ok). Do not copy optim_*.
$PY -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "$ACTOR" \
  --target_dir "$WS/deploy_bundles/aq_infer_step${STEP}_hf_fp32" \
  --use_cpu_initialization

# 2) save bf16 HuggingFace folder (inference)
$PY - <<PY
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
src = "$WS/deploy_bundles/aq_infer_step${STEP}_hf_fp32"
dst = "$OUT"
tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
m.save_pretrained(dst, safe_serialization=True)
tok.save_pretrained(dst)
print("WROTE", dst)
PY

# 3) tar + split (GitHub Release file cap 2GB; keep parts <900MiB)
cd "$WS/deploy_bundles"
tar -cf "aq_infer_step${STEP}_hf_bf16.tar" -C "aq_infer_step${STEP}_hf_bf16" .
split -b 900M "aq_infer_step${STEP}_hf_bf16.tar" "aq_infer_step${STEP}_hf_bf16.tar.part."
ls -lh "aq_infer_step${STEP}_hf_bf16.tar.part."*
```

Then from a machine with `gh` (account `cyw1971`):

```bash
gh release create "step-${STEP}" \
  --repo cyw1971/alphaquanter-csi1000-infer \
  --title "Qwen2.5-3B GRPO actor step ${STEP} (bf16, infer-only)" \
  --notes "Mid-train actor, not paper-final. Missing <answer> -> HOLD. Official agent.yaml. No Adam/FSDP. Reconstruct: cat aq_infer_step${STEP}_hf_bf16.tar.part.* > aq_infer_step${STEP}_hf_bf16.tar && tar -xf aq_infer_step${STEP}_hf_bf16.tar" \
  aq_infer_step${STEP}_hf_bf16.tar.part.*
```

Update README **Weights** section with the release URL. Do not rewrite prompts, temperature, or force `<answer>`.

## Infer protocol (do not change)

- Official `recipe/agent.yaml` + `react_agent_loop.py` (stop when no `tool_call`)
- Paper-style eval: `temperature=0`, `do_sample=false`, `n=1`
- `free_cache_engine=true`
- Missing `<answer>` → backtest HOLD
- No force-answer
- Current 5 tickers: `SH688616 SH600768 SZ300743 SZ003011 SZ300169`
