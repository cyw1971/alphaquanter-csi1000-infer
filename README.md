# AlphaQuanter CSI1000 Top5 — inference bundle

Public inference-only snapshot of a **mid-train** Qwen2.5-3B GRPO actor for 5 A-share names.

This is **not** the AlphaQuanter paper checkpoint, **not** a finished thesis result, and **not** for reporting ARR.

Upstream code: [horizon-llm/AlphaQuanter](https://github.com/horizon-llm/AlphaQuanter). Base model: [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Apache-2.0).

## Weights

| Field | Value |
|---|---|
| Base | Qwen2.5-3B-Instruct |
| Train | GRPO, exp `csi1000_3b_rl_top5_full109_a800x2split` |
| Latest complete step (git seed) | **12048** / 23985 |
| Format to serve | HuggingFace bf16 (`from_pretrained`) |
| FSDP / Adam | not included (cannot continue GRPO from this repo) |

**GitHub git does not hold the ~6GB safetensors.** After a bot finishes [BOT_UPLOAD.md](BOT_UPLOAD.md), download:

`https://github.com/cyw1971/alphaquanter-csi1000-infer/releases/tag/step-12048`

```bash
cat aq_infer_step12048_hf_bf16.tar.part.* > aq_infer_step12048_hf_bf16.tar
tar -xf aq_infer_step12048_hf_bf16.tar
# then: AutoModelForCausalLM.from_pretrained("./")
```

If that release does not exist yet, only tools/prompts/data are in git. Merge the cluster actor first (see BOT_UPLOAD.md).

## Tools and loop

| File | Role |
|---|---|
| `recipe/agent.yaml` | Official Hermes trader loop |
| `recipe/trader.py` | Tools. A-share: OHLCV is real; news/fundamentals return an error string (no crash). `get_stock_indicators` is **not** registered |
| `recipe/react_agent_loop.py` | Official stop: no `tool_call` → end. **No** force-answer |
| `recipe/my_reward_fn.py` | Train-time reward (not required to serve) |

`AQ_COLLECTED_DATA` overrides the default cluster `DATA_PATH`. For this repo:

```bash
export AQ_COLLECTED_DATA="$PWD/collected_data"
```

## Prompt

Canonical copy: [`prompts/system_prompt.md`](prompts/system_prompt.md).  
The same text is stored per row in `data/*.parquet` (`prompt` + `extra_info.{date,ticker,split}`).

Paper-style serve:

- `temperature=0`, `do_sample=false`
- max 8 tool calls / 8 turns in the current train recipe (paper wrote 32; this run used 8)
- Final line: `<answer>BUY \| SELL \| HOLD</answer>`
- Missing tag → **HOLD** in backtest

Parquet still lists `[OPTIONAL]` news/fundamentals. Those files were **not** collected for these A-shares; the tool returns a missing-file string. Do not rewrite the parquet unless the owner asks.

## Universe (current RL Top5)

`SH688616` 西力科技, `SH600768` 富邦新材, `SZ300743` 天地数码, `SZ003011` 海象新材, `SZ300169` 天晟新材.

OHLCV pickles: `collected_data/market_metrics/price_volumn/`.

## How to run (verl, same as cluster eval)

Overlay `recipe/` onto a working AlphaQuanter `verl/recipe/langgraph_agent/`, point `actor_rollout_ref.model.path` at the Release `hf_model`, `data.val_files` at `data/test_top5_mcap.parquet`, `val_only=true`, `n=1`. Keep `free_cache_engine=true`. Example entry: `scripts/run_eval_csi1000_paper_top5_a800x2.sh` (edit `model_path`).

Do **not** load `trader_eval_loop.py`.

## Status note

Training was still in progress when this repo was seeded (step 12048 / 23985). Treat weights as a **snapshot**, not a final model.
