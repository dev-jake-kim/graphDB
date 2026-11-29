#!/usr/bin/env bash
# Launch the local vLLM OpenAI-compatible servers used for Graphiti graph construction.
#   llm  : Qwen2.5-14B-Instruct on :8000 — gpt-4o-mini-class stand-in (Qwen2.5 tech report
#          Table 7) for entity/edge extraction, dedup, temporal extraction, invalidation.
#          Online FP8 weight quantization + FP8 KV cache (BF16 ran ~0.5 episodes/s at full KV).
#          Native 32K context, no YaRN (Graphiti prompts = 1 message + 10 previous episodes).
#   llm-yarn: same model on :8002 with static YaRN x4 → 128K context (gpt-4o-mini's window).
#          Static YaRN visibly hurts short prompts (it started adding type labels to entity lists),
#          so build_lme_graph.py sends an episode here only after it overflows 32K on `llm`.
#   embed: BAAI/bge-m3 on :8001 (1024-d embeddings, as in the Zep paper §4.1)
#   judge: Qwen3-30B-A3B-Instruct-2507-FP8 on :8003 — independent GPT-4o-class grader for the
#          LongMemEval answer-check prompts (the paper used GPT-4o; a different, stronger model
#          than the Qwen2.5-14B reader avoids self-grading).
# Usage: [GPU_UTIL=0.40] scripts/serve_vllm.sh llm|llm-yarn|embed|judge
#   (llm and llm-yarn together: GPU_UTIL=0.40 each, so both fit beside the embedder)
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate graphdb-vllm  # cuda-nvcc's activate hook reads unset vars, so nounset comes after
set -u
# FlashInfer (FP8 KV attention, sampler) JIT-compiles kernels; nvcc comes from conda (cuda-nvcc 13.2).
export CUDA_HOME="$CONDA_PREFIX"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/logs"

TARGET="${1:?llm|llm-yarn|embed|judge}"
case "$TARGET" in
  llm|llm-yarn)
    if [ "$TARGET" = llm-yarn ]; then
      # transformers 5.x reads `rope_parameters` (rope_theta lives inside it), not `rope_scaling`;
      # vLLM 0.33 expects max_position_embeddings already scaled for YaRN (factor not re-applied).
      CONTEXT_ARGS=(--port 8002 --max-model-len 131072 --hf-overrides
        '{"max_position_embeddings": 131072, "rope_parameters": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768, "rope_theta": 1000000.0}}')
    else
      CONTEXT_ARGS=(--port 8000 --max-model-len 32768)
    fi
    # Caps JSON whitespace in xgrammar (see scripts/vllm_site/sitecustomize.py).
    export PYTHONPATH="$ROOT/scripts/vllm_site${PYTHONPATH:+:$PYTHONPATH}"
    vllm serve Qwen/Qwen2.5-14B-Instruct \
      --served-model-name qwen2.5-14b-instruct \
      --host 127.0.0.1 \
      "${CONTEXT_ARGS[@]}" \
      --quantization fp8 \
      --kv-cache-dtype fp8 \
      --gpu-memory-utilization "${GPU_UTIL:-0.80}" \
      --max-num-batched-tokens 16384 \
      --max-num-seqs 128 \
      2>&1 | tee "$ROOT/logs/vllm_$TARGET.log"
    ;;
  embed)
    vllm serve BAAI/bge-m3 \
      --served-model-name bge-m3 \
      --runner pooling \
      --host 127.0.0.1 --port 8001 \
      --max-model-len 8192 \
      --gpu-memory-utilization 0.12 \
      2>&1 | tee "$ROOT/logs/vllm_embed.log"
    ;;
  judge)
    vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
      --served-model-name qwen3-30b-a3b-judge \
      --host 127.0.0.1 --port 8003 \
      --max-model-len 16384 \
      --gpu-memory-utilization "${GPU_UTIL:-0.38}" \
      2>&1 | tee "$ROOT/logs/vllm_judge.log"
    ;;
  *) echo "unknown target: $1" >&2; exit 2 ;;
esac
