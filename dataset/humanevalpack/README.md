# Place HumanEvalPack JSONL here, one file per language:
#   dataset/humanevalpack/cpp.jsonl
#   dataset/humanevalpack/java.jsonl
#   dataset/humanevalpack/js.jsonl
#
# HF: bigcode/humanevalpack  (config name = cpp | java | js)
# Download once:
#   python -m experiments.run_generate --dataset humanevalpack --language cpp \
#     --from_huggingface --max_samples 1 --n_samples 1
#
# Requires --language {cpp,java,js}. Official Pass@k uses
# Muennighoff/code_eval_octopack (needs g++, javac/java, or node).
