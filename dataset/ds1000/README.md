# DS-1000 lives here as the HKUNLP zip (same pin as code-watermark),
# not as xlangai/DS-1000 JSONL.
#
# After --from_huggingface:
#   dataset/ds1000/ds1000.py
#   dataset/ds1000/ds1000_data/
#
# Completion mode only. Optional --library numpy|pandas|scipy|matplotlib|sklearn|tensorflow|pytorch
# Official Pass@k: HKUNLP problem.test(prompt + completion), Chen estimator.
# Detect scores the stripped completion only.
