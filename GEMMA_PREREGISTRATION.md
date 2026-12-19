# Gemma replication: decisions made before the run

Recorded on 18 December 2026, before any Gemma results existed. The commit that adds this
file is the timestamp.

## What changes from the paper

Only the base model: `google/gemma-3-270m` instead of `roberta-base`. The 7 cartridges, LoRA
rank 8, Task Arithmetic and TIES-Merging, and the way the compliance zones are derived from the
pilot runs (n=1 to 4) stay the same. Gemma is a decoder, so it uses the last non-padding token
instead of the CLS token, and LoRA targets `q_proj`/`v_proj` instead of `query`/`value`.

## Confidence threshold for oversight burden

The threshold only affects oversight burden (and E_sys, which uses it). It does not affect
drift, accuracy or the zone boundaries.

In the paper, 0.60 was not a free choice: RoBERTa's baseline mean top confidence was about 0.63,
and the threshold was set 0.03 below it. Gemma's confidence will sit somewhere else, so 0.60 may
not mean the same thing for it.

- **Primary result:** the same rule applied to Gemma: baseline mean top confidence minus 0.03
  (`--confidence-threshold recalibrate`). This keeps the method identical to the paper.
- **Secondary result:** 0.60 unchanged (`--confidence-threshold 0.60`), as a like-for-like number.

Both are reported, whatever they show. The secondary run reuses the trained adapters
(`--skip-training`), so it changes nothing except the threshold. The value actually used, and
the baseline mean it came from, are saved in `confidence_threshold.json` in each results folder.
