# Further work

Work done after the dissertation (*Offloading Neural Upscaling to an On-Device
NPU*, CS5500, Brunel University London, September 2026) was submitted, and
what remains to do.

## Post-submission finding: no measurable cost to the renderer

> When I measured throughput as frames divided by elapsed time from my own
> logs, the NPU condition was +0.3% against baseline (95% CI −0.28% to
> +0.86%). That rules out the 2.6% cost entirely. My data actually support a
> stronger conclusion than the one I submitted: no measurable cost to the
> renderer.

The dissertation reported that the renderer ran at 20.040 fps with either
upscaler, a 2.60% cost against baseline (Sections 5.1–5.3). Section 5.1.3 named
the risk that this was a vsync artefact and could not rule it out.

It was an artefact. The page reported the median of the last 150 per-frame fps
values. On a 120 Hz display, per-frame fps only takes vsync steps (24.0, 20.0,
17.1). The renderer alternated between the 24 and 20 steps, and adding an
upscaler changed that mix, so the median moved while the true frame rate did
not. The raw logs already held a frame counter and a timestamp for every
sample, so true throughput could be computed with no new experiment.

| | Submitted | Re-analysed (same raw data) |
|---|---|---|
| Baseline | 20.576 fps (median metric) | 21.32 fps (frames ÷ time) |
| NPU upscaler | 20.040 fps | 21.38 fps |
| CPU upscaler | 20.040 fps | 21.43 fps |
| NPU vs baseline | −2.60% | +0.29% (95% CI −0.28% to +0.86%) |
| Equivalent within ±1% (TOST) | not tested | yes, p = 0.015 |

The upscaler latency result (1.667 ms on the NPU against 109.241 ms on the CPU,
65.5×) and the quantisation result (−0.272 dB, 9 of 10 images still beat
bicubic) are unchanged.

Verify it yourself:

```bash
pip install -r reproduce/requirements.txt
python reproduce/analysis/compare.py dissertation
```

The full method, diagnostics and the other defects found are in
[`reproduce/README.md`](reproduce/README.md).

## Status of the dissertation's further-work list (Section 6.7)

| Item | Status |
|---|---|
| Separate the null result from vsync pinning | **Done** with existing data: the null result is genuine, and the 2.6% was an artefact |
| Reproducible benchmark and training | **Done**: `reproduce/` (corrected benchmark, deterministic notebook, automatic checker) |
| Rerun on the Snapdragon X with 10 repeats | To do: `python reproduce\laptop\run_experiment_v2.py --preset dissertation` |
| Matched work per condition (one upscale per frame) | To do: `--preset matched` |
| Frame-time instrumentation (GPU timer queries) | To do: still the most direct measure of GPU time |
| Model-size sweep to find where placement matters | To do |
| Real application instead of a synthetic renderer | To do |
| Cross-device comparison (Apple Silicon, discrete GPU) | To do |
| Concurrent NPU and GPU inference | Blocked: no working GPU inference path on this platform |
| Temporal upscaling and a split GPU/NPU pipeline | To do |
| Quantisation-aware training to reduce the 0.27 dB cost | To do |
