# model4 portable graph reconstruction

This package rebuilds the frozen model4 ONNX graph byte for byte. It does **not** retrain from original match recordings.

Inputs are the small stage1 parent `parent23e0.onnx` (267635 bytes, SHA `23e0a4d04606c417bb4523ce6ac00454ad0f272f01cdbd36b31e5ef6e91237c2`) and supplied float32 observer coefficients in `phase-fit.json`. The parent contains the frozen low-height model3 expert and the earlier active pitch expert. No 1.65GB lower model, assets, replay files, MuJoCo, ONNX Runtime, GPU or repository-relative imports are needed.

With Python and the pinned packages in `requirements.txt` available, run from any working directory:

```console
python /path/to/this/package/rebuild_model4.py --output /path/to/output/model4.onnx
```

Default input and output paths are resolved relative to the script. The builder adds the own-history phase observer to the active branch, preserves the original opening/height selection, and restricts phase confidence using the actual final active-expert weight. It checks both input-parent identity and final output identity, and refuses to overwrite a different output file.

Expected output: **282603 bytes**, SHA-256 **`1c2756e3f2292f1d653d163028b4f98db4c001dcb2900f3b03c5c71042108780`**. The ONNX internal graph name is intentionally preserved; `model4.onnx` is only the delivery filename.

This package reproduces construction from supplied trained coefficients and a frozen parent. The original CPU ridge fitting used 3200 correlated own-execution samples from two local bouts; raw-recording-to-fit reproduction is a separate, larger local chain. No PPO/AMP, original-opponent policy recovery, new physical match result or hardware qualification is claimed by this rebuild.
