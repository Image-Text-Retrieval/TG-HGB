# Flickr30K Ablation Scripts

Run from the project root or from this folder, for example:

```powershell
python ablation/f30k/run_wo_scale_attention.py
```

Scripts:

- `run_full_e2e.py`: full TG-HGB-E2E.
- `run_wo_scale_attention.py`: disables scale/type attention with `use_scale_attention=False`.
- `run_wo_background_alignment.py`: removes the background alignment loss.
- `run_wo_structured_alignment.py`: removes the TG-HGB branch alignment losses and hierarchy regularizers.
- `run_wo_final_fusion.py`: disables final fusion with `use_final_fusion=False`.

`w/o Child Fission` is not included as a runnable script yet because the current model code needs an explicit `use_child_fission=False` path. Setting `topk_fission=0` directly is not a clean ablation for the current implementation.
