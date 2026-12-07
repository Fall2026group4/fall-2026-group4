# Environment and pinned inputs

| Item | Value | Source |
|---|---|---|
| GPT-2 experiments | Python 3.14.4, torch 2.14.1+cu130, transformer-lens 3.9.0, sae-lens 6.54.12, transformers 5.21.0, scikit-learn 1.9.1; one NVIDIA A10G (EC2 g5.xlarge) | `docs/2026-11-04_code_audit.md`; `docs/2026-11-23_recovery_and_final_day.md` (same venv after recovery) |
| Gemma M6 | one Tesla T4, PyTorch 2.7.0, transformers 5.21.0, deterministic algorithms; bf16 logits | manuscript App. H; `results/gemma2_pile/gemma_scope_splicing/` |
| Gemma R3 ladder | two Tesla T4 (Kaggle) | manuscript App. H |
| Base-SAE rebuild | Kaggle Tesla T4 | `results/openwebtext/rebuild_reproducibility_check/README.md` |
| Pinned Python packages (notebook environment) | `requirements.txt` | repository |
| Gemma-2-2B | `google/gemma-2-2b` @ `c5ebcd40d208330abc697524c919956e692655cf` | `results/gemma2_pile/gemma_scope_splicing/preregistration.json` |
| Gemma Scope | `google/gemma-scope-2b-pt-res` @ `fd571b47c1c64851e9b1989792367b9babb4af63` | `results/cross_model/assets/asset_manifest_b1.json` |
| Public GPT-2 SAEs | `jbloom/GPT2-Small-SAEs-Reformatted` snapshot `57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9` | asset manifest cache path |
| The Pile | `monology/pile-uncopyrighted` @ `3be90335b66f24456a5d6659d9c8d208c0357119` (`val.jsonl.zst`, SHA-256 `db5e5d15…`) | asset manifest |
| OpenWebText | `Skylion007/openwebtext` snapshot `79d93d786212f7344586290adb811d4ae6a1762c` (scaled-SAE shards); base sample: streaming shuffle seed 42 | asset manifest; manuscript App. A |
| GPT-2 Small | `gpt2` via TransformerLens; **revision not recorded** in the pre-registrations checked (a local cache shows `607a30d783dfa663caf39e06633721c8d4cfcd7e`, unverified as the experiment revision) | — |
| Geometry of Truth | `cities`, `neg_cities` (and `companies`, `common_claim`, `counterfact`) from the Marks & Tegmark repository; splits `data/got/splits/` | manuscript §4.2 |

The archive should also contain the commit hash of the repository release used to build it (`git rev-parse HEAD`).
