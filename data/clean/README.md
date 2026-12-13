# Cleaned training set (generated, not hand-edited)

Built by `scripts/build_clean_dataset.py` from the TitanAI datasets. The original
data under `data/` is never modified. Regenerate with:

    python3 scripts/audit_datasets.py . docs/dataset_audit.csv
    python3 scripts/build_clean_dataset.py . docs/dataset_audit.csv data/clean

Excluded from this copy: empty/near-empty answers, byte-identical duplicates,
genuinely garbled records (failed a coherence check built from the repo's own
vocabulary), and individual examples that are malware / working-exploit build
instructions. Everything else — including repeated answers and recovered
instruction/response files — is kept.
