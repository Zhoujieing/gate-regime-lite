# Smoke-20 archive

This directory contains the 20-pair smoke run executed before the final
length-control analysis was added. It is kept for traceability only.

The final 300-pair results are in `results/` (and summarized in the project
root `RESULTS.md`). The smoke run used the same model, hooks and feature
pipeline, but only four comparison models and pair-level length covariates;
the final run uses side-specific `log_answer_len` and eight comparison models.
