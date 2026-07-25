# Generated results

Run the complete default experiment from the repository root:

```bash
python main.py
```

This directory will then contain the per-seed evidence, aggregate mean and
sample-standard-deviation tables, partition and normalization audits, the run
manifest, and the lambda-sensitivity tables and figures.

Before publishing the repository, verify that `seed_42/` through `seed_46/`
and the following lambda files are present:

```text
lambda_sensitivity_by_seed.csv
lambda_sensitivity_mean_std.csv
lambda_weights_by_seed.csv
lambda_weights_mean_std.csv
lambda_sensitivity_han.png
lambda_weights_han.png
```

The CICIDS2017 source CSV is not copied into this directory.
