process COLLATEBESTMODELS {
    label 'process_low'

    publishDir "${params.outdir}/best_models/${workflow.runName}", mode: 'copy'

    input:
    val(best_csv)
    path(best_models)

    output:
    path ("performance_summary.csv"), emit: csv
    path ("models/"), emit: models

    when:
    task.ext.when == null || task.ext.when

    script:
    """
    mkdir models
    mv *.pt models
python3 - <<EOF
import pandas as pd

raw_paths = "${best_csv}"

# Clean the string by removing brackets and split it into a list
csvs = raw_paths.strip('[]').split(', ')

# Combine every csv into a single csv file
dfs = []
for f in csvs:
    df = pd.read_csv(f)
    dfs.append(df)
combined_df = pd.concat(dfs, ignore_index=True)
# Sort by mAP50-95 in descending order
combined_df = combined_df.sort_values(by='metrics/mAP50-95(B)', ascending=False)
combined_df.to_csv("performance_summary.csv", index=False)
EOF

    """

    stub:
    """
    touch best_models.csv
    """
}
