process COMPAREMODELS {
    label 'process_low'

    input:
    tuple path(model), path(run_dir)

    output:
    path("best_${model}.csv"), emit: best
    path("${model}"), emit: models
    path "versions.yml", emit: versions

    when:
    task.ext.when == null || task.ext.when

    script:
    """
python3 - <<EOF
import sys, os
import pandas as pd

# Get the following info in a csv file: model, avg_time_per_epoch, best_F1, best_map50_95
df = pd.read_csv(os.path.join('${run_dir}', 'results.csv'))

# Precision: TruePositives / (TruePositives + FalsePositives), Accuracy of positive predictions
# Recall: TruePositives / (TruePositives + FalseNegatives), Ability to find all positive samples
# Harmonic F1: 2 * (Precision * Recall) / (Precision + Recall), Balance between precision and recall
# A perfect model has an F1 score of 1.0, while a model that makes random predictions has an F1 score of 0.0.

# IoU (Intersection over Union): Area of Overlap / Area of Union, where 0.0 means no overlap and 1.0 means perfect overlap on drawn bounding boxes.
# mAP50: If IoU >= 0.5, then the prediction is considered a True Positive. mAP50 is the mean average precision at IoU threshold of 0.5.
# mAP50-95: mAP is calculated at multiple IoU thresholds (0.5, 0.55, 0.6, ..., 0.95) and averaged over all classes. mAP50-95 is the mean average precision at IoU thresholds from 0.5 to 0.95.

df['avg_time_per_epoch'] = df['time'] / df['epoch']
df['F1'] = 2 * (df['metrics/precision(B)'] * df['metrics/recall(B)']) / (df['metrics/precision(B)'] + df['metrics/recall(B)'])
best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]

best_row = pd.DataFrame([{
    'model': '${model}',
    'avg_time_per_epoch': best['avg_time_per_epoch'],
    'F1': best['F1'],
    'metrics/mAP50-95(B)': best['metrics/mAP50-95(B)']
}])
best_row.to_csv("best_${model}.csv", index=False)

EOF
    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        pandas: \$(python -c "import pandas; print(pandas.__version__)" 2>&1 | cut -f '2' -d ' ')
    END_VERSIONS
    """

    stub:
    """

    """
}
