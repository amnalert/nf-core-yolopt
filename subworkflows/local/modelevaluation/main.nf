include { COMPAREMODELS } from '../../../modules/local/comparemodels/main.nf'
include { COLLATEBESTMODELS } from '../../../modules/local/collatebestmodels/main.nf'

workflow modelEvaluation {

    take:
    models  // tuple path(model.pt), path(./run/)

    main:
    ch_versions = channel.empty()

    // collect all tuples from models into one item [ [model1.pt, run1/], [model2.pt, run2/], ... ]
    ch_model_runs = models

    // Extract best info from models
    COMPAREMODELS (
        ch_model_runs
    )

    // Collate best model info into a single csv file
    ch_best_models_csvs = COMPAREMODELS.out.best.collect()
    ch_best_models      = COMPAREMODELS.out.models.collect()

    COLLATEBESTMODELS (
        ch_best_models_csvs,
        ch_best_models
    )

    emit:
    best_csv    = COLLATEBESTMODELS.out.csv
    trained_models = COLLATEBESTMODELS.out.models
    versions    = ch_versions

}
