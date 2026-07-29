/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT MODULES / SUBWORKFLOWS / FUNCTIONS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/
include { softwareVersionsToYAML } from '../subworkflows/nf-core/utils_nfcore_pipeline'
include { methodsDescriptionText } from '../subworkflows/local/utils_nfcore_yolopt_pipeline'

include { trainingAndValidation } from '../subworkflows/local/trainingandvalidation/main.nf'
include { modelEvaluation       } from '../subworkflows/local/modelevaluation/main.nf'

include { PREPAREINPUTDIRECTORIES}from '../modules/local/prepareinputdirectories/main.nf'

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    RUN MAIN WORKFLOW
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow YOLOPT {

    take:
    train_data // [ [train/images], [train/labels], [val/images], [val/labels], [classes] ]

    main:

    def ch_versions = channel.empty()

    ch_raw_files = train_data

    PREPAREINPUTDIRECTORIES(
        ch_raw_files
    )

    ch_untrained = PREPAREINPUTDIRECTORIES.out.dirs

    // Training and validation subworkflow
    trainingAndValidation( ch_untrained )

    // Model evaluation and statistics workflow
    modelEvaluation( trainingAndValidation.out.models )

    //
    // Collate and save software versions
    //
    def topic_versions = channel.topic("versions")
        .distinct()
        .branch { entry ->
            versions_file: entry instanceof Path
            versions_tuple: true
        }

    def topic_versions_string = topic_versions.versions_tuple
        .map { process, tool, version ->
            [ process[process.lastIndexOf(':')+1..-1], "  ${tool}: ${version}" ]
        }
        .groupTuple(by:0)
        .map { process, tool_versions ->
            tool_versions.unique().sort()
            "${process}:\n${tool_versions.join('\n')}"
        }

    def ch_collated_versions = softwareVersionsToYAML(ch_versions.mix(topic_versions.versions_file))
        .mix(topic_versions_string)
        .collectFile(
            storeDir: "${params.outdir}/pipeline_info",
            name: 'nf_core_'  +  'yolopt_software_'  + 'versions.yml',
            sort: true,
            newLine: true
        )
    emit:
    best_csv       = modelEvaluation.out.best_csv      // channel: [ path(best_models.csv) ]
    trained_models = modelEvaluation.out.trained_models  // channel: [ path(models/) ]
    versions       = ch_collated_versions                 // channel: [ path(versions.yml) ]
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    THE END
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/
