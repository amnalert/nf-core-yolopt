process TRANSFORMERMODELS {
    tag "${run_idx}_${file("${model}").baseName}"
    label 'process_gpu'

    container "oras://community.wave.seqera.io/library/opencv_torchvision_pip_torch:c1b55e09e2f5022f"
    conda "${moduleDir}/environment.yml"

    publishDir "${params.outdir}"

    input:
    tuple val(model), val(run_idx), path(dataset_pt), val(classes), val(singlet)
    val(epochs)
    path(trainpy)

    output:
    tuple path("${run_idx}_${file("${model}").baseName}.pt"), val(epochs), val(classes), emit: model_info
    tuple val("${task.process}"), val('torchvision'), eval("python -c 'import torchvision; print(torchvision.__version__)'"), topic: versions, emit: versions_torchvision

    when:
    task.ext.when == null || task.ext.when

    script:
    def model_base = file("${model}").baseName
    def batch_size = 0
    if (params.batch_size instanceof Integer) {
        if (params.batch_size == -1) {
            log.warn("--batch_size -1 only works for YOLO models. Defaulting to --batch_size 8 for ${model_base}")
            batch_size = 8
        } else if (params.batch_size <= 0) {
            log.warn("--batch_size cannot be less than -1 or equal to 0. Defaulting to --batch_size 8 for ${model_base}")
            batch_size = 8
        } else {
            batch_size = params.batch_size
        }
    } else {
        log.warn("--batch_size not of type Integer. Defaulting to --batch_size 8 for ${model_base}")
        batch_size = 8
    }
    """
    python -u ${trainpy} \\
        --model ${model_base} \\
        --dataset ${dataset_pt} \\
        --num-classes ${classes.size()} \\
        --batch-size ${batch_size} \\
        --workers ${task.cpus - 1} \\
        --run-idx ${run_idx} | grep -v '^[0-9].*%\$'
    """

    stub:
    def model_base = file("${model}").baseName
    def args = task.ext.args ?: ''
    """
    touch ${run_idx}_${model_base}.pt
    """
}
