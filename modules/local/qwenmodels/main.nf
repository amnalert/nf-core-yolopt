process QWENMODELS {
    tag "${run_idx}_${model.tokenize('.')[0]}"
    label 'process_gpu'

    input:
    tuple val(model), val(run_idx), path(dataset), val(classes), path(config), val(singlet)
    val(epochs)

    output:
    tuple val("${task.process}"), val('qwenmodels'), eval("qwenmodels --version"), topic: versions, emit: versions_qwenmodels

    when:
    task.ext.when == null || task.ext.when

    script:
    """
    """

    stub:
    def args = task.ext.args ?: ''
    """
    """
}
