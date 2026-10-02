process TRANSFORMERVALIDATION {
    label 'process_gpu'

    container "oras://community.wave.seqera.io/library/opencv_torchvision_pip_torch:c1b55e09e2f5022f"
    conda "${moduleDir}/environment.yml"

    input:
    path (model)

    output:
    // TODO nf-core: Named file extensions MUST be emitted for ALL output channels
    path "${model}", emit: model
    // TODO nf-core: List additional required output channels/values here
    // TODO nf-core: Update the command here to obtain the version number of the software used in this module
    // TODO nf-core: If multiple software packages are used in this module, all MUST be added here
    //               by copying the line below and replacing the current tool with the extra tool(s)
    tuple val("${task.process}"), val('transformervalidation'), eval("transformervalidation --version"), topic: versions, emit: versions_transformervalidation

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    """

    """

    stub:
    def args = task.ext.args ?: ''
        """
    echo $args
    """
}
