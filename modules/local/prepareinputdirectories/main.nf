process PREPAREINPUTDIRECTORIES {
    label 'process_low'

    input:
    tuple path(trainI), path(trainL), path(valI), path(valL), val(classes)

    output:
    tuple path("dataset/"), val(classes), emit: dirs

    when:
    task.ext.when == null || task.ext.when

    script:
    """
    mkdir -p dataset/train/images
    mkdir -p dataset/train/labels
    mkdir -p dataset/val/images
    mkdir -p dataset/val/labels


    cp ${trainI} dataset/train/images
    cp ${trainL} dataset/train/labels
    cp ${valI} dataset/val/images
    cp ${valL} dataset/val/labels
    """

    stub:
    """
    mkdir -p dataset/train/images
    mkdir -p dataset/train/labels
    mkdir -p dataset/val/images
    mkdir -p dataset/val/labels
    """
}
