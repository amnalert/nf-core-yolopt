/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT MODULES / SUBWORKFLOWS / FUNCTIONS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

include { YOLOMODELS } from '../../../modules/local/yolomodels/main.nf'
include { QWENMODELS } from '../../../modules/local/qwenmodels/main.nf'
include { TRANSFORMERMODELS  } from '../../../modules/local/transformermodels/main.nf' 
include { YOLO2PYTORCH } from '../../../modules/local/yolo2pytorch/main.nf'
include { TRANSFORMERVALIDATION } from '../../../modules/local/transformervalidation/main.nf'

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    RUN MAIN WORKFLOW
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

def trueTo1(parameter) {
    def to1 = (parameter instanceof String) ? (parameter ? 1 : 0) : (parameter ?: 0)
    return to1
}

workflow trainingAndValidation {
    take:
    ch_untrained // tuple( [trainI, trainL, valI, valL], classes )

    main:
    def ch_versions = channel.empty()

    //
    // YOLO MODELS
    //

    ch_epochs = channel.of(params.epochs)

    if (params.retrain == "true") {
        ch_epochs = channel.of(101) // YOLO checks every 100 epochs to determine if a model has improved significantly
    } else {
        ch_epochs = channel.of(params.epochs)
    }

    def yolosum = [
        trueTo1(params.yolov3),
        trueTo1(params.yolov5),
        trueTo1(params.yolov8),
        trueTo1(params.yolov9),
        trueTo1(params.yolov10),
        trueTo1(params.yolov11),
        trueTo1(params.yolov12),
        trueTo1(params.yolo26),
        trueTo1(params.rtdetr)
    ].sum()

    if (params.pretrained_singlet) {
        if (file(params.pretrained_singlet).exists()) {
            // Pretrained model file
            tmodel = file(params.pretrained_singlet)

            trained = YOLOMODELS(
                ch_untrained.map{ dataset, classes ->
                    tuple("${tmodel.name}", 0, dataset, classes, tmodel)
                },
                ch_untrained.combine(ch_epochs).map{ _d, _c, e -> e}
            )
        } else {
            log.error("--pretrained_singlet must be a path to an existing pytorch weights file.") 
        }

    } else if (yolosum > 0) {

        // Fresh training
        def models_grid = [
            'yolov3.pt': trueTo1(params.yolov3),
            'yolov5.pt': trueTo1(params.yolov5),
            'yolov8.pt': trueTo1(params.yolov8),
            'yolov9.pt': trueTo1(params.yolov9),
            'yolov10.pt': trueTo1(params.yolov10),
            'yolo11.pt': trueTo1(params.yolov11),
            'yolo12.pt': trueTo1(params.yolov12),
            'yolo26.pt': trueTo1(params.yolo26),
            'rtdetr.pt': trueTo1(params.rtdetr)
        ]

        // Show the models and how many that will be trained based on the user input
        println "YOLO models to be trained: ${models_grid.findAll { _model, counts -> counts > 0 }.keySet()}"
        println "Number of runs per model: ${models_grid.findAll { _model, counts -> counts > 0 }.values()}"

        def ch_expanded = ch_untrained.map { dataset, classes ->
            models_grid.collectMany { model, counts ->
                (0..<counts).collect { run_idx ->
                    tuple(model, run_idx, dataset, classes, null) // new tuple per model per numer of times model is requested
                }
            }
        }.flatMap()

        trained = YOLOMODELS ( 
            ch_expanded, //     tuple val(model), val(run_idx), path(dataset), val(classes), val(singlet)
            ch_untrained.combine(ch_epochs).map{ _d, _c, e -> e}
        )
    }

    // YOLO and RT-DETR models are great at detection, but a little bit worse at classification
    // Transformer models from pytorch/timm can be a second step for more accurate classification, or trained by themselves

    //
    // TRANSFORMER MODELS
    //

    // Pytorch models require one label per image
    // Therefore, if yolo format is detected, use bounding boxes labels to crop images
    // fish_dataset/
    //      train/
    //          yelloweye/
    //              crop0001.jpg
    //              crop0002.jpg
    //          black/
    //          canary/
    //      val/
    //      test/

    def vitsum = [
        trueTo1(params.vitb16),
        trueTo1(params.vitb32),
        trueTo1(params.vitl16),
        trueTo1(params.vitl32)
    ].sum()

    ch_trained = channel.empty()

    if ( vitsum > 0 ) {
        y2p_out = YOLO2PYTORCH( // Crop images
            ch_untrained
        )

        // models
        def vit_models_grid = [
            'vit_b_16': trueTo1(params.vitb16), 
            'vit_b_32': trueTo1(params.vitb32), 
            'vit_l_16': trueTo1(params.vitl16), 
            'vit_l_32': trueTo1(params.vitl32)  
        ]

        // Show the models and how many that will be trained based on the user input
        println "ViT models to be trained: ${vit_models_grid.findAll { _model, counts -> counts > 0 }.keySet()}"
        println "Number of runs per model: ${vit_models_grid.findAll { _model, counts -> counts > 0 }.values()}"

        def ch_expanded = y2p_out.dataset_pt.map { dataset, classes ->
            vit_models_grid.collectMany { model, counts ->
                (0..<counts).collect { run_idx ->
                    tuple(model, run_idx, dataset, classes, 'False') // new tuple per model per numer of times model is requested
                }
            }
        }.flatMap()

        ch_trainpy = channel.fromPath("${projectDir}/modules/local/transformermodels/train.py")

        trained = TRANSFORMERMODELS(
            ch_expanded,
            ch_expanded.combine(ch_epochs).map{ _m, _r, _d, _c, _s, e -> e },
            ch_expanded.combine(ch_trainpy).map{ _m, _r, _d, _c, _s, p -> p }
        )

        //validated = TRANSFORMERVALIDATION(
        //    trained.model_info // model, val(epochs), val(class_list)
        //)

        ch_trained = trained.model_info
    }

    // Swin Transformers

    // ConvNeXt

    // ResNet

    // EfficientNet

    // MobileNet, ShuffleNet, SqueezeNet

    // DenseNet

    //
    // QWEN-VL MODELS
    //

    // Qwen is a vision-language model, meaning it generates text based off the image. It is better for reasoning than classification
    // Qwen wants: dataset/train.jsonl, dataset/val.jsonl, and dataset/images/*
    // where .jsonl files contain info in OpenAI format about images and labels
    // Also wants a config file, so input struct should be     tuple val(model), val(run_idx), path(dataset), val(classes), path(config), val(singlet)
    // Plus val(epochs) if necessary

    emit:
    models  = ch_trained // tuple path(model.pt), path(./run/)
    versions= ch_versions

}