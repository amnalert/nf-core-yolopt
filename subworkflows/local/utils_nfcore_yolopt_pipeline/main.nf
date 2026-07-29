//
// Subworkflow with functionality specific to the nf-core/yolopt pipeline
//

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    IMPORT FUNCTIONS / MODULES / SUBWORKFLOWS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/


include { completionEmail           } from '../../nf-core/utils_nfcore_pipeline'
include { completionSummary         } from '../../nf-core/utils_nfcore_pipeline'
include { UTILS_NFCORE_PIPELINE     } from '../../nf-core/utils_nfcore_pipeline'
include { UTILS_NEXTFLOW_PIPELINE   } from '../../nf-core/utils_nextflow_pipeline'

def parseLabelClasses(labelFile) {
    def classes = []
    labelFile.readLines().each { line ->
        line = line.trim()
        if (!line) return
        def fields = line.split('\\s+')
        if (fields.size() > 0) {
            try {
                classes << fields[0].toInteger()
            } catch (Exception e) {
                log.warn "Unable to parse class index from label file ${labelFile.name}: ${line}"
            }
        }
    }
    return classes
}

def representativeClass(labelFile) {
    def classes = parseLabelClasses(labelFile)
    if (classes.isEmpty()) {
        return -1
    }
    def counts = classes.countBy { it }
    return counts.max { it.value }.key
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    SUBWORKFLOW TO INITIALISE PIPELINE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow PIPELINE_INITIALISATION {

    take:
    version           // boolean: Display version and exit
    nextflow_cli_args //   array: List of positional nextflow CLI args
    outdir            //  string: The output directory where the results will be saved
    images            //  string: Path to directory of images
    labels             //  string: Path to directory of labels

    main:

    ch_versions = channel.empty()
    ch_classes  = channel.empty()
    
    //
    // Print version and exit if required and dump pipeline parameters to JSON file
    //
    UTILS_NEXTFLOW_PIPELINE (
        version,
        true,
        outdir,
        workflow.profile.tokenize(',').intersect(['conda', 'mamba']).size() >= 1
    )

    //
    // Check config provided to the pipeline
    //
    UTILS_NFCORE_PIPELINE (
        nextflow_cli_args
    )

    //
    // Create channel from input directory of images and labels provided through params.images_dir and params.labels_dir
    //

    // Create maps of basename -> file
    def imagesMap = file(images).listFiles().findAll{f -> (f.name.toLowerCase().endsWith(".jpg") || f.name.toLowerCase().endsWith(".png")) }.collectEntries { it ->
        [(it.baseName): file(it)]
    }

    def labelsMap = file(labels).listFiles().findAll{f -> f.name.toLowerCase().endsWith(".txt")}.collectEntries { it ->
        [(it.baseName): file(it)]
    }

    // Check input label formats
    def labelFormats = labelsMap.collectEntries { basename, labelFile ->
        def line = labelFile.readLines().find { it -> it.trim() }
        if (!line) {
            [(basename): "unknown"]
        } else {
            def n = line.tokenize().size()

            def format = n == 5 ? "detect" : (n >= 7 && n % 2 == 1) ? "segment" : "pose"
            
            [(basename): format]
        }

    }
    // Determine dominant format
    def labelFormat = labelFormats.values().countBy{ it -> it }.max{ it -> it.value }.key
    println "Detected dominant label format: ${labelFormat}"
    // Remove label/image pairs that don't match dominant format
    labelsMap = labelsMap.findAll { basename, _labelFile ->
        labelFormats[basename] == labelFormat
    }
    imagesMap = imagesMap.findAll { basename, _imageFile ->
        labelsMap.containsKey(basename)
    }


    // Warn about unmatched images
    (imagesMap.keySet() - labelsMap.keySet()).each { key ->
        log.warn("Missing label for ${imagesMap[key].name}")
    }

    // Warn about unmatched labels
    (labelsMap.keySet() - imagesMap.keySet()).each { key ->
        log.warn("Missing image for ${labelsMap[key].name}")
    }

    // Split handling, using stratified sampling based on the YOLO class indices in each label file
    def splitRatio = params.split instanceof String ? params.split.toDouble() : params.split as double
    ch_pairs = channel
        .of(
            imagesMap.keySet()
                .intersect(labelsMap.keySet())
                .collect { name ->
                    tuple(imagesMap[name], labelsMap[name])
                }
        )

    ch_pairs
        .map { pairs ->
            def rng = params.seed instanceof Integer ? new Random(params.seed) : new Random()
            def grouped = pairs.groupBy { pair -> representativeClass(pair[1]) }

            def trainPairs = []
            def valPairs = []

            grouped.each { _cls, group ->
                def shuffled = group.toList()
                shuffled.shuffle(rng)
                int splitIndex = (shuffled.size() * splitRatio).toInteger()
                trainPairs.addAll(shuffled[0..<splitIndex])
                valPairs.addAll(shuffled[splitIndex..<shuffled.size()])
            }

            trainPairs.shuffle(rng)
            valPairs.shuffle(rng)

            [
                trainImages: trainPairs.collect { pair -> pair[0] },
                trainLabels: trainPairs.collect { pair -> pair[1] },
                valImages:   valPairs.collect { pair -> pair[0] },
                valLabels:   valPairs.collect { pair -> pair[1] }
            ]

        }.set { ch_split_result }
    
    ch_images_and_labels = ch_split_result.map { split ->
        tuple(
            split.trainImages, // train images
            split.trainLabels, // train labels
            split.valImages,   // val images
            split.valLabels    // val labels
        )   // tuple( [train/images], [train/labels], [val/images], [val/labels] )
    }

    ch_images_and_labels.subscribe { split ->
        log.info "Training images: ${split[0].size()}, Training labels: ${split[1].size()}, Validation images: ${split[2].size()}, Validation labels: ${split[3].size()}"
        log.info "Please ensure that the number of training images matches the number of training labels, and the number of validation images matches the number of validation labels."
    }

    // yaml for yolo
    if ( params.class_names instanceof String ) {
        def textd = new File(params.class_names).text.trim()
        def listd = Eval.me(textd)
        ch_classes = channel.of([listd])
        ch_classes.subscribe { clslist ->
            log.info "Classes: ${clslist}"
        }
    } else if ( (params.class_names instanceof List) && (params.class_names.size() == 0) ) {
        error("Please provide class names with --class_names class0,class1,class2,etc or a .txt file oneliner with a groovy list of class names that match classes in the labels files. See documentation for more info.")
    } else if ( params.class_names instanceof List) {
        ch_classes = channel.of([params.class_names])
        ch_classes.subscribe { clslist ->
            log.info "Classes: ${clslist}"
        }
    } else {
        error("--class_names must be either path/to/file/of/class_names_groovy_list.txt or ['groovy', 'list', 'of', 'class', 'names']")
    }

    ch_images_labels_classes = ch_images_and_labels
        .combine(ch_classes)

    // Seeding
    if ( params.seed == true ) {
        seed = new Random().nextInt(1_000_000)
        log.info """
        Seed randomly chosen because --seed was specified with no integer: ${seed}
        Warning: If you are creating multiple models of the same version, a set seed will make those models produce the same output.
        Only use this option to compare different model versions to each other.
        """    
    } else if ( params.seed == false ) {
        seed = false
    } else if ( params.seed instanceof Integer ) {
        seed = params.seed
        log.info """
        Seed explicitly set: ${seed}
        Warning: If you are creating multiple models of the same version, a set seed will make those models produce the same output.
        Only use this option to compare different model versions to each other.
        """    
    } else {
        log.info("Set seed is not an integer and cannot be used as a seed. Skipping seeding.")
        seed = false
    }
    
    params.seed = seed

    emit:
    train_data  = ch_images_labels_classes 
    versions    = ch_versions
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    SUBWORKFLOW FOR PIPELINE COMPLETION
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

workflow PIPELINE_COMPLETION {

    take:
    email           //  string: email address
    email_on_fail   //  string: email address sent on pipeline failure
    plaintext_email // boolean: Send plain-text email instead of HTML
    outdir          //    path: Path to output directory where results will be published
    monochrome_logs // boolean: Disable ANSI colour codes in log output

    main:
    summary_params = [:]

    //
    // Completion email and summary
    //
    workflow.onComplete {
        if (email || email_on_fail) {
            completionEmail(
                summary_params,
                email,
                email_on_fail,
                plaintext_email,
                outdir,
                monochrome_logs,
                []
            )
        }

        completionSummary(monochrome_logs)

    }

    workflow.onError {
        log.error "Pipeline failed. Please refer to troubleshooting docs for common issues: https://nf-co.re/docs/running/troubleshooting"
    }
}

/*
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    FUNCTIONS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
*/

//
// Validate channels from input samplesheet
//
def validateInputSamplesheet(input) {
    def (metas, fastqs) = input[1..2]

    // Check that multiple runs of the same sample are of the same datatype i.e. single-end / paired-end
    def endedness_ok = metas.collect{ meta -> meta.single_end }.unique().size == 1
    if (!endedness_ok) {
        error("Please check input samplesheet -> Multiple runs of a sample must be of the same datatype i.e. single-end or paired-end: ${metas[0].id}")
    }

    return [ metas[0], fastqs ]
}
//
// Generate methods description for MultiQC
//
def toolCitationText() {
    // TODO nf-core: Optionally add in-text citation tools to this list.
    // Can use ternary operators to dynamically construct based conditions, e.g. params["run_xyz"] ? "Tool (Foo et al. 2023)" : "",
    // Uncomment function in methodsDescriptionText to render in MultiQC report
    def citation_text = [
            "Tools used in the workflow included:",
            "."
        ].join(' ').trim()

    return citation_text
}

def toolBibliographyText() {
    // TODO nf-core: Optionally add bibliographic entries to this list.
    // Can use ternary operators to dynamically construct based conditions, e.g. params["run_xyz"] ? "<li>Author (2023) Pub name, Journal, DOI</li>" : "",
    // Uncomment function in methodsDescriptionText to render in MultiQC report
    def reference_text = [
        ].join(' ').trim()

    return reference_text
}

def methodsDescriptionText(mqc_methods_yaml) {
    // Convert  to a named map so can be used as with familiar NXF ${workflow} variable syntax in the MultiQC YML file
    def meta = [:]
    meta.workflow = workflow.toMap()
    meta["manifest_map"] = workflow.manifest.toMap()

    // Pipeline DOI
    if (meta.manifest_map.doi) {
        // Using a loop to handle multiple DOIs
        // Removing `https://doi.org/` to handle pipelines using DOIs vs DOI resolvers
        // Removing ` ` since the manifest.doi is a string and not a proper list
        def temp_doi_ref = ""
        def manifest_doi = meta.manifest_map.doi.tokenize(",")
        manifest_doi.each { doi_ref ->
            temp_doi_ref += "(doi: <a href=\'https://doi.org/${doi_ref.replace("https://doi.org/", "").replace(" ", "")}\'>${doi_ref.replace("https://doi.org/", "").replace(" ", "")}</a>), "
        }
        meta["doi_text"] = temp_doi_ref.substring(0, temp_doi_ref.length() - 2)
    } else meta["doi_text"] = ""
    meta["nodoi_text"] = meta.manifest_map.doi ? "" : "<li>If available, make sure to update the text to include the Zenodo DOI of version of the pipeline used. </li>"

    // Tool references
    meta["tool_citations"] = ""
    meta["tool_bibliography"] = ""

    // TODO nf-core: Only uncomment below if logic in toolCitationText/toolBibliographyText has been filled!
    // meta["tool_citations"] = toolCitationText().replaceAll(", \\.", ".").replaceAll("\\. \\.", ".").replaceAll(", \\.", ".")
    // meta["tool_bibliography"] = toolBibliographyText()


    def methods_text = mqc_methods_yaml.text

    def engine =  new groovy.text.SimpleTemplateEngine()
    def description_html = engine.createTemplate(methods_text).make(meta)

    return description_html.toString()
}
