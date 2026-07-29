process YOLOMODELS {
    tag "${run_idx}_${file("${model}").baseName}"
    label 'process_gpu'
    errorStrategy 'retry'

    container "oras://community.wave.seqera.io/library/ultralytics_pytorch-cuda_tqdm_torchvision_pytorch:7f30148bc92b467b"

    input:
    tuple val(model), val(run_idx), path(dataset), val(classes), path(singlet)
    val(epochs)

    output:
    tuple path ("${run_idx}_${file("${model}").baseName}.pt"), path ("${run_idx}_${file("${model}").baseName}_run/"), emit: run_info
    tuple val("${task.process}"), val('yolo'), eval("yolo version"), topic: versions, emit: versions_yolo

    when:
    task.ext.when == null || task.ext.when

    script:
    def model_base = file("${model}").baseName
    def seed
    if (params.seed == false) {
        seed = new Random().nextInt(1_000_000)
    } else {
        seed = params.seed
    }
    """
    nvidia-smi || true

    export YOLO_CONFIG_DIR=\$PWD/.yolo
    mkdir -p \$YOLO_CONFIG_DIR

    export YOLO_DATASETS_DIR=\$PWD/dataset
    export ULTRALYTICS_DATASETS_DIR=\$YOLO_DATASETS_DIR

    # Create data.yaml file with absolute paths
    cat > data.yaml <<EOF
    train: \$PWD/dataset/train/images
    val: \$PWD/dataset/val/images
    nc: ${classes.size()}
    names: ${classes}
    EOF

    MODEL_PRE="${model}"
    MODEL_SUFFIX=""

    # Model size handling
    if [ -n "${singlet}" ]; then
        if [ -z "${singlet}" ]; then
            echo "ERROR: pretrained_singlet was requested but no path was provided."
            exit 1
        fi

        MODEL_TO_USE="${model}"

    # yolov3 handling
    elif [[ "${model}" == "yolov3.pt" ]]; then
        case "${params.size}" in
            n|s|t|tiny|tinyu|-tiny|-tinyu) MODEL_SUFFIX="-tinyu" ;;
            m|b|l|x|c|e) MODEL_SUFFIX="u" ;;
            *)
                echo "Requested model size not proper for yolov3, using default (yolov3u.pt)"
                MODEL_SUFFIX="u"
                ;;
        esac

        MODEL_TO_USE="\${MODEL_PRE%.pt}\${MODEL_SUFFIX}.pt"

    # yolov9 handling (tsmce instead of nsmlx)
    elif [[ "${model}" == "yolov9.pt" ]]; then
        case "${params.size}" in
            n|tiny|tinyu|-tiny|-tinyu) MODEL_SUFFIX="t" ;;
            s) MODEL_SUFFIX="s" ;;
            m|b) MODEL_SUFFIX="m" ;;
            l) MODEL_SUFFIX="c" ;;
            x) MODEL_SUFFIX="e" ;;
            t|c|e) MODEL_SUFFIX="${params.size}" ;;
            *)
                echo "Requested model size not of nsmlx or tsmce, using default (yolov9m.pt)"
                MODEL_SUFFIX="m"
                ;;
        esac

        MODEL_TO_USE="\${MODEL_PRE%.pt}\${MODEL_SUFFIX}.pt"
    
    # rtdetr handling (lx only)
    elif [[ "${model}" == "rtdetr.pt" ]]; then
        case "${params.size}" in
            n|t|s|m|b|c|l|tiny|tinyu|-tiny|-tinyu) MODEL_SUFFIX="-l" ;;
            e|x) MODEL_SUFFIX="-x" ;;
            *)
                echo "Requested model size not of nsmlx, using default(rtdetr-l.pt)"
                MODEL_SUFFIX="-l"
                ;;
        esac
            
        MODEL_TO_USE="\${MODEL_PRE%.pt}\${MODEL_SUFFIX}.pt"

    # Default handling
    else
        case "${params.size}" in
            n|t|tiny|tinyu|-tiny|-tinyu) MODEL_SUFFIX="n" ;;
            s) MODEL_SUFFIX="s" ;;
            m|b) MODEL_SUFFIX="m" ;;
            c|l) MODEL_SUFFIX="l" ;;
            e|x) MODEL_SUFFIX="x" ;;
            *)
                echo "Requested model size not of nsmlx or tsmce, using default (\${MODEL_PRE%.pt}m.pt)"
                MODEL_SUFFIX="m"
                ;;
        esac
        MODEL_TO_USE="\${MODEL_PRE%.pt}\${MODEL_SUFFIX}.pt"
    fi

    N=0
    if [ "${params.retrain}" = "true" ]; then
        NUM_EPOCHS=${epochs}

        # Resume logic
        RESUME='true'
        if [ \$N == 0 ]; then
            RESUME='false'
            ((N += 1))
        fi

        while true; do
            # Run yolo training and validation
            yolo detect train \\
                model=\$MODEL_TO_USE \\
                data=data.yaml \\
                epochs=\$NUM_EPOCHS \\
                batch=${params.batch_size} \\
                imgsz=${params.image_size} \\
                device=0 \\
                project=\$PWD \\
                name=${run_idx}_${model_base}_run \\
                seed=${seed} \\
                deterministic=True \\
                workers=${task.cpus} \\
                amp=True \\
                resume=\$RESUME

            status=\${PIPESTATUS[0]}

            # Failed training
            if [ \$status -ne 0 ]; then
                echo "YOLO crashed (Exit: \$status). Retrying..."
            fi

            # Check output to see if stopped early
            if tail -1 ${run_idx}_${model_base}_run/results.csv | grep '^100,' ; then
                echo "INFO: Training stopped early due to no improvement."
                break
            fi

            # Add epochs and resume
            echo "INFO: Model is still improving. Continuing for 100 more epochs..."
            ((NUM_EPOCHS += 100))
            sleep 5
        done
    else
        # Run yolo training and validation
        yolo detect train \\
            model=${model} \\
            data=data.yaml \\
            epochs=${epochs} \\
            batch=${params.batch_size} \\
            imgsz=${params.image_size} \\
            device=0 \\
            project=\$PWD \\
            name=${run_idx}_${model_base}_run \\
            seed=${seed} \\
            deterministic=True \\
            workers=${task.cpus} \\
            amp=True

        # Check output to see if stopped early (FYI only, no logic)
        if grep '^100,' ${run_idx}_${model_base}_run/results.csv | tail -1; then
            echo "INFO: Training stopped early due to no improvement."
        fi
    fi

    mv ${run_idx}_${model_base}_run/weights/last.pt ./${run_idx}_${model_base}.pt

    # Save version information
    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        ultralytics: \$(yolo version 2>&1 | cut -f '2' -d ' ')
    END_VERSIONS
    """

    stub:
    """
    touch ${run_idx}_${model.baseName}.pt
    mkdir -p ${run_idx}_${model.baseName}_run

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        ultralytics: \$(yolo version 2>&1 | cut -f '2' -d ' ')
    END_VERSIONS
    """
}
