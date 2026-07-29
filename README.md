# Computer Vision as a Nextflow Pipeline

Train your own Computer Vision models via a Nextflow pipeline.

## Description

This pipeline standardizes input and currently converts it to train and validate  most Torchvision and Ultralytics models. Future work is in progress to allow it to handle more models. 

This pipeline originally started as a way to compare different versions of YOLO models on a Rockfish dataset to help me understand how training works, but has since expanded to be a pipeline anyone can use to create object detection models from their data. Some artifacts of this and nf-core TODOs may still be present from initial pipeline template creation.

## Getting Started

### Dependencies

* Nextflow (See [here](https://docs.seqera.io/nextflow/install) for installation information.)
    * I personally recommend using either [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html)(for personal computers) or [Apptainer/Singularity](https://apptainer.org/docs/admin/main/installation.html)(for High-performance computing clusters) with Nextflow, but they have other options as well

The nice thing about Nextflow is that it keeps its various processes separate from each other, meaning no further dependencies are necessary as the pipeline will automatically install and compartmentalize them as necessary. A list of all tools used will be included in later versions of this pipeline as it is developed into the [nf-core style](https://nf-co.re/docs/developing/overview).

### Installing

* WIP. I want to make it a simple repo.zip that you can click on to download and extract and immediately run but I'm not great with Github yet, bear with me.

### Usage

This will be changed in the future, but for now:

* Ensure Nextflow is installed and in your PATH
* Download and extract the latest version of this repo
* Prepare dataset input according to this directory structure:
```
dataset/
│
├── images/
│   ├── img1.jpg
│   └── img2.jpg
│
└── labels/
    ├── img1.txt
    └── img2.txt
```

Image filenames correspond to their label filenames. Label files are in Ultralytics' YOLO normalized rectangle format:
```
class_id center_x center_y width height
```
![Ultralytics YOLO Format Image Example](https://cdn.jsdelivr.net/gh/ultralytics/assets@main/docs/two-persons-tie.avif)

See [here](https://docs.ultralytics.com/datasets/detect#supported-dataset-formats) for details on YOLO formatting. The pipeline automatically creates a data.yaml file based on user parameters, and reorganizes the data to work with any supported CV model.

I recommend [cvat.ai](https://www.cvat.ai) for labelling images, but one of my goals is to eventually create my own open source, locally run program for personal dataset upload, annotation, labelling, and model training, so keep an eye out.

Run the pipeline using the following command in the repo directory(or replace nf-core-yolopt/ with the path/to/nf-core-yolopt/):
```
nextflow run nf-core-yolopt/ -profile your_profile --param1 x --param2 x
```

Check the [nextflow.config](nextflow.config) file for parameter information. I currently know of a bug where if you specify models numerically on the command line(ex. --yolov8 4) it sometimes decides to make like 50 of them. I'm not sure why, but code that handles it is stored in the [trainingandvalidation](nf-core-yolopt/subworkflows/local/trainingandvalidation/main.nf) subworkflow if you want to help me figure that out. For now, if you really do want to train a bunch of models at the same time, use a profile in the config and it will avoid this bug.

## Help

* [Nextflow docs](https://docs.seqera.io/nextflow/)
* [Apptainer docs](https://apptainer.org/docs/user/main/)
* [Conda docs](https://docs.conda.io/en/latest/)
* [Ultralytics docs](https://docs.ultralytics.com)
* [Torchvision docs](https://docs.pytorch.org/vision/stable/index.html)
* [OpenCV docs](https://docs.opencv.org/5.0/)

## Authors

[@amnalert](https://github.com/amnalert)

## Version History

* 1.0.0dev

## License

This project is licensed under the terms of the [MIT License](LICENSE) as required by [nf-co.re](https://nf-co.re) pipelines. You can use, modify, and distribute it freely, even for commercial purposes, as long as the original copyright notice is included.