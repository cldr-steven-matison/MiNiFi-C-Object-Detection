<div align="center">

<img src="docs/images/jetson-street.jpg" alt="A dashcam frame scored inside a MiNiFi C++ agent: green boxes on four cars, a truck and a pedestrian, with the camera's burned-in telemetry masked out" width="860">

# MiNiFi C++ Object Detection Demo

**Object detection and scene classification inside a MiNiFi C++ agent, on the CPU, from a dashcam clip to boxed frames and one JSON record per frame.**

The same flow runs as a bench agent, in a Kubernetes pod, as an Edge Flow Manager class and on a Jetson Orin Nano.

The full walkthrough is the blog post [How To: Object Detection with Nvidia Nano and Apache MiNiFi](https://cldr-steven-matison.github.io/blog/How-To-Object-Detection-with-Nvidia-Nano-and-Apache-MiNiFi/).

[![ci](https://github.com/cldr-steven-matison/MiNiFi-C-Object-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/cldr-steven-matison/MiNiFi-C-Object-Detection/actions/workflows/ci.yml)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![shellcheck](https://img.shields.io/badge/shellcheck-clean-brightgreen.svg)
![ruff](https://img.shields.io/badge/ruff-clean-brightgreen.svg)

![MiNiFi C++](https://img.shields.io/badge/MiNiFi%20C%2B%2B-2.26.09-1ebeea)
![minifi_tensor](https://img.shields.io/badge/minifi__tensor-Technical%20Preview-orange)
![Edge Flow Manager](https://img.shields.io/badge/Edge%20Flow%20Manager-2.3.1-1ebeea)
![inference](https://img.shields.io/badge/inference-ONNX%20on%20CPU%20%C2%B7%20tract-blueviolet)
![YOLOv8s](https://img.shields.io/badge/detect-YOLOv8s%20%C2%B7%20COCO-blueviolet)
![Places365](https://img.shields.io/badge/classify-ResNet18%20%C2%B7%20Places365-blueviolet)

![arch](https://img.shields.io/badge/arch-x86__64%20%C2%B7%20aarch64-informational?logo=arm&logoColor=white)
![Ubuntu](https://img.shields.io/badge/Ubuntu-24.04-E95420?logo=ubuntu&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-pod-326CE5?logo=kubernetes&logoColor=white)
[![NVIDIA Jetson](https://img.shields.io/badge/NVIDIA-Jetson%20Orin%20Nano-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/embedded/jetson-orin-nano-developer-kit)
[![NanoStream](https://img.shields.io/badge/companion-NanoStream-5fd7d7)](https://github.com/steven-matison/NanoStream)

</div>

---

MiNiFi C++ 2.26.09 ships a new extension, `minifi_tensor`, that runs ONNX models inside the agent. I wanted to see it do something useful with video, so this demo streams dashcam clips from a MacBook to an edge agent that cuts them into frames, labels the scene, finds the cars, trucks and people, draws the boxes and writes one JSON record per frame. Everything runs inside MiNiFi, on the CPU. The same flow runs on a laptop-sized bench agent, in a Kubernetes pod, under Edge Flow Manager, and on a Jetson Orin Nano, and this repo carries every file you need to repeat it, plus one sample clip to run it on.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Get the bits](#get-the-bits) · [Build the models](#build-the-models) · [The video source](#the-video-source-on-a-macbook) · [Run 1, bench](#run-1-a-bench-agent-c2-off) · [Run 2, Kubernetes](#run-2-the-same-bench-in-a-kubernetes-pod) · [Run 3, EFM](#run-3-the-flow-from-edge-flow-manager) · [Run 4, Jetson](#run-4-a-jetson-orin-nano) · [Stop and clean up](#stop-run-again-and-clean-up) · [Troubleshooting](#troubleshooting) · [What I measured](#what-i-measured) · [ExtractVideoFrames](#extractvideoframes) · [Traps](#traps) · [NanoStream](#nanostream)

## Quick start

There are two ways in. The first is the smallest thing that shows the detection working: a folder of JPEGs through one agent, with no video, no Edge Flow Manager and no Kubernetes. The second is the full demo, a dashcam clip cut into frames, with the scene labelled and the boxes drawn. Both start from the same three steps. Every command runs as your normal user, apart from the one `sudo apt-get`, and the commands in each quick start run in order, in one terminal, so the variables stay set.

| You need | |
|---|---|
| A Linux box | Ubuntu 24.04, x86_64. On a Mac or Windows PC, an Ubuntu 24.04 VM or WSL2. aarch64 builds too (see [Get the bits](#get-the-bits)), but it isn't part of the tested quick start. |
| The agent | MiNiFi C++ 2.26.09 build `b42`, the base and the extra-extensions tarball. They come from Cloudera's archive and need your Cloudera Edge Management (CEM) archive username and password, which aren't the same as your support portal login. |
| Python | python 3.12 with `python3-venv` and `libpython3.12t64` on the box that runs the agent. The model build needs python 3.10 to 3.12; `models/make-models.sh` stops with a message on anything else. |
| Disk and time | about 3 GB free (most of it the Python environment that builds the models), and about 15 minutes the first time, most of it the model build |
| The video source | any box with `python3`; optional, the sample clip is in the repo |
| Runs 2 to 4 | `kubectl` with minikube or docker, Edge Flow Manager 2.3.1, a Jetson Orin Nano |

The network the box needs to reach:

| Host | What for |
|---|---|
| `archive.cloudera.com` | the agent tarballs (CEM archive credentials) |
| `github.com` | this repo, and the YOLOv8s checkpoint from the ultralytics releases |
| `pypi.org` (and `files.pythonhosted.org`) | the model build's `pip install`, and the agent's own first-start `pip install` of `opencv-python-headless` and `numpy` for ExtractVideoFrames (video flow only) |
| `download.pytorch.org` | the CPU-only torch wheels for the model build |
| `places2.csail.mit.edu`, `raw.githubusercontent.com` | the Places365 weights (plain HTTP) and its category list, for the video flow's second model |

### Set up once

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv curl libpython3.12t64
git clone https://github.com/cldr-steven-matison/MiNiFi-C-Object-Detection.git && cd MiNiFi-C-Object-Detection
```

The agent's Python extension loads the shared `libpython3.12` library at startup, even for a flow with no Python processor. Ubuntu's `python3` package doesn't install it and `libpython3.12t64` does. Without it the agent stops at startup with `Failed to find libpython path`.

Now download the agent. You need two files, the agent and the extra extensions, and the object detection components are only in the extra extensions file. They go into `~/efm-binaries/`, the folder `scripts/stage.sh` reads; this is the step that makes it.

```bash
export EFM_BINARIES=$HOME/efm-binaries
mkdir -p $EFM_BINARIES
URL=https://archive.cloudera.com/p/cem-agents/2.26.09/ubuntu24/apt/tars/nifi-minifi-cpp
BASE=nifi-minifi-cpp-2.26.09-b42-bin-linux.tar.gz
EXTRA=nifi-minifi-cpp-2.26.09-b42-extra-extensions-linux.tar.gz
read -p "CEM archive user: " CEM_USER
read -s -p "CEM archive password: " CEM_PASS; echo
(cd $EFM_BINARIES && curl -fL -u "$CEM_USER:$CEM_PASS" -O "$URL/$BASE" && curl -fL -u "$CEM_USER:$CEM_PASS" -O "$URL/$EXTRA" && ls -lh)
```

You should see two `.tar.gz` files, about 48 MB and 14 MB. If either is a few hundred bytes, the login failed: open it with `cat` to see the error page.

### 1. A folder of images

You drop JPEGs into a folder, the agent finds the objects in each one, draws a box around each, and writes the annotated image to a second folder. One agent, one model, the CPU:

```text
~/minifi-od/in/*.jpg
   -> GetFile           picks up each new image
   -> DetectObject      runs YOLOv8s (through TractModelService), writes the boxes to an attribute
   -> DrawBoundingBox   draws those boxes onto the image
   -> PutFile           ~/minifi-od/out/<same file name>.jpg

anything that fails  -> PutFile ~/minifi-od/failed/
```

Unpack the agent, then copy every library from the extra extensions file into the agent's `extensions/` folder. Use `cp -P` so the symbolic links stay links.

```bash
export REPO=$PWD
export DEMO=$HOME/minifi-od
mkdir -p $DEMO/minifi $DEMO/models $DEMO/in $DEMO/out $DEMO/failed
cd $DEMO
tar -xzf $EFM_BINARIES/$BASE -C minifi --strip-components=1
mkdir -p /tmp/minifi-extra
tar -xzf $EFM_BINARIES/$EXTRA -C /tmp/minifi-extra
find /tmp/minifi-extra -name '*.so*' \( -type f -o -type l \) -exec cp -Pf {} minifi/extensions/ \;
rm -rf /tmp/minifi-extra
ls minifi/extensions | grep -i tensor
```

The last command must print `libminifi_tensor.so`. If it prints nothing, the copy didn't work and DetectObject won't exist. There's nothing to set for Edge Flow Manager: the agent ships with C2 off.

Build the model. DetectObject needs an ONNX model with two outputs, one for the scores and one for the boxes, and the boxes have to be scaled to between 0 and 1. A standard YOLOv8 export has a single output with the boxes in pixels, so you export YOLOv8s and then run `models/split_yolo_outputs.py` to split that output in two ([Build the models](#build-the-models) has the details).

```bash
python3 -m venv $DEMO/venv
$DEMO/venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
$DEMO/venv/bin/pip install "ultralytics>=8.3,<8.4" onnx onnxslim onnxruntime
cd $DEMO/models
$DEMO/venv/bin/yolo export model=yolov8s.pt format=onnx imgsz=640 opset=17 simplify=True
$DEMO/venv/bin/python $REPO/models/split_yolo_outputs.py yolov8s.onnx yolov8s-split-norm.onnx --normalize 640
```

The CPU index on the first `pip install` keeps it from pulling about 3 GB of GPU libraries you don't need. `yolo export` downloads `yolov8s.pt` by itself. The last command prints this line, and the agent only ever uses that file:

```text
yolov8s-split-norm.onnx: scores [1,8400,80], boxes [1,8400,4] /640.0
```

Lay the flow over the agent. `conf/basic/config.yml` is the whole flow, written by `python3 flow/build_flow.py --basic`; the `sed` replaces its `@DEMO@` token with your folder.

```bash
cd $REPO
sed "s|@DEMO@|$DEMO|g" conf/basic/config.yml > $DEMO/minifi/conf/config.yml
grep -n -E "Directory|Model File Path" $DEMO/minifi/conf/config.yml
```

The `grep` shows four paths, all starting with your home folder, and none should still say `@DEMO@`. In this flow, GetFile takes every `.jpg` in `in/` that is at least 2 seconds old and removes it from `in/`. DetectObject letterboxes each image to 640×640, runs the model, keeps what scores 0.35 or higher and writes a list of `{class_id, confidence, x_min, y_min, x_max, y_max}` to the `detections` attribute, with coordinates from 0 to 1 and COCO class ids. DrawBoundingBox draws a green box for each, with no names. The processors after GetFile on the main path run at a scheduling period of 0 sec, because at the 1 sec default each processor takes one image per second however fast the model is.

Start the agent. It prints about ten lines that name its folders and stays in the foreground of this terminal; everything after that goes to a log file.

```bash
cd $DEMO/minifi
./bin/minifi.sh run
```

Open a second terminal, and set `DEMO` again there.

```bash
export DEMO=$HOME/minifi-od
grep -E "Enabling|\[warning\]|\[error\]" $DEMO/minifi/logs/minifi-app.log
```

You should see `Enabling 1 controller services` and `Enabling yolo`, and no `[warning]` or `[error]` line. `Enabling yolo` is logged even when the model fails to load, so a warning or an error after it is what tells you it didn't. The `ultralytics` package you installed ships two test photos, `bus.jpg` and `zidane.jpg`. Use those first.

```bash
cp $DEMO/venv/lib/python3*/site-packages/ultralytics/assets/*.jpg $DEMO/in/
sleep 10
ls -l $DEMO/in $DEMO/out $DEMO/failed
```

`in/` should be empty, `out/` should hold `bus.jpg` and `zidane.jpg`, and `failed/` should be empty. Open the two images in `out/`: `bus.jpg` has about 5 green boxes, on the bus and the four people, and `zidane.jpg` has about 3, on the two men and one tie. To run your own images, copy `.jpg` files into `$DEMO/in/`. The name has to end in lower-case `.jpg`, and each image lands in `out/` three or four seconds later. Stop the agent with Ctrl-C in its terminal; [Stop, run again and clean up](#stop-run-again-and-clean-up) has the rest, and [Troubleshooting](#troubleshooting) has the log lines.

### 2. The video flow

Same box, same download. Everything below runs from the clone (`cd` back into it if you did the folder of images first):

```bash
bash models/make-models.sh                 # the three model files, into models/build/
bash scripts/stage.sh x86_64               # base + extra extensions, one minifi.tar.gz
bash scripts/install.sh ~/efm-binaries/staging/binaries/cpp/linux/2.26.09/minifi.tar.gz ~/minifi-cpp-2.26.09
MODELS_DIR=$PWD/models/build bash scripts/run-agent.sh conf ~/minifi-cpp-2.26.09     # foreground, C2 off
```

The agent stays in the foreground of that shell. From a second shell, `cd` into the clone first, hand the agent the sample clip and check the result:

```bash
cd MiNiFi-C-Object-Detection               # wherever you cloned it
cp sample/dashcam-street-30s.mp4 /tmp/minifi-detect/clips/
bash scripts/check-run.sh                  # NOT YET while it works, PASS in about a minute
```

```text
annotated 30  json 30  failures 0
boxes   car 68, person 4, truck 3, traffic light 1, bus 1
scene   highway 26, residential_neighborhood 2, industrial_area 2
PASS
```

The annotated frames are in `/tmp/minifi-detect/out/` and the JSON records in `/tmp/minifi-detect/meta/`. To run your own footage, drop any `.mp4` of your own into `/tmp/minifi-detect/clips/` instead of the sample. The flow blacks out the sample clip's burned-in telemetry (`Mask HUD pdr`), so for clean footage regenerate the flow with `python3 flow/build_flow.py --mask none` and start the agent again ([ExtractVideoFrames](#extractvideoframes) has the options; the script needs PyYAML, see [Run 3](#run-3-the-flow-from-edge-flow-manager)).

## What the release adds

All four components are Technical Preview and come in the `minifi_tensor` extension (bundle `org.apache.nifi.minifi.rust`, artifact `minifi_tensor` 0.1.0 in the EFM palette).

| Component | Kind | What it does |
|---|---|---|
| `TractModelService` | Controller service | Loads an ONNX or NNEF model once and runs it on the CPU with the sonos/tract runtime |
| `DetectObject` | Processor | Object detection on an image FlowFile; writes the boxes to an attribute, plus `object.count` |
| `DrawBoundingBox` | Processor | Draws the boxes from an attribute back onto the image |
| `ClassifyImage` | Processor | Top-K labels and confidences from any image classification model |

The release text says `DrawBoundingBoxes`. The type in the agent manifest and the EFM palette is `DrawBoundingBox`, singular.

## How it works

```mermaid
flowchart TB
    S["MacBook, or any box with python3<br/>source/serve-clips.sh · http.server :8787"]
    F["scripts/fetch-clips.sh<br/>whole clip, atomic rename"]

    subgraph agent["MiNiFi C++ 2.26.09 agent on the edge box"]
        L["ListFile<br/>clips/"]
        E["ExtractVideoFrames<br/>Python processor, in this repo"]
        C["ClassifyImage<br/>scene, top 3"]
        D["DetectObject<br/>boxes"]
        B["DrawBoundingBox"]
        J["AttributesToJSON"]
        P[("TractModelService places<br/>Places365 ResNet18")]
        Y[("TractModelService yolo<br/>YOLOv8s")]
    end

    O[/"out/<br/>annotated JPEGs"/]
    M[/"meta/<br/>one JSON per frame"/]

    S -- "HTTP" --> F --> L --> E
    E -- "one JPEG per sampled frame" --> C --> D
    D --> B --> O
    D --> J --> M
    P -.- C
    Y -.- D
```

Everything the agent reads and writes is under one work folder, `/tmp/minifi-detect/` unless `WORK_DIR` says otherwise:

| Folder | What lands there |
|---|---|
| `clips/` | the `.mp4` clips ListFile watches |
| `out/` | one annotated JPEG per sampled frame |
| `meta/` | one JSON record per frame with the clip, the frame, its time, the scene's top 3 and the boxes |
| `fail/<stage>/` | whatever a stage could not process, one PutFile sink per stage |

Nothing in the flow listens on a port.

[NanoStream](https://github.com/steven-matison/NanoStream) is the optional show on top. On a Jetson with a Hailo-8, it streams the same clips at full speed with the Hailo's boxes, hands the agent one frame every 4 s of picture through the v3 flow, and draws the agent's results along the bottom of the picture as a bar that follows the playhead.

<div align="center">
<img src="docs/images/nano-stream-bar.jpg" alt="A NanoStream frame: the dashcam picture with the health panel top left and the MiNiFi bar along the bottom, showing 83 images scored, 1 person, 4 cars, 1 truck and the scene highway at 48 percent" width="860">
<br><sub>NanoStream with the MiNiFi bar, showing the agent's result for the second on screen.</sub>
</div>

## What's in the repo

| Path | What it is |
|---|---|
| `sample/` | one 30 s dashcam clip, 1280×720 H.264, the burned-in overlay of a Corvette Performance Data Recorder included |
| `source/serve-clips.sh` | the MacBook video source: serves a folder of clips over HTTP on :8787 |
| `scripts/fetch-clips.sh` | pulls the source's clips into the agent's ListFile folder, whole and atomically |
| `scripts/stage.sh` | base tarball + extra extensions → one `minifi.tar.gz` in EFM's deployer layout; `--with-models` bakes in the processor and the models |
| `scripts/install.sh`, `scripts/run-agent.sh` | the bench install and run, C2 off |
| `scripts/check-run.sh` | the pass check: annotated = JSON, nothing in `fail/`, with box and scene counts |
| `scripts/efm-generate-command.sh` | asks EFM for a deployer command for a new agent |
| `models/make-models.sh` | builds the three model files: the split YOLOv8s, the Places365 ResNet18 and its labels |
| `conf/config.yml` | the flow, generated by `flow/build_flow.py` |
| `conf/basic/config.yml` | the folder-of-images flow, generated by `flow/build_flow.py --basic`; `@DEMO@` stands for your demo folder |
| `conf/ExtractVideoFrames.py`, `conf/requirements.txt` | the video-to-frames Python processor and its pinned dependencies |
| `conf/90-c2-off.properties`, `conf/frames.sh` | the bench's explicit C2-off drop-in; flow v1's ffmpeg leg |
| `flow/efm_flow.py`, `flow/requirements.txt` | the same flow as an EFM class flow, through the Designer API: pin, build, set, validate, publish, export; the one package (PyYAML) the scripts in `flow/` need |
| `k8s/` | the image, the bench Deployment and the EFM-enrolled Deployment |
| `tools/places_parity.py` | checks Tract's ClassifyImage answers against onnxruntime |
| `tests/` | ExtractVideoFrames run outside the agent on the sample clip, against fakes of the native session: Run 1's 30 frames, the attributes, the HUD mask, the window and width, the spooled and failure paths |
| `.github/workflows/ci.yml`, `ruff.toml` | shellcheck, `bash -n` and ruff on every push, the processor's tests, both flow versions built, `conf/config.yml` and `conf/basic/config.yml` compared with what the builder writes, the sample probed; the lint rules |

## Get the bits

The agent comes from Cloudera's archive and needs your CEM archive username and password (not your support portal login): `archive.cloudera.com/p/cem-agents/2.26.09/`, build `b42`. Two tarballs per architecture go into `~/efm-binaries/` (or `$EFM_BINARIES`), and nothing creates that folder but the download. The [Quick start](#set-up-once) has the x86_64 commands: `mkdir -p $EFM_BINARIES`, then a `curl -fL -u "$CEM_USER:$CEM_PASS" -O` for each file under `https://archive.cloudera.com/p/cem-agents/2.26.09/ubuntu24/apt/tars/nifi-minifi-cpp/`, about 48 MB for the base and 14 MB for the extra extensions. A tarball of a few hundred bytes is an error page from a failed login.

| Arch | Base | Extra extensions |
|---|---|---|
| x86_64 | `nifi-minifi-cpp-2.26.09-b42-bin-linux.tar.gz` | `nifi-minifi-cpp-2.26.09-b42-extra-extensions-linux.tar.gz` |
| aarch64 | `nifi-minifi-cpp-2.26.09-b42-bin-linux-arm64.tar.gz` | `nifi-minifi-cpp-2.26.09-b42-extra-extensions-linux-arm64.tar.gz` |

The download page lists ARM64 only as an RPM. The arm64 tarball is there anyway, at `https://archive.cloudera.com/p/cem-agents/2.26.09/redhat8arm64/yum/tars/nifi-minifi-cpp/nifi-minifi-cpp-2.26.09-b42-bin-linux-arm64.tar.gz` (about 54.8 MB), and `libminifi_tensor.so` ships in it. Download it into `$EFM_BINARIES` with the same `curl` as above. The arm64 download is not part of the tested quick start: `stage.sh aarch64` also wants the arm64 extra-extensions file from the table, which carries the `minifi_native.so` link the Python processor needs. The extra-python-components zip isn't needed.

```bash
bash scripts/stage.sh x86_64                 # or aarch64 for a Jetson
ls ~/efm-binaries/staging/binaries/cpp/linux/2.26.09/
```

`stage.sh` merges every `.so` from the extra-extensions tarball into the base tree and checks that `libminifi_tensor.so` is there. On aarch64 it's already in the base tarball; on x86_64 it's only in the extra one.

## Build the models

The models are built, not shipped: YOLOv8 is AGPL-3.0 (ultralytics) and the Places365 weights come from MIT CSAIL. One script makes all three, into `models/build/`:

```bash
bash models/make-models.sh        # python 3.10 to 3.12; makes models/.venv on first run
```

It stops at once with a message if `python3` isn't 3.10 to 3.12. Plan on about 3 GB of disk for the venv and about 15 minutes the first time, and the network it needs is in [Quick start](#quick-start). The script installs the CPU-only torch build into `models/.venv` for you. If you set `PYTHON=/path/to/python`, it installs nothing and skips that CPU-only index, so install torch from it yourself before `pip install -r models/requirements.txt`, or pip pulls about 3 GB of CUDA wheels on Linux:

```bash
/path/to/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
/path/to/python -m pip install -r models/requirements.txt
PYTHON=/path/to/python bash models/make-models.sh
```

The script checks the sha256 of each checkpoint it downloads and stops on a mismatch. Both are pickles, and the CSAIL server has no HTTPS. The YOLO export isn't reproducible byte for byte, so `yolov8s-split-norm.onnx` has a different hash on every build. The test of a build is boxes on the frames, and a log with no `[warning]` or `[error]` line after `Enabling yolo`: that line is logged even when the model fails to load.

**DetectObject needs the YOLO output split.** It reads scores and boxes from two different output tensors (`Box output index` must differ from `Score output index`), with the boxes normalised to the model input. A YOLOv8 export has one output, `output0 [1,84,8400]`, in input pixels. `split_yolo_outputs.py` appends a Transpose and two Slices, giving `scores [1,8400,80]` (output 0) and `boxes [1,8400,4]` divided by 640 (output 1). Leave out `--normalize` and most boxes come back clamped to `1.0`.

**ClassifyImage gets a scene model.** Places365 names places (`highway`, `street`, `parking_garage_indoor`), which is what a dashcam frame needs. An ImageNet model names objects, and it called a street frame a water tower. `export_places365.py` pins the batch to 1 and writes a clean 365-line labels file.

| DetectObject | | ClassifyImage | |
|---|---|---|---|
| Target width / height | 640 / 640 | Target width / height | 224 / 224 |
| Resize mode / pad | Letterbox / 0.447 (114/255) | Resize mode / filter | Stretch / Bilinear |
| Color, shape | RGB, CHW | Color, shape | RGB, CHW |
| Mean / Std / divisor | 0.0 / 255.0 / 1.0 | Mean | 0.485,0.456,0.406 |
| Score / Box output index | 0 / 1 | Standard Deviation | 0.229,0.224,0.225 |
| Box format | Cxcywh | Pixel divisor | 255.0 |
| Score activation | **None** (the export applies the sigmoid) | Score activation | **Softmax** (the export gives logits) |
| Confidence / IoU | 0.35 / 0.45 | Top K | 3 |
| Output attribute name | `detections` | Output attribute name | **`scene`** |

Set ClassifyImage's `Output attribute name`. Left empty, it replaces the JPEG with its JSON and DetectObject gets no image.

## The video source on a MacBook

The source is any folder of `.mp4` clips served over plain HTTP. On the MacBook:

```bash
git clone https://github.com/cldr-steven-matison/MiNiFi-C-Object-Detection.git
cd MiNiFi-C-Object-Detection
bash source/serve-clips.sh                       # serves sample/ on :8787
bash source/serve-clips.sh "/Volumes/DASHCAM/clips" 8787   # or your own footage
```

It prints the URL to use from the edge box, and macOS asks once to allow incoming connections for python3. Check it from the edge box with `curl -s http://<mac-ip>:8787/ | grep mp4`. Python's `http.server` serves no byte ranges, so nothing reads a clip off it in place: `fetch-clips.sh` downloads each clip whole into a hidden `.part` file and renames it when it's complete, so ListFile never lists half a clip. A download that fails part-way is dropped, not renamed.

```bash
bash scripts/fetch-clips.sh http://<mac-ip>:8787/            # every clip the source has, once
bash scripts/fetch-clips.sh http://<mac-ip>:8787/ --watch    # and keep polling for new ones
```

`--watch` polls every 30 s and keeps polling while the MacBook is asleep or off the network. No MacBook? Copy `sample/*.mp4` straight into `/tmp/minifi-detect/clips/` on the agent's box.

## Run 1: a bench agent, C2 off

Any Ubuntu 24.04 box (x86_64 or aarch64) with `python3`, `python3-venv` and `libpython3.12t64`:

```bash
sudo apt-get install -y python3 python3-venv curl libpython3.12t64
bash scripts/install.sh ~/efm-binaries/staging/binaries/cpp/linux/2.26.09/minifi.tar.gz ~/minifi-cpp-2.26.09
MODELS_DIR=$PWD/models/build bash scripts/run-agent.sh conf ~/minifi-cpp-2.26.09
```

`run-agent.sh` copies the models into `MINIFI_HOME/models`, fills in the flow's `@MINIFI_HOME@` and `@WORK_DIR@` tokens, lays the C2-off drop-in (into `conf/minifi.properties.d/`) and the Python processor over the agent, and runs it in the foreground. On first start the agent builds its own venv and pip-installs `opencv-python-headless` and `numpy` from `requirements.txt` (about 20 s). Then, from a second shell:

```bash
grep -E "Enabling|\[warning\]|\[error\]" ~/minifi-cpp-2.26.09/logs/minifi-app.log   # Enabling places, Enabling yolo, and no [warning] or [error]
bash scripts/fetch-clips.sh http://<mac-ip>:8787/
bash scripts/check-run.sh
```

At the default 1 frame per second, the 30 s sample is about 30 frames. The check passes when there are as many annotated images as JSON records and nothing in `fail/`:

```text
annotated 30  json 30  failures 0
boxes   car 68, person 4, truck 3, traffic light 1, bus 1
scene   highway 26, residential_neighborhood 2, industrial_area 2
PASS
```

`Enabling places` and `Enabling yolo` are logged even when a model fails to load, so the check is that no `[warning]` or `[error]` line about a model follows them. Stop the agent with Ctrl-C in its shell ([Stop, run again and clean up](#stop-run-again-and-clean-up)). To run against another work folder, set `WORK_DIR` for both `run-agent.sh` and `check-run.sh`.

**C2 is off.** The 2.26.09 agent ships with C2 off, and the only property files it reads besides `minifi.properties` are the drop-ins in `conf/minifi.properties.d/`. `conf/90-c2-off.properties` (`nifi.c2.enable=false`) is laid in there as an explicit setting, so the bench never tries to reach a C2 server. An EFM-managed agent, [Run 3](#run-3-the-flow-from-edge-flow-manager), doesn't use it.

## Run 2: the same bench in a Kubernetes pod

The image is built to match an Ubuntu 24.04 edge box: python3.12, a uid 1000 user, and a Deployment held to 6 CPU and 3Gi like an 8 GB Orin Nano. I don't use the vendor image, which is x86_64 only and carries no extra extensions.

```bash
bash k8s/build.sh       # minifi-detect:2.26.09-b42, into minikube (MINIKUBE_PROFILE) or docker
bash k8s/apply.sh       # namespace minifi-detect, ConfigMap from conf/, Deployment minifi-detect-bench
P=$(kubectl -n minifi-detect get pod -l app=minifi-detect-bench -o name)
kubectl -n minifi-detect exec $P -- grep -E "Enabling|\[warning\]|\[error\]" /home/minifi/minifi-cpp-2.26.09/logs/minifi-app.log
kubectl -n minifi-detect cp sample/dashcam-street-30s.mp4 ${P#pod/}:/tmp/minifi-detect/clips/
kubectl -n minifi-detect exec $P -- sh -c 'ls /tmp/minifi-detect/out | wc -l; ls /tmp/minifi-detect/meta | wc -l; find /tmp/minifi-detect/fail -type f | wc -l'
```

The agent logs to `logs/minifi-app.log`, not stdout, so the Deployment mounts `logs/` on an emptyDir that survives a crash. To see a start-up abort, copy the pod with `kubectl debug <pod> --copy-to=minifi-dbg --container=minifi -- sleep 900` and run `run-agent.sh` by hand.

## Run 3: the flow from Edge Flow Manager

EFM 2.3.1 serves a 2.26.09 agent with no upgrade and no restart. Set these once:

```bash
export EFM_API=http://<efm-host>:10090/efm/api
export EFM_CLASS=MiNiFiCppDetect
```

**Create the class and serve the build.** `flow/build_flow.py` and `flow/efm_flow.py` need PyYAML: `pip install -r flow/requirements.txt` in a venv, or `sudo apt-get install -y python3-yaml`. Create the class with `POST $EFM_API/agent-classes` (or in the EFM UI):

```bash
curl -s -X POST $EFM_API/agent-classes -H 'Content-Type: application/json' -d "{\"name\": \"$EFM_CLASS\"}"
```

Then stage the `--with-models` build and copy it where EFM's agent deployer serves from. On Kubernetes:

```bash
bash scripts/stage.sh x86_64 --with-models
E=$(kubectl get pod -n <efm-ns> -l app=efm -o jsonpath='{.items[0].metadata.name}')
(cd ~/efm-binaries/staging && tar -cf - binaries/cpp/linux/2.26.09/minifi.tar.gz \
  | kubectl exec -i $E -n <efm-ns> -- tar -xf - -C /opt/efm/efm-2.3.1.0-2/agent-deployer/)
curl -s $EFM_API/agent-deployer/parameters/$EFM_CLASS        # lists cpp 2.26.09
```

**Get the deployer command from EFM.** Never write it by hand: ask for a new one, and EFM mints the agent identifier. One command enrolls one agent.

```bash
BASE_URL=http://efm.<efm-ns>.svc:10090/efm/api bash scripts/efm-generate-command.sh linux minifi > deployer-command.json
bash k8s/efm-enroll.sh deployer-command.json     # ConfigMap minifi-detect-deployer + Deployment minifi-detect-efm
```

Set `EFM_HEALTH` in `k8s/efm.yaml` to your EFM's actuator URL first. It ships as `http://efm.cld-streaming.svc:10090/efm/actuator/health`, the address of my EFM, so change the namespace and host to where yours runs, as the pod sees it. The pod waits for it, runs the deployer in `/home/minifi/minifi-cpp-efm`, and tails the agent log. The Deployment sets `MINIFI_HOME` to the deployer's install folder: the image's own `MINIFI_HOME` points at the bench install, and without the override the deployed binary runs the bench tree with C2 off and never reaches EFM.

**Build, validate and publish the class flow** from the same `conf/config.yml` the bench runs, so bench and class are one flow:

```bash
python3 flow/efm_flow.py pin           # pin the Designer palette to the agent's manifest
python3 flow/efm_flow.py build         # controller services, processors, connections
python3 flow/efm_flow.py validate
python3 flow/efm_flow.py publish "first publish"
python3 flow/efm_flow.py export        # flow/MiNiFiCppDetect-flow-export.json
```

<div align="center">
<img src="docs/images/efm-designer.png" alt="The class flow on the EFM Flow Designer canvas: list-clips, extract-frames, classify and detect down the spine, the drawing leg to the left, the JSON leg to the right, and a PutFile failure sink beside every stage" width="860">
<br><sub>The class flow in the EFM Flow Designer, as <code>efm_flow.py build</code> lays it out. Open the image for the processor names.</sub>
</div>

- EFM validates relationships that `config.yml` tolerates. In 2.26.09, UpdateAttribute has a `failure` relationship and AttributesToJSON has none, and the flow wires exactly that.
- To change a property, edit the processor in place: `python3 flow/efm_flow.py set extract-frames "Frames Per Second=0.25"`, then `publish`. Clearing the draft and rebuilding gives ListFile a new id, which resets its state, and the next publish reprocesses every clip in the folder.
- The agent log shows `Enabling places` and `Enabling yolo`: two TractModelService instances in one agent.

## Run 4: a Jetson Orin Nano

The Orin Nano 8 GB (6 Arm cores, Ubuntu 24.04, python3.12) runs the aarch64 build with the same published flow. Tract runs on the CPU; nothing in this flow uses the GPU.

1. `bash scripts/stage.sh aarch64 --with-models` and serve it from EFM's `linuxaarch64/2.26.09` folder, the same way. `agent-deployer/parameters/$EFM_CLASS` then lists `linuxaarch64`.
2. On the Jetson, check `libpython3.12t64` and `python3.12-venv` are installed and `curl $EFM_API/../actuator/health` answers 200.
3. EFM 2.3.1's C++ deployer ignores `serviceName`, hardcodes `minifi`, and stops if `/usr/local/lib/systemd/system/minifi.service` exists. Move an old unit aside first.
4. `bash scripts/efm-generate-command.sh linuxaarch64 $USER > deployer-command.json`, and run its command as that user in `~/minifi-cpp-efm`, so the install home matches the published flow's `--home`. If your user isn't `minifi`, build the class flow with `python3 flow/efm_flow.py build --home /home/$USER/minifi-cpp-efm/nifi-minifi-cpp-2.26.09`.
5. On its own, point `fetch-clips.sh` at the MacBook and watch `logs/minifi-app.log` and `check-run.sh`.
6. Under [NanoStream](#nanostream) the class runs v3 instead, and no clip reaches the agent: `python3 flow/efm_flow.py clear`, then `build --spec conf/config-v3.yml --home /home/$USER/minifi-cpp-efm/nifi-minifi-cpp-2.26.09 --work /dev/shm/minifi-detect`, `validate` and `publish`. NanoStream's sampler sets the rate, one frame every 4 s of picture, so there is no Frames Per Second to match.

Run as a non-root user, the deployer starts the agent as a plain background process with no systemd unit, so `minifi.sh start` and `minifi.sh stop` answer "not installed as a service". It doesn't come back after a reboot. Start it detached from the install folder, and stop it with SIGTERM:

```bash
cd ~/minifi-cpp-efm/nifi-minifi-cpp-2.26.09
setsid nohup ./bin/minifi.sh run > /dev/null 2>&1 < /dev/null &
kill -TERM "$(pgrep -x minifi)"          # finishes the processor run in progress, then exits
```

A stopped agent keeps the FlowFiles still queued in its repositories and works them off first on its next start, including frames from clips you may no longer care about. On the v2 flow that backlog delays the next clip's scores, so drain it before a run (leave the agent running until `meta/` stops growing) or start from empty repositories. Under NanoStream's v3 it is at most a few frames: the sampler keeps no more than 6 waiting.

## Stop, run again and clean up

- **Stop** the agent with Ctrl-C in the terminal it runs in. Under EFM on a Jetson, it's the SIGTERM in [Run 4](#run-4-a-jetson-orin-nano).
- **Start it again** the way you started it: `cd ~/minifi-od/minifi && ./bin/minifi.sh run` for the folder of images, or the same `run-agent.sh` line for the video flow, which is safe to repeat: it lays the flow, the models and the drop-in over the agent again.
- **A stopped agent keeps the FlowFiles still queued** in its repositories and works them off first on its next start, frames from earlier clips included.
- **The folder of images** takes each image out of `in/` as it processes it. To run the same images again, copy them in again.
- **The video flow's work folder, `/tmp/minifi-detect/`,** is cleared when the box reboots. After a reboot `run-agent.sh` makes the folders again, and the clips are gone, so copy them in again.
- **To run a clip again,** copy it into `clips/` under a new name (`cp sample/dashcam-street-30s.mp4 /tmp/minifi-detect/clips/second.mp4`); its frames are named `<clip>__<sample>.jpg`, so they sit beside the first run's. To start from a clean work folder, stop the agent, `rm -rf /tmp/minifi-detect`, and start it again.
- **To clean up,** `rm -rf ~/minifi-od` removes everything the folder-of-images quick start made. For the video flow, `rm -rf ~/minifi-cpp-2.26.09 /tmp/minifi-detect models/.venv models/build`. The downloaded tarballs stay in `~/efm-binaries/` until you delete them.

## Troubleshooting

The agent logs to `logs/minifi-app.log` under its install folder (`~/minifi-od/minifi` or `~/minifi-cpp-2.26.09`), not to the terminal. Start with `grep -E "Enabling|\[warning\]|\[error\]"` on it.

| What you see | Why | Fix |
|---|---|---|
| `Failed to find libpython path` in the log, and the agent exits | the shared Python library is missing | `sudo apt-get install -y libpython3.12t64` |
| `ls <agent folder>/extensions` has no `libminifi_tensor.so` | the extra extensions weren't copied in | redo the copy (quick start 1) or `stage.sh` (quick start 2). Both tarballs must be the full download, not an error page |
| `No Processor defined for DetectObject` in the log, and the agent exits | the same: no tensor extension | the same fix |
| `Could not enable yolo` in the log, after an `[error]` line that names the model file | the model isn't built, or `Model File Path` is wrong | check that `yolov8s-split-norm.onnx` exists where the flow says (`~/minifi-od/models/`, or `~/minifi-cpp-2.26.09/models/`), and for the folder of images redo the `sed` |
| `Enabling yolo` and then a `[warning]` or `[error]` line | the model failed to load: `Enabling yolo` is logged either way | read the line after it, then see the row above |
| images stay in `in/` | the name doesn't end in lower-case `.jpg` (`.JPG` and `.jpeg` are skipped), the file is younger than 2 seconds, or the agent isn't running | rename it to `.jpg`, wait, check the agent's terminal |
| images land in `failed/`, or files in `fail/<stage>/` | DetectObject or DrawBoundingBox rejected them | `grep -F "[warning]" logs/minifi-app.log` gives the reason, for example `The image format could not be determined` for a file that isn't an image |
| boxes all squeezed to one edge or corner, or clamped to `1.0` | the model was split without `--normalize 640` | redo the last command of the model build, then start the agent again |

## What I measured

The same frames through the x86_64 pod and the Jetson:

| | x86_64 pod, 6 CPU / 3Gi | Orin Nano 8 GB, CPU only |
|---|---|---|
| classify + detect + draw + both PutFiles, per frame | 0.458 s, about 2.2 frames/s | 1.87 s, about 0.53 frames/s |
| agent memory, both models loaded | about 1.0 GiB peak | about 376 MiB RSS |
| `scene` top-1 against the other box | | 59 of 62 frames agree; the 3 misses are near-ties under 0.01 apart |

Each box difference between the two is one low-confidence box in or out at the threshold, because aarch64 and x86_64 Tract don't round the same way. Against onnxruntime, Tract's ClassifyImage agreed on 61 of 62 frames (`tools/places_parity.py`). Tract's bilinear resize is antialiased, the PIL/torchvision path the model was trained on; a reference built with OpenCV's `INTER_LINEAR` agrees far less often.

One frame's JSON, the street frame at the top of this page:

```json
"scene": [
  {"class_id": 175, "confidence": 0.478, "class_name": "highway"},
  {"class_id": 283, "confidence": 0.102, "class_name": "residential_neighborhood"},
  {"class_id": 192, "confidence": 0.082, "class_name": "industrial_area"}
],
"object.count": "6"
```

`detections` is `[{class_id, confidence, x_min, y_min, x_max, y_max}]`, coordinates in [0,1] of the original image, with COCO class ids and no names ([the whole record](docs/images/jetson-street.json)).

## ExtractVideoFrames

The piece the release doesn't ship. DetectObject and ClassifyImage take images, so the agent needs something that turns a clip into JPEG FlowFiles. It's a MiNiFi C++ Python processor in the native `minifi_native` style (`describe` / `onInitialize` / `onTrigger`), because one clip becomes many FlowFiles and a `FlowFileTransform` returns only one. It opens the clip in place from ListFile's `absolute.path` and `filename`, so a 400 MB clip never passes through the content repository.

| Property | Default in the flow | |
|---|---|---|
| Frames Per Second | 1 | step = round(source fps / fps) |
| Max Width | 1280 | scaled down, aspect kept |
| JPEG Quality | 85 | |
| Start Seconds / Max Seconds | 0 / 0 | 0 reads the whole clip |
| Mask HUD | `pdr` | blacks out the sample clip's burned-in speed, gear ring and G/RPM band; `none` for clean footage |

Each frame carries `filename=<clip>__<sample>.jpg`, `video.clip`, `video.frame`, `video.sample`, `video.t_s`, `video.src_fps`, `video.width` and `video.height`. A clip's frames leave together when the clip is done, one session per clip, and downstream they aren't taken in sample order. Anything that needs in-order results sorts by `video.frame`.

`flow/build_flow.py --version v1` builds the no-code variant instead: `ExecuteProcess` runs `conf/frames.sh` (ffmpeg at a fixed fps) on a timer and `GetFile` picks up the frames. It's the quickest way to prove the detection components before any Python.

`flow/build_flow.py --version v3` builds the flow NanoStream runs: `GetFile` takes single frames from `<work>/frames/` and deletes them, and `UpdateAttribute` reads `video.clip`, `video.t_s` and `video.frame` back out of the name, `<clip>~<t_s>~<frame>.jpg`. No clip reaches the agent and there is no ExtractVideoFrames: NanoStream's sampler decodes the clip it is streaming, 20 s ahead of the picture, masks the dashcam readout and writes one JPEG every 4 s. Build it with `--work /dev/shm/minifi-detect` so the frames, JSONs and annotated JPEGs stay in RAM. The separator is `~` because 2.26.09's YAML loader rejects an expression holding `'@'` ("Invalid conversion for field") and the attribute comes out empty.

Regenerate the flow after changing a default. The script needs PyYAML (`pip install -r flow/requirements.txt` in a venv, or `sudo apt-get install -y python3-yaml`), and it rewrites `conf/config.yml`; run it with no flags to get the default back.

```bash
python3 flow/build_flow.py --fps 2 --max-seconds 60 --mask none
```

For your own clip, `--mask none` is the option that turns the sample's HUD mask off. `python3 flow/build_flow.py --basic` writes `conf/basic/config.yml`, the folder-of-images flow, and nothing else.

## Traps

- **The 1 sec default schedule caps the flow at 1 frame/s.** A MiNiFi C++ processor at 1 sec takes one FlowFile per trigger. Everything from `classify` to the last PutFile runs at 0 sec.
- **The Python lib loader needs the shared libpython.** Ubuntu's `python3` package doesn't install `libpython3.12.so.1.0`; `libpython3.12t64` does. Without it the agent aborts with `Failed to find libpython path`.
- **A Python module that fails to import fails the whole flow load,** not just that processor. The processor's dependencies go in a `requirements.txt` beside it in `minifi-python/`.
- **In a native Python processor, `addAttribute` doesn't overwrite and `updateAttribute` does nothing for a new key.** Every new FlowFile already has a numeric `filename`, so setting one needs both calls.
- **Copy the extra extensions' symlinks as symlinks.** `minifi_native.so` in the extra package is a link, and without it Python processors don't load.
- **The black HUD mask skews the scene model.** A residential street with palms can read `home_theater`, because the black bands look like a letterboxed screen. On clean footage use `Mask HUD none`.
- **`renice -p <pid>` reaches one of the agent's 40-odd threads.** Beside other work on a small box, pin the agent instead: `taskset -a -p -c 4,5 <pid>`.

## NanoStream

[NanoStream](https://github.com/steven-matison/NanoStream) is the companion app, in its own repo. A Jetson Orin Nano with a Hailo-8 plays the same clips at 30 fps with the Hailo's boxes, a health panel and a top band of counters, encodes it with x264 and serves it as RTMP, a browser preview, or a stream on X. It hands the agent one frame every 4 s of picture, 20 s ahead of it, and draws the agent's JSON along the bottom of the picture in step with the playhead. It streams the clips off the source and never downloads one, so the agent runs the v3 flow, `conf/config-v3.yml`, and never sees a clip. The two meet at three folders on tmpfs under `/dev/shm/minifi-detect/`: NanoStream's sampler writes `frames/`, the agent writes `meta/` (`video.clip`, `video.t_s`, `detections`, `scene`) and `out/`, and NanoStream prunes the annotated JPEGs from its run. On an EFM class:

```bash
python3 flow/efm_flow.py clear
python3 flow/efm_flow.py build --spec conf/config-v3.yml --home <MINIFI_HOME on the agent> --work /dev/shm/minifi-detect
python3 flow/efm_flow.py validate
python3 flow/efm_flow.py publish "v3: frames from NanoStream's sampler"
```

The v2 clip flow and `ExtractVideoFrames` stay the default here, for the sample clip and the bench, and as the example of a MiNiFi C++ Python processor that turns one FlowFile into many. The setup and the run order are in NanoStream's README.

<div align="center">
<img src="docs/images/nano-stream-top-band.jpg" alt="A NanoStream frame: Hailo-8 boxes on a truck and cars at an intersection, the counter band across the top and the health panel top left" width="860">
<br><sub>NanoStream's own picture, with the Hailo-8's boxes, the counter band and the health panel.</sub>
</div>

## License

[Apache License 2.0](LICENSE). The model files are not in the repo: `models/make-models.sh` builds them, and each keeps its own license (YOLOv8 is AGPL-3.0, the Places365 ResNet18 weights are CSAIL's).
