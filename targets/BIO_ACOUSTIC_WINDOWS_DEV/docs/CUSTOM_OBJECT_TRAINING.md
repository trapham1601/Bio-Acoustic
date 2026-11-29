# Expanding everyday object recognition

The installed COCO detector already includes common classes such as people, vehicles, bottles, cups, chairs, refrigerators, and household appliances. The optional Windows YOLOE model has a separate finite prompt list. These are separate model capabilities: a sound file in the catalog does not add a detector class.

Candidate additions are listed in `configs/daily_object_training_candidates.json`. The first priority is mobility aids and obstacles: wheelchair, walking cane, stroller, shopping cart, traffic cone, fire extinguisher, trash bin, handrail, curb, and glass door. Home items follow after that. Add a class only when its name, examples, and expected audio behavior are defined.

## Training data

There is no labeled dataset for these new classes in this checkout, so no new checkpoint has been trained. An empty 99-class workspace is already prepared at `C:\Users\Administrator\Documents\BIO-ACOUSTIC-DATA\daily_objects_v1` (80 starting COCO classes plus 19 candidate additions). It contains no images or labels. The starting YOLO26n detection checkpoint is stored separately at `C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt`; its SHA256 is `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`. Both files are outside the app source tree. The prepare tool refuses to overwrite a non-empty workspace; to create another template, choose a fresh path:

```powershell
python tools\prepare_daily_object_dataset.py `
  --base C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt `
  --output C:\Users\Administrator\Documents\BIO-ACOUSTIC-DATA\daily_objects_v2
```

Each new workspace has the starting model's classes followed by the prioritized additions, plus empty train/validation folders. The prepare tool does not download or copy images. Collect and label images from varied rooms, sidewalks, distances, angles, lighting, and partial occlusion. Include hard negatives and scenes with several objects. If using public images, keep the source and license record with the dataset. Open Images has bounding boxes for 600 classes, but download only selected classes and verify the licenses for the actual images rather than pulling the entire collection: [Open Images Dataset](https://storage.googleapis.com/openimages/web/index.html).

Use the YOLO detection layout with `images/train`, `images/val`, `labels/train`, and `labels/val`. Every image must have a matching label text file; an intentional background image uses an empty file. Each nonempty row must be `class_id center_x center_y width height`, with normalized coordinates. Keep `class_names.json` unchanged; the data YAML defines its contiguous class IDs and validation split. The trainer's default minimum is 20 distinct training images and 30 labeled boxes, plus 5 distinct validation images and 10 boxes, for every class. It rejects exact duplicate image files across the two splits. Treat these as a low data floor, not evidence of accuracy; use substantially more varied scenes and evaluate on separate locations.

To preserve current behavior in a unified model, include labeled replay data for **all classes in the starting checkpoint**, as well as the new classes. A YAML that lists only the additions makes a new model that no longer predicts the old classes. The training script blocks that configuration unless `--allow-reduced-classes` is explicitly passed for research.

## Fine-tune on the Windows GPU

Use a detect-only pretrained checkpoint such as `yolo26n.pt`; the existing `yolo26m-seg.pt` is a segmentation model and is deliberately rejected by the detect trainer. Keep the pretrained checkpoint untouched. From the Windows target directory, after the checkpoint and labeled data are ready:

```powershell
python tools\train_custom_detector.py `
  --base C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt `
  --data C:\path\to\bioacoustic-dataset\data.yaml `
  --project C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING `
  --name daily_objects_v1 `
  --device 0
```

Artifacts go outside the source tree. The run creates a new `best.pt`, a raw-head `best.onnx` for CPU ONNX Runtime, the ordered `best.labels.json` sidecar, a dataset audit, and a manifest containing source hashes. Training output is marked `TRAINED_NOT_ACCEPTANCE_TESTED`; it is not installed into the default profile.

To try the output, make a separate copy of each profile. Point the Windows Python `detector.model` to `best.pt`; point Pi Python and a generic Rust ONNX profile to `best.onnx`, keeping `best.labels.json` beside it. Do not switch the pinned Rust P10 CUDA export profile to this model. The current shipped Pi Rust executable also needs a rebuild before it can read custom labels.

For the Pi Python detector or the generic Rust ONNX detector, set `detector.model` to the exported ONNX file and transfer the matching `.labels.json` next to it. The runtimes then use the sidecar class order instead of assuming 80 COCO classes. Keep the current model/config as rollback until accuracy, false positives, FPS, RAM, heat, and long-run behavior are measured on the intended hardware.

## Acceptance before activation

Evaluate each added class and the retained baseline classes on a held-out set from different scenes. Record per-class precision/recall, confusion pairs, missed small/thin objects, and false alarms per minute. Then measure 720p capture and detector load on Windows and the actual Pi 4. The Pi remains unverified until the real board and camera have run the same model. A detector or wall hypothesis must not be described as a certified clear path.
