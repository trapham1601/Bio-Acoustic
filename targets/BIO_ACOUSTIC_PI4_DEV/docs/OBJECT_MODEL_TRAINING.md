# Expanding the Pi 4 object detector

The included Pi Python detector still uses its existing 80-class COCO ONNX model. This transfer contains no newly trained checkpoint. The candidate manifest and safe fine-tuning workflow are maintained in the Windows target, where the RTX 3060 can train a detect-only model without touching the installed checkpoint.

The prepared workspace on the development PC contains the 80 starting classes plus 19 candidate everyday classes. It currently has no labeled images, so no training has taken place. Annotate both train and validation images, including replay examples for the original classes, before running fine-tuning. The trainer requires at least 20 distinct training images and 30 boxes, plus 5 distinct validation images and 10 boxes, per class. It also rejects exact image-file duplicates across splits. These are minimum data gates, not accuracy claims.

The full instructions are in `targets/BIO_ACOUSTIC_WINDOWS_DEV/docs/CUSTOM_OBJECT_TRAINING.md`. On the Windows development PC, from that target folder, fine-tune only after the dataset has met the coverage gates:

```powershell
.venv\Scripts\python.exe tools\train_custom_detector.py `
  --base C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING\base_models\yolo26n.pt `
  --data C:\Users\Administrator\Documents\BIO-ACOUSTIC-DATA\daily_objects_v1\data.yaml `
  --project C:\Users\Administrator\Documents\BIO-ACOUSTIC-TRAINING `
  --name daily_objects_v1 `
  --device 0
```

Training output is written outside the app tree. Do not point the Pi at the resulting model until the held-out accuracy review and real-board performance checks are complete.

For Pi Python deployment, copy the exported `best.onnx` and adjacent `best.labels.json` together into a new model directory in this target. Make a separate copy of `configs/raspberry_pi_4.json`, point `detector.model` to the new ONNX file, and run that config explicitly. The ONNX detector reads the ordered label sidecar. Keep the current model and config as rollback until accuracy, false alarms, frame rate, RAM, temperature, and long-session stability have been measured on the actual Pi 4.

The exported model will not automatically add object sounds. Map each accepted label to an available cue in `assets/real_sounds/` only when there is a suitable licensed recording; keep recorded cues distinct from sounds observed by a microphone. The optional microphone classifier is documented in `AUDIO_EVENT_DETECTION.md` and is not yet part of the Rust application.
