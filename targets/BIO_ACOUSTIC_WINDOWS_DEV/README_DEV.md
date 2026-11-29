# BIO ACOUSTIC Windows development target

This target runs locally on 64-bit Windows with Python 3.11. RTX 3060 was the
tested GPU for the original CUDA profile. START_WINDOWS.cmd now selects CUDA if a
small real torch operation succeeds; otherwise it selects experimental CPU mode.
First-time setup detects NVIDIA via nvidia-smi and installs the matching PyTorch
CUDA126 or CPU wheels, upgrades pip, and uses PyPI for shared dependencies.
Existing complete CUDA environments can run CPU inference without downloading
another torch wheel.

Use START_WINDOWS.cmd --device cpu to explicitly test CPU mode, or
START_WINDOWS.cmd --device cuda to require a working CUDA device. To choose CPU
wheels on a fresh installation even on an NVIDIA machine, run
`set BIO_ACOUSTIC_INSTALL_DEVICE=cpu` then SETUP_WINDOWS.cmd in CMD.
All three checkpoints, cached prompts, Vietnamese voice, SOFA and audio recordings
are retained. CPU mode disables CUDA streams, serializes model inference with a FIFO gate,
limits torch threads and caps sizes/rates based on physical RAM and Windows commit
headroom. Presets: ultralite, lite, balanced, performance. Override with
--device cpu --cpu-profile ultralite. These are unverified heuristics, not RAM
guarantees. All three models stay resident; serial execution reduces overlapping
working allocations, not model weights. Low commit headroom is reported and severe
OOM fails closed. CPU auto camera starts with DirectShow 640x480 YUY2 and tries
other resolutions when needed. Explicit camera arguments win. Strict benchmark
configuration, hazard logic and freshness limits remain unchanged. Slow inference
can cause stale or unavailable cues. CPU mode is NOT validated for navigation.
Do not use this prototype as a substitute for a cane or validated mobility aid.
Direct bioacoustic.live invocations without --device keep the strict config
contract for existing acceptance runs. No automatic switch after a model starts
is attempted, and AMD/Intel GPU acceleration is not included.

Run `.venv\Scripts\python.exe -m unittest discover -s tests -p test_hardware.py`
to check the device selection logic without a real GPU. Real Windows model,
camera, audio and latency tests are still required.

Use START_WINDOWS.cmd --list-audio-devices to inspect output devices and
START_WINDOWS.cmd --audio-device INDEX to select stereo headphones. The default
profile looks for CX31993, preferring WASAPI, and falls back to the Windows
default output. The default Camo camera profile requests 1280x720 at 30 FPS
with the MSMF backend and MJPG format. Camera and detector rates are measured
independently.

Object cues use recorded footsteps, engines, horns, fan air, wooden contact,
refrigerator compressor hum, and the sound of water moving in a plastic bottle.
audio.volume is the master level. audio.recording_gain controls object recordings.
At most three object sources play concurrently. YOLOE labels including fan and
shoe rack can trigger a cue on their first eligible semantic result. New YOLOE
labels for doorbell, electric kettle, vacuum cleaner and washing machine use
short CC0 field-recording excerpts and Vietnamese names.

Recognized objects with a local recording start a spatial auditory icon that
repeats with a class-specific quiet gap while the track remains active. The cue's
stereo position follows the track, fades when tracking expires, and is limited to
three simultaneous sources. TTS scheduling remains independent. These are recorded
class cues, not a live microphone recording of the detected object. Recording credits are in
assets/real_sounds/CATALOG_CREDITS.md. Verify class coverage with
.venv\Scripts\python.exe tools\check_object_audio_catalog.py --profile windows


The objects_and_alerts speech mode reads a short Vietnamese name after the class
is stable for at least 0.18 seconds across new camera samples. Gaps of up to
0.35 seconds preserve confirmation. Each sustained presence is named once,
with at least three seconds between object announcements.
A class becomes eligible again after it has been absent for four seconds. Stale
names expire, stable warnings take priority, and the post-speech pause is 1.35
seconds. START_WINDOWS.cmd --speech-mode alerts_only limits speech to warnings.
Accepted utterances are spoken serially to completion. A stable warning moves
ahead of waiting object names but never interrupts the sentence already playing;
the shared audio stream lowers object cues while speech is active.

Run .venv\Scripts\python.exe tools\target_acceptance.py run --target windows
--out reports\windows_soak for the declared engineering evidence. A detector
rate below 30 FPS fails its acceptance check. This is a development target with
release gate BLOCKED pending sustained throughput, required accuracy, distance,
and localization measurements.
