# BIO ACOUSTIC Windows development target

This target runs locally on 64-bit Windows with Python 3.11 and an NVIDIA CUDA GPU.
RTX 3060 was the tested GPU. Open START_WINDOWS.cmd to run the app. When
the environment is missing or incomplete, the launcher invokes SETUP_WINDOWS.cmd
first. That first-time setup uses Python 3.11, PyPI and the official PyTorch CUDA126
index. With setup complete, the app starts directly and runs locally with the included
models, cached prompts, Vietnamese voice, SOFA and licensed audio recordings.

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
