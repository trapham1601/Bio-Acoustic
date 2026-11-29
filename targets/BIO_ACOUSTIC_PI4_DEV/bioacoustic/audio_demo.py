"""Independent HRTF headphone test with synthesized objects (no webcam/ONNX)."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from .hrtf import SofaHRTF
from .audio import SpatialAudioMixer, AudioOutput
from .scene import SceneObject


def synthetic_object(track_id, label, azimuth, band, apparent_strength=None):
    return SceneObject(track_id, 0, label, .95, (.1,.1,.4,.5), .25,.3,
        float(azimuth),0.,None,'synthetic_test_not_measured',band,(0.,0.),0,
        'active',proximity_strength=apparent_strength)


def make_demo(hrtf_path, sample_rate=48000, volume=.5, seconds_per_scene=2.5,
              hrtf_cfg=None):
    hrtf_cfg=hrtf_cfg or {}
    hrtf=SofaHRTF(hrtf_path,sample_rate,
        azimuth_sign=hrtf_cfg.get('azimuth_sign',-1),
        output_gain=hrtf_cfg.get('output_gain',30))
    mixer=SpatialAudioMixer(hrtf,max_sources=3,blocksize=1024,
                            volume=volume,sound_style='sonic_scene')
    scenes=[
        ('CAR LEFT FAR (HRTF stereo)',[synthetic_object(1,'car',-34,'FAR',.12)]),
        ('CAR RIGHT NEAR (HRTF stereo)',[synthetic_object(1,'car',34,'NEAR',.91)]),
        ('PERSON CENTER MID (footstep motif)',[synthetic_object(2,'person',0,'MID',.5)]),
        ('BICYCLE LEFT + CAR RIGHT (two sources)',[
            synthetic_object(3,'bicycle',-30,'MID',.5),
            synthetic_object(4,'car',30,'MID',.5)]),
    ]
    wave=[]
    for label, objects in scenes:
        print('AUDIO_DEMO_SEGMENT',label,flush=True)
        mixer.update_scene(objects)
        frames=int(seconds_per_scene*sample_rate)
        blocks=[]
        while sum(len(b) for b in blocks)<frames:
            blocks.append(mixer.render())
        wave.append(np.concatenate(blocks,axis=0)[:frames])
    mixer.update_scene([])
    for _ in range(10): mixer.render()  # tail for controlled release
    return np.concatenate(wave,axis=0)


def demo_to_wav(path,hrtf_path,volume=.5,hrtf_cfg=None):
    audio=make_demo(hrtf_path,volume=volume,hrtf_cfg=hrtf_cfg)
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    wavfile.write(str(p),48000,np.int16(np.clip(audio,-.98,.98)*32767))
    print('AUDIO_DEMO_WAV',str(p.resolve()),'seconds=',len(audio)/48000,
          'peak=',float(np.max(np.abs(audio))),flush=True)
    return audio


def play_demo(hrtf_path,device=None,volume=.5,hrtf_cfg=None):
    # Distinct from live mixer: validate OS output *before* opening video/ONNX.
    audio=make_demo(hrtf_path,volume=volume,hrtf_cfg=hrtf_cfg)
    import sounddevice as sd
    sd.check_output_settings(device=device,channels=2,samplerate=48000,dtype='float32')
    info=sd.query_devices(device,kind='output')
    print('AUDIO_DEMO_OUTPUT',info['name'],'device=',device,flush=True)
    sd.play(audio,samplerate=48000,device=device,blocking=True)


def list_output_devices():
    import sounddevice as sd
    print('AUDIO_DEVICES_DEFAULT',sd.default.device,flush=True)
    for idx,device in enumerate(sd.query_devices()):
        if device['max_output_channels']>0:
            print('AUDIO_DEVICE',idx,device['name'],
                  'output_channels=',device['max_output_channels'],
                  'default_samplerate=',device['default_samplerate'],flush=True)


def moving_car_to_wav(path,hrtf_path,volume=.5,hrtf_cfg=None):
    """Synthetic illustration: car moving from far LEFT toward near RIGHT.

    Uses invented positions and ordinal bands, not a depth detector measurement.
    """
    hr=hrtf_cfg or {}
    hrtf=SofaHRTF(hrtf_path,48000,
                   azimuth_sign=hr.get('azimuth_sign',-1),
                   output_gain=hr.get('output_gain',30))
    mixer=SpatialAudioMixer(hrtf,volume=volume,blocksize=1024,
                            sound_style='sonic_scene')
    duration=7
    segments=[]
    frame_total=int(duration*48000/mixer.blocksize)
    for i in range(frame_total):
        p=i/max(1,frame_total-1)
        az=-35+65*p
        band='FAR' if p<.32 else 'MID' if p<.65 else 'NEAR'
        mixer.update_scene([synthetic_object(1,'car',az,band,p)])
        segments.append(mixer.render())
    audio=np.concatenate(segments,axis=0)
    fp=Path(path);fp.parent.mkdir(parents=True,exist_ok=True)
    wavfile.write(str(fp),48000,np.int16(np.clip(audio,-.98,.98)*32767))
    print('AUDIO_MOVING_CAR_WAV',str(fp.resolve()),'duration_s=',round(len(audio)/48000,2),
          'peak=',float(np.max(np.abs(audio))))
    return audio
