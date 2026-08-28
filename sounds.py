import soundfile as sf
import sounddevice as sd

def play_sound(path: str):
    data, samplerate = sf.read(path)
    sd.play(data, samplerate)