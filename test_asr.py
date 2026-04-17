from faster_whisper import WhisperModel
import librosa
import numpy as np

model = WhisperModel("small.en", device="cpu", compute_type="int8")

audio, sr = librosa.load("data/sujal_audio.wav", sr=16000)
audio = audio.astype(np.float32)

# normalize (important)
audio = audio / max(abs(audio))

print("Transcribing...")

segments, info = model.transcribe(
    audio,
    language="en",
    beam_size=5,
    vad_filter=False,
    condition_on_previous_text=True
)

segments = list(segments)

print("Detected language:", info.language)
print("Probability:", info.language_probability)

for seg in segments:
    print("Detected:", seg.text)

if len(segments) == 0:
    print("Still no speech ❌")