import librosa

file_path = "data/sample1.wav"

audio, sr = librosa.load(file_path, sr=16000)

print("Sample Rate:", sr)
print("Duration (seconds):", len(audio) / sr)
print("Max amplitude:", audio.max())
print("Min amplitude:", audio.min())
print("Mean absolute amplitude:", abs(audio).mean())