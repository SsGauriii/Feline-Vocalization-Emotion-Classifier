import librosa
import numpy as np
import matplotlib.pyplot as plt
audio, sr = librosa.load("61259__timtube__cat-meowing.wav")
audio2, sr2 = librosa.load("110011__tuberatanka__cat-meow.wav")
audio3, sr3 = librosa.load("213889__counter-gamer__the-cats-meow.wav")

print("Meow 1 Duration:", round(len(audio)/sr, 2), "seconds")
print("Meow 2 Duration:", round(len(audio2)/sr2, 2), "seconds")
print("Meow 3 Duration:", round(len(audio3)/sr3, 2), "seconds")

print("Sample Rate:", sr, "Hz")
print("Audio Shape:", audio.shape)

pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
pitch_over_time = []
for t in range(pitches.shape[1]):
    index = magnitudes[:, t].argmax()
    pitch = pitches[index, t]
    pitch_over_time.append(pitch)
plt.figure(figsize=(10, 4))
plt.plot(pitch_over_time, label='Pitch (Hz)',color='skyblue')
plt.xlabel('Time (frames)')
plt.ylabel('Pitch (Hz)')
plt.title('Pitch meow 1 sound')
plt.legend()
plt.grid()
#plt.show()




print("Sample Rate:", sr2, "Hz")
print("Audio Shape:", audio2.shape)
pitches2, magnitudes2 = librosa.piptrack(y=audio2, sr=sr2)
pitch_over_time2 = []
for t in range(pitches2.shape[1]):
    index = magnitudes2[:, t].argmax()
    pitch = pitches2[index, t]
    pitch_over_time2.append(pitch)
plt.figure(figsize=(10, 4))
plt.subplot(2, 1, 1)
plt.plot(pitch_over_time2, label='Pitch (Hz)',color='salmon')
plt.xlabel('Time (frames)')
plt.ylabel('Pitch (Hz)')

plt.legend()
plt.grid()
plt.tight_layout()
# plt.show()

print("Sample Rate:", sr3, "Hz")
print("Audio Shape:", audio3.shape)
pitches3, magnitudes3 = librosa.piptrack(y=audio3, sr=sr3)
pitch_over_time3 = []
for t in range(pitches3.shape[1]):
    index = magnitudes3[:, t].argmax()
    pitch = pitches3[index, t]
    pitch_over_time3.append(pitch)
plt.figure(figsize=(10, 4))
plt.subplot(2, 1, 1)
plt.plot(pitch_over_time3, label='Pitch (Hz)',color='green')
plt.xlabel('Time (frames)')
plt.ylabel('Pitch (Hz)')

plt.legend()
plt.grid()
plt.tight_layout()
# plt.show()

avg1 = round(np.mean(pitch_over_time), 2)
avg2 = round(np.mean(pitch_over_time2), 2)
avg3 = round(np.mean(pitch_over_time3), 2)
print("=== AVERAGE PITCH COMPARISON ===")
print("Meow 1 avg pitch:", avg1, "Hz")
print("Meow 2 avg pitch:", avg2, "Hz")
print("Meow 3 avg pitch:", avg3, "Hz")
plt.figure(figsize=(8, 5))
meows = ['Meow 1\n(Intense)', 'Meow 2\n(Single)', 'Meow 3\n(Comfort)']
avg_pitches = [avg1, avg2, avg3]
colors = ['#FF6B6B', '#4ECDC4', '#95E1D3']
plt.bar(meows, avg_pitches, color=colors, edgecolor='black', linewidth=1.5)
plt.ylabel('Average Pitch (Hz)', fontsize=12, fontweight='bold')
plt.title('Cat Emotion Detection: Average Pitch Comparison', fontsize=14, fontweight='bold')
plt.ylim(0, 1000)

# Add value labels on bars
for i, v in enumerate(avg_pitches):
    plt.text(i, v + 30, str(v) + ' Hz', ha='center', fontweight='bold')

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()









