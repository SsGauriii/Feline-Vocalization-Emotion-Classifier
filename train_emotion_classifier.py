import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

# Load all 3 meows
audio1, sr1 = librosa.load("61259__timtube__cat-meowing.wav")
audio2, sr2 = librosa.load("110011__tuberatanka__cat-meow.wav")
audio3, sr3 = librosa.load("213889__counter-gamer__the-cats-meow.wav")

# Extract pitch for all 3
def get_pitch(audio, sr):
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
    pitch_list = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        pitch_list.append(pitch)
    return pitch_list

pitch1 = get_pitch(audio1, sr1)
pitch2 = get_pitch(audio2, sr2)
pitch3 = get_pitch(audio3, sr3)

# Create features (average pitch for each)
X = np.array([
    [np.mean(pitch1)],
    [np.mean(pitch2)],
    [np.mean(pitch3)]
])

# Labels
y = np.array(['intense', 'single', 'comfort'])

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model
with open('emotion_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved!")
print("Meow 1:", model.predict([[np.mean(pitch1)]])[0])
print("Meow 2:", model.predict([[np.mean(pitch2)]])[0])
print("Meow 3:", model.predict([[np.mean(pitch3)]])[0])