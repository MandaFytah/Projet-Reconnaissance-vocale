import numpy as np
import librosa
import os
import soundfile as sf
from sklearn.preprocessing import normalize
import sounddevice as sd

SAMPLE_RATE = 16000  # fréquence recommandée
SILENCE_THRESHOLD = 0.01  # seuil RMS pour considérer qu'il y a une voix

def record_seconds(filename, seconds=3, sr=SAMPLE_RATE, device=None):
    """
    Enregistre depuis le micro et sauvegarde seulement s'il y a de la voix humaine.
    Retourne None si aucune voix détectée.
    """
    print(f"Enregistrement {seconds}s... Parlez maintenant.")
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype='float32', device=device)
    sd.wait()
    audio = audio.flatten()

    # Calcul RMS pour détecter la présence de voix
    rms = np.sqrt(np.mean(audio**2))
    if rms < SILENCE_THRESHOLD:
        print("Aucune voix humaine détectée. Aucun fichier enregistré.")
        return None

    # Sinon, sauvegarde
    sf.write(filename, audio, sr)
    print("Enregistrement sauvegardé :", filename)
    return filename

def extract_embedding_from_audio(audio, sr=SAMPLE_RATE, n_mfcc=20):
    if len(audio) < 0.01 * sr:
        audio = np.pad(audio, (0, int(0.5*sr)))  # pad si trop court
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    emb = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
    emb = emb.reshape(1, -1)
    emb = normalize(emb)[0]
    return emb

def load_audio(path, sr=SAMPLE_RATE):
    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio

def embedding_from_file(path):
    audio = load_audio(path)
    return extract_embedding_from_audio(audio)

def load_enrollments(path):
    if not os.path.exists(path):
        return {}
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}

def save_enrollments(enrollments, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, **enrollments)
    print("Embeddings sauvegardés dans", out_path)
