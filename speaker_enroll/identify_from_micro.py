import os
import numpy as np
import sounddevice as sd
import librosa
from sklearn.preprocessing import normalize
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import time

SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.02
ENROLL_DIR = "enroll"
SECONDS = 4
THRESHOLD = 0.96

# --- Audio utils ---
def load_wav(path):
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return librosa.util.normalize(audio)

def remove_silence(audio, threshold=SILENCE_THRESHOLD):
    frame_len = int(0.025 * SAMPLE_RATE)
    hop_len = int(0.010 * SAMPLE_RATE)
    rms = librosa.feature.rms(y=audio, frame_length=frame_len, hop_length=hop_len)[0]
    mask = np.repeat(rms > threshold, hop_len)
    mask = mask[:len(audio)]
    return audio[mask] if np.any(mask) else audio

def extract_features(audio):
    audio = remove_silence(audio)
    audio = librosa.effects.preemphasis(audio)

    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=30)
    delta_mfcc = librosa.feature.delta(mfcc)
    energy = librosa.feature.rms(y=audio)
    zcr = librosa.feature.zero_crossing_rate(y=audio)
    chroma = librosa.feature.chroma_stft(y=audio, sr=SAMPLE_RATE)
    contrast = librosa.feature.spectral_contrast(y=audio, sr=SAMPLE_RATE)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(delta_mfcc, axis=1),
        np.mean(energy, axis=1),
        np.mean(zcr, axis=1),
        np.mean(chroma, axis=1),
        np.mean(contrast, axis=1)
    ])
    return normalize(features.reshape(1, -1), norm="l2")[0]

def build_enrollments(folder):
    enrollments = {}
    for user in os.listdir(folder):
        user_dir = os.path.join(folder, user)
        if not os.path.isdir(user_dir):
            continue
        embeddings = []
        for fname in os.listdir(user_dir):
            if fname.lower().endswith(".wav"):
                audio = load_wav(os.path.join(user_dir, fname))
                emb = extract_features(audio)
                embeddings.append(emb)
        if embeddings:
            enrollments[user] = embeddings
    return enrollments

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0 else -1

def identify(enrollments, probe_audio, threshold=THRESHOLD):
    probe_emb = extract_features(probe_audio)
    best_user = None
    best_score = -1
    for user, embs in enrollments.items():
        scores = [cosine_similarity(probe_emb, e) for e in embs]
        max_score = max(scores)
        if max_score > best_score:
            best_score = max_score
            best_user = user
    return (best_user if best_score >= threshold else None, best_score)

def record_from_mic(seconds=SECONDS):
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    return audio if np.sqrt(np.mean(audio**2)) > SILENCE_THRESHOLD else None

# --- Tkinter GUI ---
class VoiceIDApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎙️ Système de Reconnaissance Vocale Avancé")
        self.root.geometry("680x600")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(True, True)
        
        # Style configuration
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('TFrame', background='#1e1e2e')
        self.style.configure('TLabel', background='#1e1e2e', foreground='#cdd6f4', font=('Arial', 10))
        self.style.configure('Title.TLabel', font=('Arial', 16, 'bold'), foreground='#89b4fa')
        self.style.configure('TButton', font=('Arial', 11), relief='flat')
        self.style.configure('Accent.TButton', background='#cba6f7', foreground='#1e1e2e')
        self.style.configure('Secondary.TButton', background='#585b70', foreground='#cdd6f4')
        
        self.recording = False
        self.audio_data = None
        
        self.setup_ui()
        self.enrollments = build_enrollments(ENROLL_DIR)
        self.update_user_list()
        
        if not self.enrollments:
            messagebox.showwarning("Avertissement", "Aucun modèle d'enrôlement trouvé.\nToutes les voix seront marquées comme inconnues.")

    def setup_ui(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="🎙️ Reconnaissance Vocale", style='Title.TLabel')
        title_label.pack(pady=(0, 20))
        
        # User list frame
        user_frame = ttk.LabelFrame(main_frame, text="Utilisateurs Enregistrés", padding="10")
        user_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.user_listbox = tk.Listbox(user_frame, height=4, bg="#313244", fg="#cdd6f4", 
                                      selectbackground="#cba6f7", font=('Arial', 9))
        self.user_listbox.pack(fill=tk.X)
        
        # Visualization frame
        viz_frame = ttk.LabelFrame(main_frame, text="Visualisation Audio", padding="10")
        viz_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        # Matplotlib figure for waveform
        self.fig, self.ax = plt.subplots(figsize=(6, 2), facecolor='#313244')
        self.ax.set_facecolor('#313244')
        self.ax.tick_params(colors='#cdd6f4')
        self.fig.patch.set_alpha(0)
        self.canvas = FigureCanvasTkAgg(self.fig, viz_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Controls frame
        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(fill=tk.X, pady=(0, 15))
        
        # Record button
        self.record_button = ttk.Button(controls_frame, text="🎤 Démarrer l'Enregistrement", 
                                       style='Accent.TButton', command=self.toggle_recording)
        self.record_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # Settings button
        settings_button = ttk.Button(controls_frame, text="⚙️ Paramètres", 
                                   style='Secondary.TButton', command=self.show_settings)
        settings_button.pack(side=tk.LEFT)
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="Résultats", padding="10")
        results_frame.pack(fill=tk.X)
        
        self.result_label = ttk.Label(results_frame, text="En attente d'enregistrement...", 
                                    font=('Arial', 12, 'bold'), foreground='#a6adc8')
        self.result_label.pack(pady=10)
        
        # Confidence meter
        self.confidence_frame = ttk.Frame(results_frame)
        self.confidence_frame.pack(fill=tk.X, pady=5)
        
        self.confidence_label = ttk.Label(self.confidence_frame, text="Confiance: 0%")
        self.confidence_label.pack(side=tk.LEFT)
        
        self.confidence_bar = ttk.Progressbar(self.confidence_frame, length=200, mode='determinate')
        self.confidence_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        
        # Status bar
        self.status_var = tk.StringVar(value="Prêt")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, 
                              relief='sunken', style='TLabel')
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def update_user_list(self):
        self.user_listbox.delete(0, tk.END)
        for user in self.enrollments.keys():
            self.user_listbox.insert(tk.END, f"👤 {user}")

    def toggle_recording(self):
        if not self.recording:
            self.start_recording()
        else:
            self.stop_recording()

    def start_recording(self):
        self.recording = True
        self.record_button.configure(text="⏹️ Arrêter l'Enregistrement")
        self.result_label.configure(text="🎙️ Enregistrement en cours...", foreground='#f9e2af')
        self.status_var.set("Enregistrement en cours...")
        
        # Start recording in separate thread
        self.record_thread = threading.Thread(target=self.record_and_process)
        self.record_thread.daemon = True
        self.record_thread.start()

    def stop_recording(self):
        self.recording = False
        self.record_button.configure(text="🎤 Démarrer l'Enregistrement")
        self.status_var.set("Enregistrement arrêté")

    def record_and_process(self):
        # Simulate real-time recording with countdown
        for i in range(SECONDS, 0, -1):
            if not self.recording:
                return
            self.status_var.set(f"Enregistrement... {i}s")
            time.sleep(1)
        
        if self.recording:
            self.audio_data = record_from_mic()
            self.root.after(0, self.process_audio)

    def process_audio(self):
        if self.audio_data is None:
            self.result_label.configure(text="🤫 Aucune voix détectée", foreground='#f38ba8')
            self.status_var.set("Aucun signal audio détecté")
            return
            
        # Update waveform
        self.update_waveform(self.audio_data)
        
        if not self.enrollments:
            self.result_label.configure(text="⚠️ Aucun modèle — Voix inconnue", foreground='#f38ba8')
            self.confidence_bar['value'] = 0
            self.confidence_label.configure(text="Confiance: 0%")
            return

        # Identify voice
        name, score = identify(self.enrollments, self.audio_data)
        confidence_percent = int(score * 100)
        
        self.confidence_bar['value'] = confidence_percent
        self.confidence_label.configure(text=f"Confiance: {confidence_percent}%")
        
        if name is None:
            self.result_label.configure(text=f"🔴 Voix non reconnue", foreground='#f38ba8')
            self.status_var.set(f"Voix inconnue (score: {score:.2f})")
        else:
            if score > 0.85:
                color = '#a6e3a1'  # Green
                status = "Identifié avec haute confiance"
            elif score > 0.75:
                color = '#f9e2af'  # Yellow
                status = "Identifié avec confiance moyenne"
            else:
                color = '#fab387'  # Orange
                status = "Identifié avec faible confiance"
                
            self.result_label.configure(text=f"✅ Identifié: {name}", foreground=color)
            self.status_var.set(f"{status} (score: {score:.2f})")

    def update_waveform(self, audio):
        self.ax.clear()
        self.ax.set_facecolor('#313244')
        self.ax.tick_params(colors='#cdd6f4')
        
        # Plot waveform
        time_axis = np.linspace(0, len(audio) / SAMPLE_RATE, len(audio))
        self.ax.plot(time_axis, audio, color='#89b4fa', linewidth=1)
        self.ax.set_ylim(-1, 1)
        self.ax.set_xlim(0, len(audio) / SAMPLE_RATE)
        self.ax.set_xlabel('Temps (s)', color='#cdd6f4')
        self.ax.set_ylabel('Amplitude', color='#cdd6f4')
        self.ax.grid(True, alpha=0.3, color='#585b70')
        
        self.canvas.draw()

    def show_settings(self):
        settings_window = tk.Toplevel(self.root)
        settings_window.title("Paramètres")
        settings_window.geometry("300x200")
        settings_window.configure(bg="#1e1e2e")
        settings_window.resizable(False, False)
        
        ttk.Label(settings_window, text="Seuil de reconnaissance:", style='TLabel').pack(pady=10)
        
        threshold_var = tk.DoubleVar(value=THRESHOLD)
        threshold_scale = ttk.Scale(settings_window, from_=0.5, to=1.0, 
                                  variable=threshold_var, orient=tk.HORIZONTAL)
        threshold_scale.pack(pady=5, padx=20, fill=tk.X)
        
        def update_threshold():
            global THRESHOLD
            THRESHOLD = threshold_var.get()
            settings_window.destroy()
            messagebox.showinfo("Paramètres", f"Seuil mis à jour: {THRESHOLD:.2f}")
        
        ttk.Button(settings_window, text="Appliquer", 
                  style='Accent.TButton', command=update_threshold).pack(pady=20)

if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceIDApp(root)
    root.mainloop()