import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import sounddevice as sd
import soundfile as sf
import numpy as np
from utils import embedding_from_file, save_enrollments, load_enrollments
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import time

SAMPLE_RATE = 16000
ENROLLMENT_DIR = "enroll"
ENROLLMENTS_FILE = "models/enrollments.npz"

# --- Création dossiers ---
os.makedirs(ENROLLMENT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(ENROLLMENTS_FILE) or ".", exist_ok=True)

# --- Variables globales pour la session d'enrôlement ---
current_name = None
current_person_dir = None
record_count = 0
is_recording = False
audio_data = None

# --- Fonctions audio ---
def record_to_file(path: str, seconds: int = 4):
    """Enregistre audio depuis le micro et sauvegarde en WAV."""
    global is_recording, audio_data
    print(f"Enregistrement de {seconds}s dans {path} ...")
    is_recording = True
    audio_data = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    is_recording = False
    sf.write(path, audio_data, SAMPLE_RATE)
    audio_data = audio_data.flatten()
    print("Terminé :", path)
    return audio_data

def build_enrollments_from_dir(enroll_dir: str = ENROLLMENT_DIR, out_path: str = ENROLLMENTS_FILE):
    """Crée les embeddings pour tous les fichiers et sauvegarde dans un .npz"""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    enrollments = {}
    for person in sorted(os.listdir(enroll_dir)):
        person_dir = os.path.join(enroll_dir, person)
        if not os.path.isdir(person_dir):
            continue
        wavs = sorted([f for f in os.listdir(person_dir) if f.lower().endswith(".wav")])
        vecs = []
        for w in wavs:
            path = os.path.join(person_dir, w)
            try:
                emb = embedding_from_file(path)
                vecs.append(np.asarray(emb, dtype=np.float32))
            except Exception as e:
                print("Erreur embedding", path, e)
        if len(vecs) > 0:
            enrollments[person] = np.vstack(vecs)
            print(f"{person}: {enrollments[person].shape} embeddings chargés.")
    save_enrollments(enrollments, out_path)
    print("Enrollments sauvegardés dans", out_path)
    return enrollments

def get_enrolled_users():
    """Retourne la liste des utilisateurs enregistrés"""
    try:
        return sorted([d for d in os.listdir(ENROLLMENT_DIR) 
                      if os.path.isdir(os.path.join(ENROLLMENT_DIR, d))])
    except:
        return []

# --- Interface GUI Modernisée ---
class EnrollmentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎙️ Système d'Enrôlement Vocal")
        self.root.geometry("700x650")
        self.root.configure(bg='#1e1e2e')
        self.root.resizable(True, True)
        
        # Variables
        self.current_name = None
        self.current_person_dir = None
        self.record_count = 0
        self.is_recording = False
        self.audio_data = None
        
        # Configuration du style
        self.setup_styles()
        self.create_widgets()
        self.update_user_list()
        
    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Couleurs modernes (thème sombre)
        self.colors = {
            'bg': '#1e1e2e',
            'card_bg': '#313244',
            'text': '#cdd6f4',
            'accent': '#cba6f7',
            'success': '#a6e3a1',
            'warning': '#f9e2af',
            'error': '#f38ba8',
            'primary': '#89b4fa'
        }
        
        self.style.configure('TFrame', background=self.colors['bg'])
        self.style.configure('TLabel', background=self.colors['bg'], foreground=self.colors['text'])
        self.style.configure('Title.TLabel', font=('Arial', 16, 'bold'), foreground=self.colors['accent'])
        self.style.configure('Card.TFrame', background=self.colors['card_bg'])
        self.style.configure('Accent.TButton', background=self.colors['accent'], foreground='black')
        self.style.configure('Primary.TButton', background=self.colors['primary'], foreground='black')
        
    def create_widgets(self):
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Titre
        title_frame = ttk.Frame(main_frame)
        title_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = ttk.Label(title_frame, text="🎙️ Enrôlement Vocal", style='Title.TLabel')
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame, text="Enregistrez des échantillons vocaux pour l'identification", 
                                  font=('Arial', 10))
        subtitle_label.pack(pady=(5, 0))
        
        # Frame pour les utilisateurs et les contrôles
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Colonne gauche - Liste des utilisateurs
        left_frame = ttk.LabelFrame(content_frame, text="👥 Utilisateurs Enregistrés", padding="15")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        self.user_listbox = tk.Listbox(left_frame, bg=self.colors['card_bg'], fg=self.colors['text'],
                                      selectbackground=self.colors['accent'], font=('Arial', 10),
                                      height=8)
        self.user_listbox.pack(fill=tk.BOTH, expand=True)
        
        # Boutons de gestion des utilisateurs
        user_buttons_frame = ttk.Frame(left_frame)
        user_buttons_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(user_buttons_frame, text="🔄 Actualiser", 
                  command=self.update_user_list, style='Primary.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        ttk.Button(user_buttons_frame, text="🗑️ Supprimer", 
                  command=self.delete_user, style='Accent.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        
        # Colonne droite - Contrôles d'enrôlement
        right_frame = ttk.LabelFrame(content_frame, text="🎤 Enrôlement", padding="15")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Informations de session
        self.session_info = ttk.Label(right_frame, text="Aucune session active", 
                                     font=('Arial', 11, 'bold'), foreground=self.colors['warning'])
        self.session_info.pack(pady=(0, 15))
        
        # Boutons d'action
        action_frame = ttk.Frame(right_frame)
        action_frame.pack(fill=tk.X, pady=10)
        
        self.new_person_btn = ttk.Button(action_frame, text="👤 Nouvelle Personne", 
                                        command=self.start_new_person, style='Primary.TButton')
        self.new_person_btn.pack(fill=tk.X, pady=5)
        
        self.record_btn = ttk.Button(action_frame, text="🎤 Enregistrer (4s)", 
                                    command=self.record_single, style='Accent.TButton')
        self.record_btn.pack(fill=tk.X, pady=5)
        self.record_btn.state(['disabled'])
        
        # Compteur d'enregistrements
        self.counter_label = ttk.Label(right_frame, text="Enregistrements: 0", 
                                      font=('Arial', 10))
        self.counter_label.pack(pady=5)
        
        # Barre de progression
        self.progress = ttk.Progressbar(right_frame, mode='determinate', length=100)
        self.progress.pack(fill=tk.X, pady=10)
        
        # Visualisation audio
        viz_frame = ttk.LabelFrame(right_frame, text="📊 Visualisation Audio", padding="10")
        viz_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        self.setup_audio_visualization(viz_frame)
        
        # Barre de statut
        self.status_var = tk.StringVar(value="Prêt")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief='sunken')
        status_bar.pack(fill=tk.X, side=tk.BOTTOM, pady=(10, 0))
        
    def setup_audio_visualization(self, parent):
        self.fig = Figure(figsize=(6, 2), facecolor=self.colors['card_bg'])
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(self.colors['card_bg'])
        self.ax.tick_params(colors=self.colors['text'])
        self.ax.set_ylim(-1, 1)
        self.ax.set_xlim(0, 1)
        
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def update_audio_waveform(self, audio_data=None):
        self.ax.clear()
        self.ax.set_facecolor(self.colors['card_bg'])
        self.ax.tick_params(colors=self.colors['text'])
        
        if audio_data is not None:
            time_axis = np.linspace(0, len(audio_data) / SAMPLE_RATE, len(audio_data))
            self.ax.plot(time_axis, audio_data, color=self.colors['primary'], linewidth=1)
            self.ax.set_ylim(-1, 1)
            self.ax.set_xlim(0, len(audio_data) / SAMPLE_RATE)
            self.ax.set_xlabel('Temps (s)', color=self.colors['text'])
            self.ax.set_ylabel('Amplitude', color=self.colors['text'])
            self.ax.grid(True, alpha=0.3, color=self.colors['text'])
        else:
            self.ax.text(0.5, 0.5, 'Aucun enregistrement', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=self.ax.transAxes, color=self.colors['text'], fontsize=12)
        
        self.canvas.draw()
    
    def update_user_list(self):
        self.user_listbox.delete(0, tk.END)
        users = get_enrolled_users()
        for user in users:
            user_dir = os.path.join(ENROLLMENT_DIR, user)
            wav_count = len([f for f in os.listdir(user_dir) if f.endswith('.wav')])
            self.user_listbox.insert(tk.END, f"👤 {user} ({wav_count} enregistrements)")
        
        if not users:
            self.user_listbox.insert(tk.END, "Aucun utilisateur enregistré")
    
    def delete_user(self):
        selection = self.user_listbox.curselection()
        if not selection:
            messagebox.showwarning("Attention", "Veuillez sélectionner un utilisateur à supprimer.")
            return
        
        user_line = self.user_listbox.get(selection[0])
        if "Aucun utilisateur" in user_line:
            return
            
        user_name = user_line.split(' ')[1]
        
        if messagebox.askyesno("Confirmation", f"Supprimer l'utilisateur '{user_name}' et tous ses enregistrements ?"):
            user_dir = os.path.join(ENROLLMENT_DIR, user_name)
            try:
                import shutil
                shutil.rmtree(user_dir)
                self.update_user_list()
                self.status_var.set(f"Utilisateur {user_name} supprimé")
                
                # Reconstruire les enrollments
                threading.Thread(target=build_enrollments_from_dir, daemon=True).start()
                
            except Exception as e:
                messagebox.showerror("Erreur", f"Impossible de supprimer: {e}")
    
    def start_new_person(self):
        name = simpledialog.askstring("Nouvelle Personne", "Entrez le nom de la personne :", parent=self.root)
        if not name:
            return
        
        self.current_name = name
        self.current_person_dir = os.path.join(ENROLLMENT_DIR, name)
        os.makedirs(self.current_person_dir, exist_ok=True)
        self.record_count = 0
        
        self.session_info.config(text=f"Session: {self.current_name}", foreground=self.colors['success'])
        self.record_btn.state(['!disabled'])
        self.counter_label.config(text="Enregistrements: 0")
        self.update_audio_waveform()
        self.status_var.set(f"Prêt à enregistrer pour: {self.current_name}")
    
    def record_single(self):
        if self.current_name is None:
            messagebox.showwarning("Attention", "Veuillez d'abord créer une personne.")
            return
        
        def thread_record():
            self.is_recording = True
            self.record_btn.state(['disabled'])
            self.status_var.set("Enregistrement en cours...")
            
            # Animation de compte à rebours
            for i in range(4, 0, -1):
                if not self.is_recording:
                    break
                self.session_info.config(text=f"Enregistrement dans... {i}")
                self.root.update()
                time.sleep(1)
            
            if self.is_recording:
                self.record_count += 1
                out_path = os.path.join(self.current_person_dir, f"{self.record_count}.wav")
                
                try:
                    audio_data = record_to_file(out_path, seconds=4)
                    self.root.after(0, lambda: self.on_recording_complete(audio_data))
                except Exception as e:
                    self.root.after(0, lambda: self.on_recording_error(e))
        
        threading.Thread(target=thread_record, daemon=True).start()
    
    def on_recording_complete(self, audio_data):
        self.is_recording = False
        self.record_btn.state(['!disabled'])
        self.session_info.config(text=f"Session: {self.current_name}", foreground=self.colors['success'])
        self.counter_label.config(text=f"Enregistrements: {self.record_count}")
        self.status_var.set(f"Enregistrement {self.record_count} terminé pour {self.current_name}")
        
        # Mettre à jour la visualisation
        self.update_audio_waveform(audio_data)
        
        # Mettre à jour les embeddings
        threading.Thread(target=self.update_embeddings, daemon=True).start()
        
        # Feedback sonore (optionnel)
        # os.system('echo -e "\a"')
    
    def on_recording_error(self, error):
        self.is_recording = False
        self.record_btn.state(['!disabled'])
        self.session_info.config(text=f"Session: {self.current_name}", foreground=self.colors['error'])
        self.status_var.set(f"Erreur d'enregistrement: {error}")
        messagebox.showerror("Erreur", f"Erreur lors de l'enregistrement: {error}")
    
    def update_embeddings(self):
        try:
            build_enrollments_from_dir()
            self.root.after(0, lambda: self.status_var.set("Modèles vocaux mis à jour"))
        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"Erreur mise à jour: {e}"))

if __name__ == "__main__":
    root = tk.Tk()
    app = EnrollmentApp(root)
    root.mainloop()