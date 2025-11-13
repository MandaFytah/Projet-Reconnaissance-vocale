import argparse
from utils import record_seconds, embedding_from_file, save_enrollments, load_enrollments
import os

ENROLLMENT_DIR = "enroll"
NUM_RECORDS = 5  # nombre d'enregistrements par utilisateur

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Nom de l'utilisateur à enrôler")
    parser.add_argument("--seconds", type=int, default=4, help="Durée de chaque enregistrement (secondes)")
    parser.add_argument("--out", default="models/enrollments.npz", help="Fichier de sortie des embeddings")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(ENROLLMENT_DIR, exist_ok=True)

    current = load_enrollments(args.out)

    embeddings_list = []
    print(f"Début de l'enrôlement de {args.name} ({NUM_RECORDS} enregistrements de {args.seconds}s chacun)...")

    for i in range(1, NUM_RECORDS + 1):
        filepath = os.path.join(ENROLLMENT_DIR, f"{args.name}_{i}.wav")
        print(f"\nEnregistrement {i}/{NUM_RECORDS} — Parlez maintenant !")
        result = record_seconds(filepath, seconds=args.seconds)
        if result is None:
            print("Aucune voix détectée, enregistrement annulé. Réessayez.")
            continue

        emb = embedding_from_file(filepath)
        embeddings_list.append(emb)
        print(f"Enregistrement {i} réussi.")

    if not embeddings_list:
        print("Aucun enregistrement valide. Enrôlement annulé.")
        return

    # Moyenne des embeddings pour stabiliser la reconnaissance
    current[args.name] = sum(embeddings_list) / len(embeddings_list)
    save_enrollments(current, args.out)
    print(f"\n{args.name} enrôlé avec succès avec {len(embeddings_list)} enregistrements.")

if __name__ == "__main__":
    main()
