import serial
import time

# --- CONFIGURATION ---
# Remplace 'COM3' par le port réel de ton Arduino sur ton PC
PORT = 'COM7' 
BAUD = 9600     # Doit être le même que dans ton Serial.begin()
TEMPS_ACQUISITION = 30  # Durée en secondes

try:
    ser = serial.Serial(PORT, BAUD)
    print(f"Connexion réussie sur {PORT}.")
    print("Acquisition en cours... Ne bouge pas !")
    time.sleep(2) # Laisse le temps à l'Arduino de redémarrer

    t_end = time.time() + TEMPS_ACQUISITION

    # Création du fichier de sauvegarde
    with open('mon_ecg_brut.csv', 'w') as f:
        f.write("Amplitude\n") # En-tête du CSV
        
        while time.time() < t_end:
            try:
                # Lecture de la ligne envoyée par l'Arduino
                ligne = ser.readline().decode('utf-8').strip()
                if ligne.isdigit(): # On vérifie que c'est bien un nombre
                    f.write(f"{ligne}\n")
            except Exception as e:
                pass # On ignore les erreurs de lecture isolées

    print("\nTerminé ! Données sauvegardées dans 'mon_ecg_brut.csv'.")

except Exception as e:
    print(f"Erreur de connexion au port série : {e}")
finally:
    if 'ser' in locals() and ser.is_open:
        ser.close()