"""
=============================================================================
Projet TIPE : Détection d'arythmies par transformée en ondelettes
=============================================================================
"""

import numpy as np
import pywt
import wfdb
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import classification_report
import gc
import os

# =============================================================================
# 1. SÉPARATION CLINIQUE INTER-PATIENTS (DS1 / DS2)
# =============================================================================

DS1_TRAIN = ['101', '106', '108', '109', '112', '114', '115', '116', '118', '119', 
             '122', '124', '201', '203', '205', '207', '208', '209', '215', '220', '223', '230']

DS2_TEST = ['100', '103', '105', '111', '113', '117', '121', '123', '200', '202', 
            '210', '212', '213', '214', '219', '221', '222', '228', '231', '232', '233', '234']

AAMI_MAPPING = {'N':0, 'L':0, 'R':0, 'e':0, 'j':0, 
                'A':1, 'a':1, 'J':1, 'S':1, 
                'V':2, 'E':2, 
                'F':3, 
                '/':4, 'f':4, 'Q':4}

NOMS_CLASSES = ['N (Normal)', 'S (Supra)', 'V (Ventri)', 'F (Fusion)', 'Q (Inconnu)']

# =============================================================================
# 2. FILTRAGE ET EXTRACTION TEMPS-FRÉQUENCE
# =============================================================================

def filtrage_amr_mitbih(signal_brut):
    coeffs = pywt.wavedec(signal_brut, 'db4', level=8)
    coeffs[0] = np.zeros_like(coeffs[0])
    return pywt.waverec(coeffs, 'db4')[:len(signal_brut)]

def extraire_dataset_equilibre(liste_patients, max_par_classe=600):
    X, Y = [], []
    echelles = np.arange(1, 33) # 32 échelles de fréquences
    
    # On autorise le double de signaux 'N' pour stabiliser l'apprentissage
    limites_classes = {0: max_par_classe*2, 1: max_par_classe, 2: max_par_classe, 3: max_par_classe, 4: max_par_classe}

    for rec in liste_patients:
        try:
            record = wfdb.rdrecord(rec, pn_dir='mitdb')
            annotation = wfdb.rdann(rec, 'atr', pn_dir='mitdb')
        except:
            continue
            
        signal_propre = filtrage_amr_mitbih(record.p_signal[:, 0])
        compteur_local = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
        
        for pos, symbole in zip(annotation.sample, annotation.symbol):
            if symbole in AAMI_MAPPING:
                c = AAMI_MAPPING[symbole]
                
                if compteur_local[c] < limites_classes[c]:
                    # FENÊTRE ASYMÉTRIQUE POUR L'ONDE P
                    if pos - 130 > 0 and pos + 50 < len(signal_propre):
                        fenetre = signal_propre[pos - 130 : pos + 50]
                        
                        coefs, _ = pywt.cwt(fenetre, echelles, 'mexh')
                        energie = np.abs(coefs)**2
                        
                        # COMPRESSION LOGARITHMIQUE
                        scalogramme = np.log1p(energie).astype(np.float32)
                        
                        X.append(scalogramme)
                        Y.append(c)
                        compteur_local[c] += 1
        
        del record, annotation, signal_propre
        gc.collect()

    X = np.array(X, dtype=np.float32)[..., np.newaxis] 
    Y = np.array(Y, dtype=np.int32)
    return X, Y

# =============================================================================
# 3. ARCHITECTURE CNN ET ENTRAÎNEMENT
# =============================================================================

if __name__ == "__main__":
    
    print("\n[1/3] EXTRACTION DES DONNÉES (TRAIN & TEST)...")
    X_train, Y_train = extraire_dataset_equilibre(DS1_TRAIN, max_par_classe=600)
    X_test, Y_test = extraire_dataset_equilibre(DS2_TEST, max_par_classe=600)

    print("\n[2/3] STANDARDISATION Z-SCORE...")
    mean_val = np.mean(X_train)
    std_val = np.std(X_train)
    X_train_scaled = (X_train - mean_val) / (std_val + 1e-7)
    X_test_scaled = (X_test - mean_val) / (std_val + 1e-7)
    
    del X_train, X_test
    gc.collect()

    hauteur, largeur = X_train_scaled.shape[1], X_train_scaled.shape[2] 
    
    # --- LE CNN EXACT DE TA RÉUSSITE ---
    modele = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(hauteur, largeur, 1), padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2), 
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5), 
        
        layers.Dense(5, activation='softmax')
    ])

    modele.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                   loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])

    # Pas de poids artificiels, l'équilibre des données suffit
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)

    print("\n[3/3] ENTRAÎNEMENT DU MODÈLE...")
    historique = modele.fit(X_train_scaled, Y_train, 
                            epochs=30, 
                            batch_size=64, 
                            validation_split=0.15, 
                            callbacks=[early_stop])

    print("\n" + "="*60)
    print(" RÉSULTATS CLINIQUES ")
    print("="*60)
    
    Y_pred_probs = modele.predict(X_test_scaled)
    Y_pred = np.argmax(Y_pred_probs, axis=1)

    classes_presentes = np.unique(np.concatenate((Y_test, Y_pred)))
    noms = [NOMS_CLASSES[i] for i in classes_presentes]
    print(classification_report(Y_test, Y_pred, labels=classes_presentes, target_names=noms, digits=3, zero_division=0))
    os.makedirs('modeles_sauvegardes', exist_ok=True) # Crée le dossier s'il n'existe pas
    modele.save('modeles_sauvegardes/cnn_interpatients_92.h5')
    print("Modèle CNN sauvegardé avec succès !")