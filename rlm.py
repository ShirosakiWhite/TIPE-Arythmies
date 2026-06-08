import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import joblib
import os

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "sans-serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc} \usepackage[utf8]{inputenc} \usepackage{amsmath} \usepackage{eulervm} \renewcommand{\familydefault}{\sfdefault}"
})

def entrainer_et_tracer_rlm(chemin_csv):
    try:
        df = pd.read_csv(chemin_csv)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {chemin_csv} est introuvable.")
        return

    # 1. Préparation des données
    colonnes_entrees = ['Age', 'Poids', 'Puissance', 'FC', 'Aire_Hysteresis']
    colonnes_totales = colonnes_entrees + ['VO2_Cible']
    
    df = df.dropna(subset=colonnes_totales)
    
    X = df[colonnes_entrees]
    Y = df['VO2_Cible']

    # 2. Modélisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    modele = LinearRegression()
    modele.fit(X_scaled, Y)

    Y_pred = modele.predict(X_scaled)
    r2 = r2_score(Y, Y_pred)

    # =========================================================================
    # AFFICHAGE CONSOLE
    # =========================================================================
    print(f"Précision globale du modèle (R²) : {r2:.4f}")
    print("Coefficients Bêta :")
    for nom, beta in zip(colonnes_entrees, modele.coef_):
        print(f" * {nom:.<20} : {beta:>+8.4f}")

    # =========================================================================
    # TRACÉ DU GRAPHIQUE D'INTERPOLATION
    # =========================================================================
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.canvas.manager.set_window_title("Droite d'interpolation RLM")
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    # Grille de fond discrète
    ax.grid(True, which='major', color='#d0d8f0', linewidth=0.8)
    ax.grid(True, which='minor', color='#e8ecf8', linewidth=0.4)
    ax.minorticks_on()

    # Nuage de points (alpha très faible car il y a beaucoup de points)
    ax.scatter(Y, Y_pred, alpha=0.05, color='#1565c0', s=5, label="Mesures cliniques", rasterized=True)

    # 1. Droite idéale (y = x)
    min_val = min(Y.min(), Y_pred.min())
    max_val = max(Y.max(), Y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], color='black', linewidth=2, linestyle='--', 
            label=r'Modèle parfait ($\widehat{VO_2} = VO_2$)')

    # 2. Droite de régression réelle du nuage (Tendance)
    m, b = np.polyfit(Y, Y_pred, 1)
    ax.plot(Y, m*Y + b, color='#d32f2f', linewidth=2, 
            label=r'Tendance réelle')

    # Esthétique des axes
    ax.set_xlabel(r"$VO_2$ mesuré", fontsize=13, labelpad=8)
    ax.set_ylabel(r"$\widehat{VO_2}$ prédit par le modèle", fontsize=13, labelpad=8)

    # Ajustement de la légende pour la rendre bien visible
    leg = ax.legend(fontsize=12, loc='upper left', framealpha=0.9)
    for lh in leg.legend_handles: 
        lh.set_alpha(1) # Rendre les couleurs de la légende opaques

    fig.subplots_adjust(left=0.12, right=0.95, top=0.90, bottom=0.12)
    os.makedirs('modeles_sauvegardes', exist_ok=True)
    joblib.dump(modele, 'modeles_sauvegardes/rlm_vo2_model.pkl')
    joblib.dump(scaler, 'modeles_sauvegardes/scaler_rlm.pkl')
    print("Modèle RLM et Scaler sauvegardés avec succès !")
    # Affichage à l'écran
    plt.show()

if __name__ == "__main__":
    entrainer_et_tracer_rlm("dataset_malaga_puissance.csv")
