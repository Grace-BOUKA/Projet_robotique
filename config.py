"""Configuration centralisee du module de prise de decision (`config.py`).

Toutes les grandeurs physiques sont exprimees dans le repere table (monde)
en unites SI : metres (m), metres par seconde (m/s), secondes (s) et radians (rad).
"""

from typing import Literal

JoueurID = Literal["J1", "J2"]
ActionJoueur = Literal["FRAPPE", "DEFENSE", "ATTENTE", "PAUSE", "FIN_PARTIE"]
RepereSortie = Literal["table", "robot"]
AlgorithmeSuivi = Literal["HEURISTIQUE", "MPC", "SUIVI_PREDICTIF", "LQR"]

# ==============================================================================
# 0. SELECTION GLOBALE DE L'ALGORITHME DE SUIVI / COMMANDE
# ==============================================================================
# Valeurs possibles :
#   - "HEURISTIQUE"     : calcul classique par impulsion/blocage (sans optimisation horizon)
#   - "MPC"             : controle predictif sur horizon (optimisation sous contraintes)
#   - "SUIVI_PREDICTIF" : poursuite predictive guidee avec lissage/dynamique borne
#   - "LQR"             : retour d'etat quadratique sur cible/trajectoire de reference
ALGORITHME_SUIVI_ACTIF: AlgorithmeSuivi = "SUIVI_PREDICTIF"

# ==============================================================================
# 1. REPERE TABLE, DIMENSIONS ET PARAMETRES
# ==============================================================================
X_LIM_TABLE: float = 0.082             # Demi-largeur de la table (16 cm -> 0.08 m)
Y_LIM_TABLE: float = 0.192              # Demi-longueur de la table (38 cm -> 0.19 m)
DISTANCE_ROBOTS_J1_J2: float = 0.480       # Distance D entre milieux des moteurs J1 et J2 (m, a mesurer)
DIAMETRE_BALLE: float = 0.01          # Diametre de la balle (m, a mesurer avec OBS / CMD / decision)
RAYON_BALLE: float = DIAMETRE_BALLE / 2.0
MARGE_VALIDITE: float = 0.03           # Tolerance autour de la table pour accepter une mesure bruitee
V_LIM: float = 0.003                    # Seuil de vitesse (m/s) : au-dela, mode defense / blocage
REPERE_SORTIE_CMD = "table"  # Repere attendu par CMD ('table' ou 'robot')
DT_MIN_MAJ_CIBLE: float = 0.002     # Delai minimal (s) entre deux mises a jour de cible (~16.7 Hz max)
SEUIL_DEPLACEMENT_CIBLE: float = 0.004 # Ecart minimal (m, ~4 mm) pour reajuster une cible existante
SCORE_VICTOIRE: int = 5                # Nombre de points gagnants pour remporter la partie

# ==============================================================================
# 2. PREDICTION DE TRAJECTOIRE (predire.py)
# ==============================================================================
HORIZON_PREDICTION: float = 0.25       # Horizon de prediction par defaut (s)
NB_PAS_PREDICTION: int = 25            # Nombre de sous-pas d'integration sur l'horizon
RESTITUTION_X: float = 1.0             # Restitution sur les grands cotes (1.0 = rebond elastique ideal)

# ==============================================================================
# 3. GEOMETRIE CINQ-BARRES ET ZONE SURE (verifier_cible.py)
# ==============================================================================
L1_BRAS: float = 0.06                  # Longueur du bras moteur l1 (6 cm -> 0.06 m)
L2_AVANT_BRAS: float = 0.10            # Longueur de l'avant-bras l2 (10 cm -> 0.10 m)
ECART_MOTEURS: float = 0.10            # Distance d entre les deux moteurs d'un meme joueur (10 cm -> 0.10 m)
MARGE_ZONE_SURE: float = 0.01          # Marge de securite autour de la zone atteignable (1 cm -> 0.01 m)
Y_MIN_DEVANT_MOTEURS: float = 0.03     # Distance minimale devant la ligne des moteurs (3 cm -> 0.03 m)
RAYON_EXCLUSION_MOTEUR: float = 0.05   # Rayon d'exclusion autour de chaque moteur (~5 cm -> 0.05 m)
MARGE_LIGNE_MEDIANE: float = 0.005     # Marge avant Y = 0 pour ne jamais franchir la ligne mediane
PAS_GRILLE_PROJECTION: float = 0.002   # Pas spatial (m) pour projeter vers le point sur le plus proche

# ==============================================================================
# 4. ARBITRAGE, ATTENTE ET CAS PARTICULIERS (choisir_joueur.py & decider.py)
# ==============================================================================
Y_ATTENTE_ROBOT: float = 0.08          # Position d'attente ~8 cm devant les moteurs (repere robot)
DELAI_PERTE_BALLE: float = 1.0         # Duree (s) avant passage en attente / pause si valide == False
DELAI_BALLE_BLOQUEE: float = 2.0       # Duree (s) si balle immobile hors de portee avant relance
IMPULSION_FRAPPE_Y: float = 0.015      # Avance (m) vers le camp adverse en mode FRAPPE (sera recalee par verifier_cible)
IMPULSION_FRAPPE_X: float = 0.15       # Gain lateral leger (sans unite, applique a vx_pred) pour orienter le renvoi
VITESSE_IMMOBILE_SEUIL: float = 0.02   # Seuil de vitesse (m/s) en dessous duquel la balle est quasi immobile
DISTANCE_TOUCHE_SEUIL: float = 0.025   # Distance (m) maximale pour detecter une touche probable

# ==============================================================================
# 5. PARAMETRES DU MODULE DE SUIVI DE TRAJECTOIRE (suivi.py : MPC / SUIVI / LQR)
# ==============================================================================
HORIZON_SUIVI_PAS: int = 8             # Nombre de pas d'horizon pour l'optimisation MPC
DT_SUIVI: float = 0.02                 # Pas temporel interne du modele de suivi (s)
POIDS_SUIVI_CIBLE: float = 10.0        # Poids de suivi vers la cible de reference (FRAPPE / DEFENSE)
POIDS_LISSAGE_COMMANDE: float = 2.0    # Poids de penalisation des variations brusques de cible (delta_u)
POIDS_EFFORT_VITESSE: float = 0.3      # Poids de penalisation de la vitesse de deplacement de la cible
VITESSE_MAX_CIBLE: float = 0.70        # Vitesse maximale autorisee pour la cible (m/s)
GAIN_SUIVI_PREDICTIF: float = 0.80     # Gain de poursuite en mode SUIVI_PREDICTIF (0..1)
GAIN_LQR_POSITION: float = 0.55        # Gain proportionnel position en mode LQR
GAIN_LQR_VITESSE: float = 0.12         # Gain derive/anticipation vitesse en mode LQR

