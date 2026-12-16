"""Module `choisir_joueur.py`.

Regroupe :
- le calcul de la position d'attente / de repli (`position_attente`),
- la selection du joueur qui agit et la cible associee selon les regles du jeu
  (camps, interdiction de double touche, limite de vitesse V_lim, cas particuliers).
"""

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

# ==============================================================================
# VARIABLES GLOBALES CRITIQUES (A SYNCHRONISER AVEC OBS / CMD / REGLES)
# ==============================================================================
DISTANCE_MOTEURS_D: float = 0.38       # Distance D entre milieux des moteurs J1 et J2 (m)
V_LIM: float = 0.30                    # Vitesse limite (m/s) au-dela de laquelle on privilegie la defense
Y_ATTENTE_ROBOT: float = 0.08          # Position d'attente ~8 cm devant les moteurs (repere robot)
DELAI_PERTE_BALLE: float = 1.0         # Duree (s) avant retour en position d'attente si valide == False
DELAI_BALLE_BLOQUEE: float = 2.0       # Duree (s) si balle immobile hors de portee avant relance

JoueurID = Literal["J1", "J2"]
ActionJoueur = Literal["FRAPPE", "DEFENSE", "ATTENTE", "PAUSE"]


@dataclass
class DecisionJoueurs:
    """Resultat de l'arbitrage pour les deux joueurs dans le repere table (m)."""

    joueur_actif: Optional[JoueurID]   # Joueur prioritaire ("J1", "J2", ou None si attente/pause)
    action_j1: ActionJoueur
    action_j2: ActionJoueur
    cible_j1_table: Tuple[float, float]
    cible_j2_table: Tuple[float, float]
    pause_jeu: bool = False
    relancer_point: bool = False


def position_attente(
    joueur: JoueurID,
    d_moteurs: float = DISTANCE_MOTEURS_D,
    y_attente_robot: float = Y_ATTENTE_ROBOT,
) -> Tuple[float, float]:
    """Calcule la position d'attente au centre de la zone sure du joueur dans le repere table.

    Repere local robot :
    - Centre lateral X_robot = 0.0 m
    - Avance devant les moteurs Y_robot = y_attente_robot (~0.08 m)

    Passage au repere table :
    - J1 : x_table = 0.0, y_table = y_attente_robot - D / 2
    - J2 : x_table = 0.0, y_table = D / 2 - y_attente_robot
    """
    if joueur == "J1":
        return 0.0, y_attente_robot - d_moteurs / 2.0
    if joueur == "J2":
        return 0.0, d_moteurs / 2.0 - y_attente_robot
    raise ValueError(f"Identifiant joueur inconnu : {joueur}")


def choisir_joueur(
    balle_valide: bool,
    t: float,
    x_balle: float,
    y_balle: float,
    vx_balle: float,
    vy_balle: float,
    x_pred: float,
    y_pred: float,
    dernier_joueur_touche: Optional[JoueurID] = None,
    temps_non_vue: float = 0.0,
    temps_immobile_hors_portee: float = 0.0,
    v_lim: float = V_LIM,
    d_moteurs: float = DISTANCE_MOTEURS_D,
    y_attente_robot: float = Y_ATTENTE_ROBOT,
    delai_perte_balle: float = DELAI_PERTE_BALLE,
    delai_balle_bloquee: float = DELAI_BALLE_BLOQUEE,
) -> DecisionJoueurs:
    """Determine quel joueur agit, son action (FRAPPE / DEFENSE / ATTENTE) et les cibles brutes."""
    attente_j1 = position_attente("J1", d_moteurs=d_moteurs, y_attente_robot=y_attente_robot)
    attente_j2 = position_attente("J2", d_moteurs=d_moteurs, y_attente_robot=y_attente_robot)

    # Cas particulier : balle bloquee immobile hors de portee pendant plus de 2 s -> relance du point
    if temps_immobile_hors_portee >= delai_balle_bloquee:
        return DecisionJoueurs(
            joueur_actif=None,
            action_j1="ATTENTE",
            action_j2="ATTENTE",
            cible_j1_table=attente_j1,
            cible_j2_table=attente_j2,
            pause_jeu=False,
            relancer_point=True,
        )

    # Cas particulier : balle non vue (valide == False)
    if not balle_valide:
        en_pause = temps_non_vue > delai_perte_balle
        return DecisionJoueurs(
            joueur_actif=None,
            action_j1="PAUSE" if en_pause else "ATTENTE",
            action_j2="PAUSE" if en_pause else "ATTENTE",
            cible_j1_table=attente_j1,
            cible_j2_table=attente_j2,
            pause_jeu=en_pause,
            relancer_point=False,
        )

    # Selection du joueur selon le camp (Y < 0 -> J1 ; Y > 0 -> J2) et interdiction de double touche
    if y_balle < 0.0 and dernier_joueur_touche != "J1":
        actif: JoueurID = "J1"
        inactif: JoueurID = "J2"
        # La balle se dirige vers le camp de J1 lorsque vy_balle < 0
        vitesse_vers_camp = -vy_balle if vy_balle < 0.0 else 0.0
    elif y_balle > 0.0 and dernier_joueur_touche != "J2":
        actif = "J2"
        inactif = "J1"
        # La balle se dirige vers le camp de J2 lorsque vy_balle > 0
        vitesse_vers_camp = vy_balle if vy_balle > 0.0 else 0.0
    else:
        # Balle sur la ligne médiane ou double touche interdite : les deux restent en position d'attente
        return DecisionJoueurs(
            joueur_actif=None,
            action_j1="ATTENTE",
            action_j2="ATTENTE",
            cible_j1_table=attente_j1,
            cible_j2_table=attente_j2,
            pause_jeu=False,
            relancer_point=False,
        )

    # Vitesse limite : au-dela de V_LIM vers le camp, on passe en blocage defensif au lieu de frapper
    action_active: ActionJoueur = "DEFENSE" if vitesse_vers_camp > v_lim else "FRAPPE"
    cible_active = (x_pred, y_pred)

    if actif == "J1":
        return DecisionJoueurs(
            joueur_actif="J1",
            action_j1=action_active,
            action_j2="ATTENTE",
            cible_j1_table=cible_active,
            cible_j2_table=attente_j2,
        )

    return DecisionJoueurs(
        joueur_actif="J2",
        action_j1="ATTENTE",
        action_j2=action_active,
        cible_j1_table=attente_j1,
        cible_j2_table=cible_active,
    )