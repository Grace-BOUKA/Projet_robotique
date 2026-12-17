"""Module `choisir_joueur.py`.

Regroupe :
- le calcul de la position d'attente / de repli (`position_attente`),
- la selection du joueur qui agit et l'action associee selon les regles du jeu
  (camps, interdiction de double touche, limite de vitesse V_lim, frappe vs defense,
  cas particuliers et fin de partie). Le calcul de cible de suivi est delegue
  en aval a `suivi.py` via `decider.py` afin d'eviter tout double appel.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from config import (
    DELAI_BALLE_BLOQUEE,
    DELAI_PERTE_BALLE,
    DISTANCE_ROBOTS_J1_J2,
    V_LIM,
    Y_ATTENTE_ROBOT,
    ActionJoueur,
    JoueurID,
)


@dataclass
class DecisionJoueurs:
    """Resultat de l'arbitrage pour les deux joueurs dans le repere table (m)."""

    joueur_actif: Optional[JoueurID]
    action_j1: ActionJoueur
    action_j2: ActionJoueur
    cible_j1_table: Tuple[float, float]
    cible_j2_table: Tuple[float, float]
    pause_jeu: bool = False
    relancer_point: bool = False


def position_attente(
    joueur: JoueurID,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
    y_attente_robot: float = Y_ATTENTE_ROBOT,
) -> Tuple[float, float]:
    """Calcule la position d'attente au centre de la zone sure du joueur dans le repere table."""
    if joueur == "J1":
        return 0.0, float(y_attente_robot) - float(d_robot_j1_j2) / 2.0
    if joueur == "J2":
        return 0.0, float(d_robot_j1_j2) / 2.0 - float(y_attente_robot)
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
    partie_terminee: bool = False,
    v_lim: float = V_LIM,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
    y_attente_robot: float = Y_ATTENTE_ROBOT,
    delai_perte_balle: float = DELAI_PERTE_BALLE,
    delai_balle_bloquee: float = DELAI_BALLE_BLOQUEE,
) -> DecisionJoueurs:
    """Determine quel joueur agit, son action et les cibles par defaut dans le repere table."""
    attente_j1 = position_attente("J1", d_robot_j1_j2=d_robot_j1_j2, y_attente_robot=y_attente_robot)
    attente_j2 = position_attente("J2", d_robot_j1_j2=d_robot_j1_j2, y_attente_robot=y_attente_robot)

    if partie_terminee:
        return DecisionJoueurs(
            joueur_actif=None,
            action_j1="FIN_PARTIE",
            action_j2="FIN_PARTIE",
            cible_j1_table=attente_j1,
            cible_j2_table=attente_j2,
            pause_jeu=True,
            relancer_point=False,
        )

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

    if y_balle < 0.0 and dernier_joueur_touche != "J1":
        actif: JoueurID = "J1"
        vitesse_vers_camp = -vy_balle if vy_balle < 0.0 else 0.0
    elif y_balle > 0.0 and dernier_joueur_touche != "J2":
        actif = "J2"
        vitesse_vers_camp = vy_balle if vy_balle > 0.0 else 0.0
    else:
        return DecisionJoueurs(
            joueur_actif=None,
            action_j1="ATTENTE",
            action_j2="ATTENTE",
            cible_j1_table=attente_j1,
            cible_j2_table=attente_j2,
            pause_jeu=False,
            relancer_point=False,
        )

    action_active: ActionJoueur = "DEFENSE" if vitesse_vers_camp > v_lim else "FRAPPE"

    if actif == "J1":
        return DecisionJoueurs(
            joueur_actif="J1",
            action_j1=action_active,
            action_j2="ATTENTE",
            cible_j1_table=attente_j1,
            cible_j2_table=attente_j2,
        )

    return DecisionJoueurs(
        joueur_actif="J2",
        action_j1="ATTENTE",
        action_j2=action_active,
        cible_j1_table=attente_j1,
        cible_j2_table=attente_j2,
    )