"""Module `choisir_joueur.py`.

Regroupe :
- le calcul de la position d'attente / de repli (`position_attente`),
- la selection du joueur qui agit et la cible associee selon les regles du jeu
  (camps, interdiction de double touche, limite de vitesse V_lim, frappe vs defense,
  cas particuliers et fin de partie).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

from config import (
    DELAI_BALLE_BLOQUEE,
    DELAI_PERTE_BALLE,
    DISTANCE_ROBOTS_J1_J2,
    IMPULSION_FRAPPE_X,
    IMPULSION_FRAPPE_Y,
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


def _calculer_cible_action(
    joueur: JoueurID,
    action: ActionJoueur,
    x_pred: float,
    y_pred: float,
    vx_balle: float,
    impulsion_y: float = IMPULSION_FRAPPE_Y,
    impulsion_x: float = IMPULSION_FRAPPE_X,
) -> Tuple[float, float]:
    """Calcule la cible souhaitee dans le repere table selon FRAPPE ou DEFENSE."""
    if action == "DEFENSE":
        # En mode blocage, on se place directement sur la trajectoire predite
        return float(x_pred), float(y_pred)

    # En mode FRAPPE, on ajoute un leger decalage vers le camp adverse (+Y pour J1, -Y pour J2)
    # et un leger biais lateral selon vx_balle ; `verifier_cible` ramenera en zone sure.
    direction_y = 1.0 if joueur == "J1" else -1.0
    x_cible = float(x_pred) + float(impulsion_x) * float(vx_balle)
    y_cible = float(y_pred) + direction_y * float(impulsion_y)
    return x_cible, y_cible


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
    impulsion_frappe_y: float = IMPULSION_FRAPPE_Y,
    impulsion_frappe_x: float = IMPULSION_FRAPPE_X,
) -> DecisionJoueurs:
    """Determine quel joueur agit, son action et les cibles brutes dans le repere table."""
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
    cible_active = _calculer_cible_action(
        joueur=actif,
        action=action_active,
        x_pred=x_pred,
        y_pred=y_pred,
        vx_balle=vx_balle,
        impulsion_y=impulsion_frappe_y,
        impulsion_x=impulsion_frappe_x,
    )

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