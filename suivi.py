"""Module de suivi de trajectoire (`suivi.py`).

Fournit une interface unique `calculer_cible_suivi(...)` pilotee par la
variable globale `ALGORITHME_SUIVI_ACTIF` dans `config.py` :
- `"HEURISTIQUE"`     : calcul direct par impulsion (FRAPPE) ou interception (DEFENSE)
- `"MPC"`             : optimisation quadratique projetee sur un horizon de N pas
                        avec lissage des variations de cible et bornes de camp/table
- `"SUIVI_PREDICTIF"` : poursuite predictive guidee avec limitation de vitesse de cible
- `"LQR"`             : loi de commande quadratique lineaire (position + anticipation)
"""

import math
from typing import Tuple

from config import (
    ALGORITHME_SUIVI_ACTIF,
    DT_SUIVI,
    GAIN_LQR_POSITION,
    GAIN_LQR_VITESSE,
    GAIN_SUIVI_PREDICTIF,
    HORIZON_SUIVI_PAS,
    IMPULSION_FRAPPE_X,
    IMPULSION_FRAPPE_Y,
    MARGE_LIGNE_MEDIANE,
    POIDS_EFFORT_VITESSE,
    POIDS_LISSAGE_COMMANDE,
    POIDS_SUIVI_CIBLE,
    VITESSE_MAX_CIBLE,
    X_LIM_TABLE,
    Y_LIM_TABLE,
    ActionJoueur,
    AlgorithmeSuivi,
    JoueurID,
)


def _borne_camp_table(
    joueur: JoueurID,
    x: float,
    y: float,
    x_lim: float = X_LIM_TABLE,
    y_lim: float = Y_LIM_TABLE,
    marge_mediane: float = MARGE_LIGNE_MEDIANE,
) -> Tuple[float, float]:
    """Borne une cible dans la table et dans le camp strict du joueur."""
    xb = max(-x_lim, min(x_lim, float(x)))
    if joueur == "J1":
        yb = max(-y_lim, min(-marge_mediane, float(y)))
    else:
        yb = max(marge_mediane, min(y_lim, float(y)))
    return xb, yb


def cible_reference_action(
    joueur: JoueurID,
    action: ActionJoueur,
    x_pred: float,
    y_pred: float,
    vx_balle: float,
    impulsion_y: float = IMPULSION_FRAPPE_Y,
    impulsion_x: float = IMPULSION_FRAPPE_X,
) -> Tuple[float, float]:
    """Calcule la cible de reference souhaitee selon l'action (`DEFENSE` ou `FRAPPE`)."""
    if action == "DEFENSE":
        return float(x_pred), float(y_pred)

    direction_y = 1.0 if joueur == "J1" else -1.0
    x_ref = float(x_pred) + float(impulsion_x) * float(vx_balle)
    y_ref = float(y_pred) + direction_y * float(impulsion_y)
    return x_ref, y_ref


def _suivi_heuristique(
    joueur: JoueurID,
    action: ActionJoueur,
    x_pred: float,
    y_pred: float,
    vx_balle: float,
) -> Tuple[float, float]:
    """Mode HEURISTIQUE : cible brute d'action bornee au camp."""
    xr, yr = cible_reference_action(joueur, action, x_pred, y_pred, vx_balle)
    return _borne_camp_table(joueur, xr, yr)


def _suivi_mpc(
    joueur: JoueurID,
    action: ActionJoueur,
    x_courant: float,
    y_courant: float,
    x_pred: float,
    y_pred: float,
    vx_balle: float,
    vy_balle: float,
    horizon_pas: int = HORIZON_SUIVI_PAS,
    dt: float = DT_SUIVI,
    q_suivi: float = POIDS_SUIVI_CIBLE,
    r_delta: float = POIDS_LISSAGE_COMMANDE,
    r_vel: float = POIDS_EFFORT_VITESSE,
    v_max: float = VITESSE_MAX_CIBLE,
) -> Tuple[float, float]:
    """Mode MPC : optimise une trajectoire de cible sur `horizon_pas` sous contraintes."""
    xr_base, yr_base = cible_reference_action(joueur, action, x_pred, y_pred, vx_balle)
    du_max = max(1e-4, v_max * dt)

    def _optimiser_axe(
        p0: float,
        p_ref_fin: float,
        v_balle_axe: float,
        p_min: float,
        p_max: float,
    ) -> float:
        refs = []
        for k in range(1, horizon_pas + 1):
            alpha = k / max(1, horizon_pas)
            rk = p0 + alpha * ((p_ref_fin + 0.15 * v_balle_axe * (k * dt)) - p0)
            refs.append(max(p_min, min(p_max, rk)))

        meilleur_p1 = max(p_min, min(p_max, p0))
        meilleur_cout = float("inf")

        n_samples = 41
        for i in range(n_samples):
            du0 = -du_max + (2.0 * du_max) * i / (n_samples - 1)
            p_curr = max(p_min, min(p_max, p0 + du0))
            du_prev = p_curr - p0

            v0 = du0 / max(1e-6, dt)
            cout = (
                q_suivi * ((p_curr - refs[0]) ** 2)
                + r_delta * ((du0 - 0.0) ** 2)
                + r_vel * ((v0 / max(1e-6, v_max)) ** 2)
            )

            for k in range(1, horizon_pas):
                cible_k = refs[k]
                du_k = max(-du_max, min(du_max, 0.5 * (cible_k - p_curr)))
                p_next = max(p_min, min(p_max, p_curr + du_k))
                du_eff = p_next - p_curr
                vk = du_eff / max(1e-6, dt)
                cout += (0.85**k) * (
                    q_suivi * ((p_next - cible_k) ** 2)
                    + r_delta * ((du_eff - du_prev) ** 2)
                    + r_vel * ((vk / max(1e-6, v_max)) ** 2)
                )
                du_prev = du_eff
                p_curr = p_next

            if cout < meilleur_cout:
                meilleur_cout = cout
                meilleur_p1 = max(p_min, min(p_max, p0 + du0))

        return meilleur_p1

    if joueur == "J1":
        y_min, y_max = -Y_LIM_TABLE, -MARGE_LIGNE_MEDIANE
    else:
        y_min, y_max = MARGE_LIGNE_MEDIANE, Y_LIM_TABLE

    x_mpc = _optimiser_axe(x_courant, xr_base, vx_balle, -X_LIM_TABLE, X_LIM_TABLE)
    y_mpc = _optimiser_axe(y_courant, yr_base, vy_balle, y_min, y_max)
    return _borne_camp_table(joueur, x_mpc, y_mpc)


def _suivi_predictif(
    joueur: JoueurID,
    action: ActionJoueur,
    x_courant: float,
    y_courant: float,
    x_pred: float,
    y_pred: float,
    vx_balle: float,
    dt: float = DT_SUIVI,
    gain: float = GAIN_SUIVI_PREDICTIF,
    v_max: float = VITESSE_MAX_CIBLE,
) -> Tuple[float, float]:
    """Mode SUIVI_PREDICTIF : poursuite guidee avec limitation de vitesse."""
    xr, yr = cible_reference_action(joueur, action, x_pred, y_pred, vx_balle)
    xr, yr = _borne_camp_table(joueur, xr, yr)

    dx = gain * (xr - x_courant)
    dy = gain * (yr - y_courant)
    max_step = max(1e-4, v_max * dt)
    dist = math.hypot(dx, dy)
    if dist > max_step and dist > 0.0:
        scale = max_step / dist
        dx *= scale
        dy *= scale

    return _borne_camp_table(joueur, x_courant + dx, y_courant + dy)


def _suivi_lqr(
    joueur: JoueurID,
    action: ActionJoueur,
    x_courant: float,
    y_courant: float,
    x_pred: float,
    y_pred: float,
    vx_balle: float,
    vy_balle: float,
    dt: float = DT_SUIVI,
    kp: float = GAIN_LQR_POSITION,
    kv: float = GAIN_LQR_VITESSE,
) -> Tuple[float, float]:
    """Mode LQR : commande lineaire avec terme d'anticipation de vitesse."""
    xr, yr = cible_reference_action(joueur, action, x_pred, y_pred, vx_balle)
    ux = kp * (xr - x_courant) + kv * vx_balle
    uy = kp * (yr - y_courant) + kv * vy_balle
    return _borne_camp_table(joueur, x_courant + ux * dt, y_courant + uy * dt)


def calculer_cible_suivi(
    joueur: JoueurID,
    action: ActionJoueur,
    x_courant: float,
    y_courant: float,
    x_pred: float,
    y_pred: float,
    vx_balle: float,
    vy_balle: float,
    algorithme: AlgorithmeSuivi = ALGORITHME_SUIVI_ACTIF,
) -> Tuple[float, float]:
    """Point d'entree unique pour calculer la cible du joueur actif selon `algorithme`."""
    if action not in ("FRAPPE", "DEFENSE"):
        return float(x_courant), float(y_courant)

    if algorithme == "HEURISTIQUE":
        return _suivi_heuristique(joueur, action, x_pred, y_pred, vx_balle)
    if algorithme == "MPC":
        return _suivi_mpc(
            joueur, action, x_courant, y_courant, x_pred, y_pred, vx_balle, vy_balle
        )
    if algorithme == "SUIVI_PREDICTIF":
        return _suivi_predictif(
            joueur, action, x_courant, y_courant, x_pred, y_pred, vx_balle
        )
    if algorithme == "LQR":
        return _suivi_lqr(
            joueur, action, x_courant, y_courant, x_pred, y_pred, vx_balle, vy_balle
        )

    raise ValueError(f"Algorithme de suivi inconnu : {algorithme}")