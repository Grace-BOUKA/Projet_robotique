"""Validation independante par robot (`J1` puis `J2`) sur trajectoire coherente.

Enregistre directement les graphiques dans un dossier a la racine du projet
au lieu d'ouvrir des fenetres interactives avec `plt.show()`.
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    ALGORITHME_SUIVI_ACTIF,
    DISTANCE_ROBOTS_J1_J2,
    HORIZON_PREDICTION,
    RAYON_BALLE,
    X_LIM_TABLE,
)
from decider import Balle, decider, reinitialiser_decision

DOSSIER_SORTIE_GRAPHIQUES = Path(__file__).resolve().parent / "graphes"


def simuler_balle_depuis_camp_adverse(
    joueur_teste: str,
    n_points: int = 500,
    dt: float = 0.01,
) -> list[Balle]:
    """Genere `n_points` mesures coherentes avec la balle partant du camp adverse."""
    if joueur_teste == "J1":
        x, y = 0.025, 0.10
        vx, vy = -0.14, -0.18
    elif joueur_teste == "J2":
        x, y = -0.025, -0.10
        vx, vy = 0.14, 0.36
    else:
        raise ValueError(f"Joueur inconnu : {joueur_teste}")

    x_rebond = X_LIM_TABLE - RAYON_BALLE
    mesures: list[Balle] = []

    for k in range(n_points):
        t = round(k * dt, 4)
        mesures.append(Balle(t=t, x=x, y=y, vx=vx, vy=vy, valide=True))

        x_next = x + vx * dt
        y_next = y + vy * dt

        if x_next > x_rebond:
            x_next = 2.0 * x_rebond - x_next
            vx = -vx
        elif x_next < -x_rebond:
            x_next = -2.0 * x_rebond - x_next
            vx = -vx

        if y_next < -0.145 and vy < 0.0:
            y_next = -0.145
            vy = abs(vy)
        elif y_next > 0.145 and vy > 0.0:
            y_next = 0.145
            vy = -abs(vy)

        x, y = x_next, y_next

    return mesures


def cible_robot_vers_table(joueur: str, x_rob: float, y_rob: float) -> tuple[float, float]:
    """Convertit une cible du repere local du robot vers le repere table."""
    half_d = DISTANCE_ROBOTS_J1_J2 / 2.0
    if joueur == "J1":
        return float(x_rob), float(y_rob) - half_d
    if joueur == "J2":
        return -float(x_rob), half_d - float(y_rob)
    raise ValueError(f"Joueur inconnu : {joueur}")


def executer_test_robot(
    joueur: str,
    mesures: list[Balle],
) -> tuple[list[float], list[float], list[float]]:
    """Execute `decider` independamment pour `joueur` et retourne (t, x_table, y_table)."""
    reinitialiser_decision()
    temps: list[float] = []
    rx_table: list[float] = []
    ry_table: list[float] = []

    for balle in mesures:
        cibles = decider(balle)
        if joueur == "J1":
            xt, yt = cible_robot_vers_table("J1", cibles.j1_x, cibles.j1_y)
        elif joueur == "J2":
            xt, yt = cible_robot_vers_table("J2", cibles.j2_x, cibles.j2_y)
        else:
            raise ValueError(f"Joueur inconnu : {joueur}")
        temps.append(cibles.t)
        rx_table.append(xt)
        ry_table.append(yt)

    return temps, rx_table, ry_table


def interpoler_balle_a_instant(mesures: list[Balle], t_cible: float) -> tuple[float, float]:
    """Interpole lineairement (x, y) de la balle a l'instant `t_cible`."""
    if t_cible <= mesures[0].t:
        return mesures[0].x, mesures[0].y
    if t_cible >= mesures[-1].t:
        return mesures[-1].x, mesures[-1].y

    for i in range(len(mesures) - 1):
        t0, t1 = mesures[i].t, mesures[i + 1].t
        if t0 <= t_cible <= t1:
            if t1 == t0:
                return mesures[i].x, mesures[i].y
            alpha = (t_cible - t0) / (t1 - t0)
            x_interp = mesures[i].x + alpha * (mesures[i + 1].x - mesures[i].x)
            y_interp = mesures[i].y + alpha * (mesures[i + 1].y - mesures[i].y)
            return x_interp, y_interp

    return mesures[-1].x, mesures[-1].y


def enregistrer_analyse_robot(
    joueur: str,
    mesures: list[Balle],
    temps: list[float],
    rx_table: list[float],
    ry_table: list[float],
    dossier_sortie: Path = DOSSIER_SORTIE_GRAPHIQUES,
    algo: str = ALGORITHME_SUIVI_ACTIF,
) -> Path:
    """Enregistre x(t), y(t) et d(t) dans un fichier PNG sans affichage interactif."""
    dossier_sortie.mkdir(parents=True, exist_ok=True)

    bx = [m.x for m in mesures]
    by = [m.y for m in mesures]

    pred_pts = [interpoler_balle_a_instant(mesures, t + HORIZON_PREDICTION) for t in temps]
    bx_pred_ref = [p[0] for p in pred_pts]
    by_pred_ref = [p[1] for p in pred_pts]

    distances = [
        math.hypot(bx_i - rx_i, by_i - ry_i)
        for bx_i, by_i, rx_i, ry_i in zip(bx, by, rx_table, ry_table)
    ]
    idx_min = min(range(len(distances)), key=lambda i: distances[i])
    t_min = temps[idx_min]
    d_min = distances[idx_min]

    print(
        f"[{joueur} | {algo}] Distance min balle <-> cible : {d_min:.4f} m "
        f"a t = {t_min:.2f} s | balle=({bx[idx_min]:.4f}, {by[idx_min]:.4f}) | "
        f"cible=({rx_table[idx_min]:.4f}, {ry_table[idx_min]:.4f})"
    )

    fig, (ax_x, ax_y, ax_d) = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True)

    ax_x.plot(temps, bx, linestyle="--", alpha=0.7, label="Balle x(t)")
    ax_x.plot(
        temps,
        bx_pred_ref,
        linestyle="-.",
        alpha=0.65,
        label=f"Balle x(t + {HORIZON_PREDICTION:.2f}s)",
    )
    ax_x.plot(temps, rx_table, marker=".", markersize=3, label=f"Cible {joueur} x(t)")
    ax_x.axvline(t_min, color="green", linestyle=":", linewidth=1.2, label=f"Rapprochement max (t={t_min:.2f}s)")
    ax_x.set_ylabel("x (m)")
    ax_x.set_title(f"Analyse temporelle {joueur} [{algo}] : Balle vs Cible ({len(mesures)} points)")
    ax_x.grid(True, linestyle=":", alpha=0.6)
    ax_x.legend(loc="best")

    ax_y.plot(temps, by, linestyle="--", alpha=0.7, label="Balle y(t)")
    ax_y.plot(
        temps,
        by_pred_ref,
        linestyle="-.",
        alpha=0.65,
        label=f"Balle y(t + {HORIZON_PREDICTION:.2f}s)",
    )
    ax_y.plot(temps, ry_table, marker=".", markersize=3, label=f"Cible {joueur} y(t)")
    ax_y.axhline(0.0, color="gray", linestyle=":", linewidth=1, label="Ligne mediane y = 0")
    ax_y.axvline(t_min, color="green", linestyle=":", linewidth=1.2)
    ax_y.set_ylabel("y (m)")
    ax_y.grid(True, linestyle=":", alpha=0.6)
    ax_y.legend(loc="best")

    ax_d.plot(temps, distances, color="purple", linewidth=1.5, label="Distance ||P_balle - P_cible|| (m)")
    ax_d.scatter([t_min], [d_min], color="green", zorder=5, label=f"Min: {d_min:.4f} m a t={t_min:.2f}s")
    ax_d.axvline(t_min, color="green", linestyle=":", linewidth=1.2)
    ax_d.set_xlabel("Temps t (s)")
    ax_d.set_ylabel("Distance (m)")
    ax_d.grid(True, linestyle=":", alpha=0.6)
    ax_d.legend(loc="best")

    chemin_sortie = dossier_sortie / f"{joueur}_{algo}.png"
    fig.tight_layout()
    fig.savefig(chemin_sortie, dpi=150)
    plt.close(fig)
    return chemin_sortie


def main() -> None:
    mesures_j1 = simuler_balle_depuis_camp_adverse("J1", n_points=500, dt=0.01)
    t_j1, j1_x_tab, j1_y_tab = executer_test_robot("J1", mesures_j1)
    p1 = enregistrer_analyse_robot("J1", mesures_j1, t_j1, j1_x_tab, j1_y_tab)

    mesures_j2 = simuler_balle_depuis_camp_adverse("J2", n_points=500, dt=0.01)
    t_j2, j2_x_tab, j2_y_tab = executer_test_robot("J2", mesures_j2)
    p2 = enregistrer_analyse_robot("J2", mesures_j2, t_j2, j2_x_tab, j2_y_tab)

    print(f"Graphiques enregistres : {p1} et {p2}")


if __name__ == "__main__":
    main()