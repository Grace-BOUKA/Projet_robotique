"""Module de prediction de trajectoire de la balle (`predire.py`).

Responsabilites :
1. Verifier que l'objet `Balle` recu de la camera (OBS) est visible et numeriquement sain
   (`balle_exploitable`).
2. Predire la position et la vitesse futures de la balle dans le repere table
   (unites SI : metres, m/s, secondes) en prenant en compte les rebonds sur les
   grands cotes de la table et le rayon de la balle.

Toutes les donnees critiques proviennent de `config.py` et sont passees en
parametres par defaut des fonctions afin de rester facilement ajustables avec
les autres equipes ou lors des tests/simulations.
"""

from dataclasses import dataclass
import math

from config import (
    HORIZON_PREDICTION,
    MARGE_VALIDITE,
    NB_PAS_PREDICTION,
    RAYON_BALLE,
    RESTITUTION_X,
    X_LIM_TABLE,
    Y_LIM_TABLE,
)


@dataclass
class Balle:
    """Message d'entree fourni par OBS (camera) a chaque image (~30 Hz), repere table."""

    t: float          # Instant de la mesure (s)
    x: float          # Position X de la balle dans le repere table (m)
    y: float          # Position Y de la balle dans le repere table (m)
    vx: float         # Vitesse VX de la balle dans le repere table (m/s)
    vy: float         # Vitesse VY de la balle dans le repere table (m/s)
    valide: bool      # False si la balle n'est pas vue (cachee par un bras, hors champ)


@dataclass
class PredictionBalle:
    """Resultat de la prediction de trajectoire a l'instant `t_cible = balle.t + horizon`."""

    valide: bool      # False si la balle n'etait pas exploitable ou si les parametres sont invalides
    t_cible: float    # Instant futur estime (s)
    x: float          # Position X predite dans le repere table (m)
    y: float          # Position Y predite dans le repere table (m)
    vx: float         # Vitesse VX estimee apres rebonds lateraux (m/s)
    vy: float         # Vitesse VY estimee (m/s)
    nb_rebonds: int = 0  # Nombre de rebonds sur les grands cotes durant l'horizon


def _est_nombre_fini(valeur: object) -> bool:
    """Verifie que `valeur` est un int/float (hors bool) et ni NaN ni inf."""
    if isinstance(valeur, bool):
        return False
    return isinstance(valeur, (int, float)) and math.isfinite(valeur)


def balle_exploitable(
    balle: Balle,
    x_lim: float = X_LIM_TABLE,
    y_lim: float = Y_LIM_TABLE,
    marge: float = MARGE_VALIDITE,
) -> bool:
    """Verifie si la balle est visible et si ses mesures sont coherentes pour predire.

    Parametres :
    - balle : structure `Balle` issue de l'etape OBS.
    - x_lim, y_lim : demi-dimensions de la table en metres (par defaut issues de `config.py`).
    - marge : tolerance en metres autour de la table pour absorber le bruit camera
      ou une balle juste en bordure.
    """
    # 1. La camera doit voir la balle
    if not balle.valide:
        return False

    # 2. Tous les champs numeriques doivent etre des nombres finis (pas de NaN / inf / None)
    if not (
        _est_nombre_fini(balle.t)
        and _est_nombre_fini(balle.x)
        and _est_nombre_fini(balle.y)
        and _est_nombre_fini(balle.vx)
        and _est_nombre_fini(balle.vy)
    ):
        return False

    # 3. La position doit rester dans une enveloppe raisonnable autour de la table
    if abs(balle.x) > x_lim + marge or abs(balle.y) > y_lim + marge:
        return False

    return True


def predire(
    balle: Balle,
    horizon: float = HORIZON_PREDICTION,
    n_pas: int = NB_PAS_PREDICTION,
    x_bord: float = X_LIM_TABLE,
    rayon_balle: float = RAYON_BALLE,
    restitution_x: float = RESTITUTION_X,
    x_lim_table: float = X_LIM_TABLE,
    y_lim_table: float = Y_LIM_TABLE,
    marge_validite: float = MARGE_VALIDITE,
) -> PredictionBalle:
    """Predit l'etat futur de la balle apres `horizon` secondes avec rebonds lateraux.

    Modele :
    - Integration pas a pas de l'equation horaire a vitesse constante :
          x <- x + vx * dt
          y <- y + vy * dt
    - Rebond symetrique sur les grands cotes (`X = +/- x_rebond`), ou `x_rebond` tient
      compte du rayon de la balle (`x_bord - rayon_balle`).
    """
    # Valeurs de repli sures si les entrees ne sont pas exploitables
    t_safe = float(balle.t) if _est_nombre_fini(balle.t) else 0.0
    x_safe = float(balle.x) if _est_nombre_fini(balle.x) else 0.0
    y_safe = float(balle.y) if _est_nombre_fini(balle.y) else 0.0

    # Garde d'entree : bloquer toute prediction si la balle ou l'horizon est invalide
    if (
        not balle_exploitable(balle, x_lim=x_lim_table, y_lim=y_lim_table, marge=marge_validite)
        or not _est_nombre_fini(horizon)
        or horizon <= 0.0
        or not isinstance(n_pas, int)
        or isinstance(n_pas, bool)
        or n_pas <= 0
    ):
        return PredictionBalle(
            valide=False,
            t_cible=t_safe,
            x=x_safe,
            y=y_safe,
            vx=0.0,
            vy=0.0,
            nb_rebonds=0,
        )

    # Position limite du centre de la balle lors du contact contre un grand cote
    x_rebond = max(0.0, float(x_bord) - max(0.0, float(rayon_balle)))
    dt = float(horizon) / n_pas

    x = float(balle.x)
    y = float(balle.y)
    vx = float(balle.vx)
    vy = float(balle.vy)
    rebonds = 0

    for _ in range(n_pas):
        # Avancement sur un sous-pas de temps dt
        x += vx * dt
        y += vy * dt

        # Rebond sur le grand cote droit (+x_rebond)
        if x > x_rebond:
            x = 2.0 * x_rebond - x
            vx = -vx * float(restitution_x)
            rebonds += 1

        # Rebond sur le grand cote gauche (-x_rebond)
        elif x < -x_rebond:
            x = -2.0 * x_rebond - x
            vx = -vx * float(restitution_x)
            rebonds += 1

    return PredictionBalle(
        valide=True,
        t_cible=float(balle.t) + float(horizon),
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        nb_rebonds=rebonds,
    )


if __name__ == "__main__":
    # Tests rapides autonomes de la brique `predire.py`
    balle_test = Balle(t=1.0, x=0.04, y=-0.08, vx=0.25, vy=0.15, valide=True)
    print("Prediction valide :", predire(balle_test))

    balle_cachee = Balle(t=1.03, x=0.04, y=-0.08, vx=0.25, vy=0.15, valide=False)
    print("Balle non vue :", predire(balle_cachee))