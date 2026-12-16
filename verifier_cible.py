"""Module modulaire `verifier_cible.py`.

Responsabilites :
1. Convertir les coordonnees entre le repere table (monde) et le repere local
   de chaque robot (J1, J2).
2. Verifier qu'une cible respecte le camp du joueur et sa zone sure (marge 1 cm,
   >= 3 cm devant les moteurs, exclusion des disques moteurs, cinematique inverse valide).
3. Ramener toute cible hors zone au point sur le plus proche.
4. Fournir les cibles dans le repere attendu par l'equipe CMD ('table' ou 'robot').
"""

from dataclasses import dataclass
import math
from typing import Tuple

from config import (
    DISTANCE_ROBOTS_J1_J2,
    ECART_MOTEURS,
    L1_BRAS,
    L2_AVANT_BRAS,
    MARGE_LIGNE_MEDIANE,
    MARGE_ZONE_SURE,
    PAS_GRILLE_PROJECTION,
    RAYON_EXCLUSION_MOTEUR,
    REPERE_SORTIE_CMD,
    X_LIM_TABLE,
    Y_ATTENTE_ROBOT,
    Y_LIM_TABLE,
    Y_MIN_DEVANT_MOTEURS,
    JoueurID,
    RepereSortie,
)


@dataclass
class ResultatVerification:
    """Detail du controle et de la correction eventuelle d'une cible."""

    joueur: JoueurID
    cible_table: Tuple[float, float]   # Cible finale validee dans le repere table (m)
    cible_robot: Tuple[float, float]   # Cible finale validee dans le repere local du robot (m)
    cible_cmd: Tuple[float, float]     # Cible finale dans le repere attendu par CMD (m)
    etait_valide: bool                 # True si la cible initiale etait deja dans la zone sure
    a_ete_corrigee: bool               # True si la cible a ete projetee vers le point sur le plus proche


def _est_nombre_fini(valeur: object) -> bool:
    """Verifie que `valeur` est un int/float (hors bool) et ni NaN ni inf."""
    if isinstance(valeur, bool):
        return False
    return isinstance(valeur, (int, float)) and math.isfinite(valeur)


# ==============================================================================
# 1. CHANGEMENTS DE BASE : REPERE TABLE (MONDE) <-> REPERE LOCAL ROBOT
# ==============================================================================
def table_vers_robot(
    joueur: JoueurID,
    x_table: float,
    y_table: float,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
) -> Tuple[float, float]:
    """Convertit (x_table, y_table) du repere table vers le repere local de J1 ou J2."""
    if joueur == "J1":
        # J1 : moteurs en (0, -D/2), bras oriente vers +Y
        return float(x_table), float(y_table) + float(d_robot_j1_j2) / 2.0
    if joueur == "J2":
        # J2 : moteurs en (0, +D/2), bras tourne d'un demi-tour (oriente vers -Y)
        return -float(x_table), float(d_robot_j1_j2) / 2.0 - float(y_table)
    raise ValueError(f"Identifiant joueur inconnu : {joueur}")


def robot_vers_table(
    joueur: JoueurID,
    x_robot: float,
    y_robot: float,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
) -> Tuple[float, float]:
    """Convertit (x_robot, y_robot) du repere local de J1 ou J2 vers le repere table."""
    if joueur == "J1":
        return float(x_robot), float(y_robot) - float(d_robot_j1_j2) / 2.0
    if joueur == "J2":
        return -float(x_robot), float(d_robot_j1_j2) / 2.0 - float(y_robot)
    raise ValueError(f"Identifiant joueur inconnu : {joueur}")


# ==============================================================================
# 2. GEOMETRIE DE L'ESPACE ATTEIGNABLE ET DE LA ZONE SURE (REPERE ROBOT)
# ==============================================================================
def point_atteignable_robot(
    x_robot: float,
    y_robot: float,
    l1: float = L1_BRAS,
    l2: float = L2_AVANT_BRAS,
    ecart_moteurs: float = ECART_MOTEURS,
    y_min_moteurs: float = Y_MIN_DEVANT_MOTEURS,
    rayon_exclusion_moteur: float = RAYON_EXCLUSION_MOTEUR,
) -> bool:
    """Teste si (x_robot, y_robot) est geometriquement atteignable par le bras 5 barres.

    Conditions :
    - Etre devant la ligne des moteurs d'au moins `y_min_moteurs` (3 cm).
    - Rester hors du disque d'exclusion autour de chaque moteur (-d/2, 0) et (+d/2, 0).
    - Etre dans la couronne atteignable [|l2 - l1|, l1 + l2] de chacun des deux bras.
    """
    if not (_est_nombre_fini(x_robot) and _est_nombre_fini(y_robot)):
        return False

    if y_robot < y_min_moteurs:
        return False

    half_d = ecart_moteurs / 2.0
    dist_gauche = math.hypot(x_robot + half_d, y_robot)
    dist_droite = math.hypot(x_robot - half_d, y_robot)

    # Exclusion pres des moteurs
    if dist_gauche < rayon_exclusion_moteur or dist_droite < rayon_exclusion_moteur:
        return False

    # Condition geometrique d'existence d'une solution de cinematique inverse (2 cercles)
    r_min = abs(l2 - l1)
    r_max = l1 + l2
    return (r_min <= dist_gauche <= r_max) and (r_min <= dist_droite <= r_max)


def point_dans_zone_sure(
    joueur: JoueurID,
    x_table: float,
    y_table: float,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
    marge_sure: float = MARGE_ZONE_SURE,
    x_lim_table: float = X_LIM_TABLE,
    y_lim_table: float = Y_LIM_TABLE,
    marge_mediane: float = MARGE_LIGNE_MEDIANE,
    l1: float = L1_BRAS,
    l2: float = L2_AVANT_BRAS,
    ecart_moteurs: float = ECART_MOTEURS,
    y_min_moteurs: float = Y_MIN_DEVANT_MOTEURS,
    rayon_exclusion_moteur: float = RAYON_EXCLUSION_MOTEUR,
) -> bool:
    """Verifie qu'un point (repere table) est strictement dans la zone sure du joueur.

    Controle :
    1. Respect du camp (J1 : Y < -marge_mediane, J2 : Y > +marge_mediane) et des bords de table.
    2. Presence dans la zone atteignable avec une marge de securite `marge_sure` (1 cm)
       verifiee sur 8 directions autour du point.
    """
    if not (_est_nombre_fini(x_table) and _est_nombre_fini(y_table)):
        return False

    # Respect strict de la table et du camp du joueur (regle 5 : ne franchit pas Y=0)
    if abs(x_table) > x_lim_table or abs(y_table) > y_lim_table:
        return False
    if joueur == "J1" and y_table > -marge_mediane:
        return False
    if joueur == "J2" and y_table < marge_mediane:
        return False

    x_rob, y_rob = table_vers_robot(joueur, x_table, y_table, d_robot_j1_j2=d_robot_j1_j2)

    # Le centre et 8 points situes a distance `marge_sure` doivent tous etre atteignables
    if not point_atteignable_robot(
        x_rob, y_rob, l1, l2, ecart_moteurs, y_min_moteurs, rayon_exclusion_moteur
    ):
        return False

    for k in range(8):
        angle = k * (math.pi / 4.0)
        dx = marge_sure * math.cos(angle)
        dy = marge_sure * math.sin(angle)
        if not point_atteignable_robot(
            x_rob + dx,
            y_rob + dy,
            l1,
            l2,
            ecart_moteurs,
            y_min_moteurs,
            rayon_exclusion_moteur,
        ):
            return False

    return True


# ==============================================================================
# 3. PROJECTION VERS LE POINT SUR LE PLUS PROCHE & VERIFICATION GLOBALE
# ==============================================================================
def _point_repli_table(
    joueur: JoueurID,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
    y_attente_robot: float = Y_ATTENTE_ROBOT,
) -> Tuple[float, float]:
    """Point de repli sur par defaut (~8 cm devant les moteurs, regle 9)."""
    return robot_vers_table(joueur, 0.0, y_attente_robot, d_robot_j1_j2=d_robot_j1_j2)


def projeter_dans_zone_sure(
    joueur: JoueurID,
    x_table: float,
    y_table: float,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
    marge_sure: float = MARGE_ZONE_SURE,
    x_lim_table: float = X_LIM_TABLE,
    y_lim_table: float = Y_LIM_TABLE,
    marge_mediane: float = MARGE_LIGNE_MEDIANE,
    pas_grille: float = PAS_GRILLE_PROJECTION,
    l1: float = L1_BRAS,
    l2: float = L2_AVANT_BRAS,
    ecart_moteurs: float = ECART_MOTEURS,
    y_min_moteurs: float = Y_MIN_DEVANT_MOTEURS,
    rayon_exclusion_moteur: float = RAYON_EXCLUSION_MOTEUR,
    y_attente_robot: float = Y_ATTENTE_ROBOT,
) -> Tuple[float, float]:
    """Trouve le point de la zone sure le plus proche de (x_table, y_table) (regle 7)."""
    if point_dans_zone_sure(
        joueur,
        x_table,
        y_table,
        d_robot_j1_j2=d_robot_j1_j2,
        marge_sure=marge_sure,
        x_lim_table=x_lim_table,
        y_lim_table=y_lim_table,
        marge_mediane=marge_mediane,
        l1=l1,
        l2=l2,
        ecart_moteurs=ecart_moteurs,
        y_min_moteurs=y_min_moteurs,
        rayon_exclusion_moteur=rayon_exclusion_moteur,
    ):
        return float(x_table), float(y_table)

    repli = _point_repli_table(joueur, d_robot_j1_j2=d_robot_j1_j2, y_attente_robot=y_attente_robot)

    # Si entree NaN/inf, repli immediat vers la position d'attente sure
    if not (_est_nombre_fini(x_table) and _est_nombre_fini(y_table)):
        return repli

    # Recherche du point sur le plus proche dans l'enveloppe du camp du joueur
    y_min = -y_lim_table if joueur == "J1" else marge_mediane
    y_max = -marge_mediane if joueur == "J1" else y_lim_table

    meilleur_point = repli
    meilleure_dist2 = float("inf")

    nx = int(round((2.0 * x_lim_table) / pas_grille))
    ny = int(round((y_max - y_min) / pas_grille))

    for ix in range(nx + 1):
        xc = -x_lim_table + ix * pas_grille
        for iy in range(ny + 1):
            yc = y_min + iy * pas_grille
            d2 = (xc - x_table) ** 2 + (yc - y_table) ** 2
            if d2 >= meilleure_dist2:
                continue
            if point_dans_zone_sure(
                joueur,
                xc,
                yc,
                d_robot_j1_j2=d_robot_j1_j2,
                marge_sure=marge_sure,
                x_lim_table=x_lim_table,
                y_lim_table=y_lim_table,
                marge_mediane=marge_mediane,
                l1=l1,
                l2=l2,
                ecart_moteurs=ecart_moteurs,
                y_min_moteurs=y_min_moteurs,
                rayon_exclusion_moteur=rayon_exclusion_moteur,
            ):
                meilleure_dist2 = d2
                meilleur_point = (xc, yc)

    return meilleur_point


def verifier_cible(
    joueur: JoueurID,
    x_table: float,
    y_table: float,
    d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
    marge_sure: float = MARGE_ZONE_SURE,
    x_lim_table: float = X_LIM_TABLE,
    y_lim_table: float = Y_LIM_TABLE,
    marge_mediane: float = MARGE_LIGNE_MEDIANE,
    repere_sortie: RepereSortie = REPERE_SORTIE_CMD,
    pas_grille: float = PAS_GRILLE_PROJECTION,
    l1: float = L1_BRAS,
    l2: float = L2_AVANT_BRAS,
    ecart_moteurs: float = ECART_MOTEURS,
    y_min_moteurs: float = Y_MIN_DEVANT_MOTEURS,
    rayon_exclusion_moteur: float = RAYON_EXCLUSION_MOTEUR,
    y_attente_robot: float = Y_ATTENTE_ROBOT,
) -> ResultatVerification:
    """Fonction principale du module `verifier_cible.py`.

    Prend une cible souhaitee dans le repere table, garantit qu'elle appartient
    a la zone sure du joueur (projection si hors zone) et retourne le resultat
    dans le repere table, le repere robot, et le repere attendu par CMD.
    """
    valide_initial = point_dans_zone_sure(
        joueur,
        x_table,
        y_table,
        d_robot_j1_j2=d_robot_j1_j2,
        marge_sure=marge_sure,
        x_lim_table=x_lim_table,
        y_lim_table=y_lim_table,
        marge_mediane=marge_mediane,
        l1=l1,
        l2=l2,
        ecart_moteurs=ecart_moteurs,
        y_min_moteurs=y_min_moteurs,
        rayon_exclusion_moteur=rayon_exclusion_moteur,
    )

    if valide_initial:
        x_sur, y_sur = float(x_table), float(y_table)
    else:
        x_sur, y_sur = projeter_dans_zone_sure(
            joueur,
            x_table,
            y_table,
            d_robot_j1_j2=d_robot_j1_j2,
            marge_sure=marge_sure,
            x_lim_table=x_lim_table,
            y_lim_table=y_lim_table,
            marge_mediane=marge_mediane,
            pas_grille=pas_grille,
            l1=l1,
            l2=l2,
            ecart_moteurs=ecart_moteurs,
            y_min_moteurs=y_min_moteurs,
            rayon_exclusion_moteur=rayon_exclusion_moteur,
            y_attente_robot=y_attente_robot,
        )

    x_rob, y_rob = table_vers_robot(joueur, x_sur, y_sur, d_robot_j1_j2=d_robot_j1_j2)
    cible_cmd = (x_sur, y_sur) if repere_sortie == "table" else (x_rob, y_rob)

    return ResultatVerification(
        joueur=joueur,
        cible_table=(x_sur, y_sur),
        cible_robot=(x_rob, y_rob),
        cible_cmd=cible_cmd,
        etait_valide=valide_initial,
        a_ete_corrigee=not valide_initial,
    )


if __name__ == "__main__":
    # Tests rapides autonomes de la brique `verifier_cible.py`
    print("J1 centre zone sure :", verifier_cible("J1", 0.0, -0.11))
    print("J1 hors camp corrige :", verifier_cible("J1", 0.0, 0.05))
    print("J2 hors table corrige :", verifier_cible("J2", 0.12, 0.11))