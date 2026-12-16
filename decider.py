"""Orchestrateur principal de la prise de decision (`decider.py`).

Expose :
- La dataclass `Cibles` (contrat de sortie vers l'equipe CMD).
- La classe `DecideurJeu` qui maintient l'etat temporel entre deux images camera
  (duree de perte de balle, balle bloquee, anti-double touche, derniere cible).
- La fonction `decider(balle: Balle) -> Cibles` conforme au document de cadrage.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

from choisir_joueur import choisir_joueur, position_attente
from config import (
    DELAI_BALLE_BLOQUEE,
    DELAI_PERTE_BALLE,
    DISTANCE_MOTEURS_D,
    HORIZON_PREDICTION,
    MARGE_LIGNE_MEDIANE,
    MARGE_VALIDITE,
    MARGE_ZONE_SURE,
    NB_PAS_PREDICTION,
    RAYON_BALLE,
    REPERE_SORTIE_CMD,
    RESTITUTION_X,
    RepereSortie,
    V_LIM,
    X_LIM_TABLE,
    Y_ATTENTE_ROBOT,
    Y_LIM_TABLE,
    JoueurID,
)
from predire import Balle, _est_nombre_fini, balle_exploitable, predire
from verifier_cible import verifier_cible

# Seuil de vitesse (m/s) en dessous duquel la balle est consideree comme quasi immobile
VITESSE_IMMOBILE_SEUIL: float = 0.02
# Distance (m) au pointe cible en dessous de laquelle on considere que le joueur a touche la balle
DISTANCE_TOUCHE_SEUIL: float = 0.025


@dataclass
class Cibles:
    """Message de sortie envoye par la prise de decision vers l'equipe CMD."""

    t: float          # Instant de la mesure qui a servi a decider (s)
    j1_x: float       # Cible PJ1 de la pointe du joueur J1 (m)
    j1_y: float       # Cible PJ1 de la pointe du joueur J1 (m)
    j2_x: float       # Cible PJ2 de la pointe du joueur J2 (m)
    j2_y: float       # Cible PJ2 de la pointe du joueur J2 (m)


@dataclass
class EtatJeu:
    """Memoire interne conservee d'une image camera a la suivante."""

    dernier_t: Optional[float] = None
    dernier_joueur_touche: Optional[JoueurID] = None
    temps_non_vue: float = 0.0
    temps_immobile_hors_portee: float = 0.0
    derniere_cible_j1_table: Optional[Tuple[float, float]] = None
    derniere_cible_j2_table: Optional[Tuple[float, float]] = None
    derniere_cibles_cmd: Optional[Cibles] = None


class DecideurJeu:
    """Machine a etats encapsulant la chaine : predire -> choisir_joueur -> verifier_cible."""

    def __init__(
        self,
        d_moteurs: float = DISTANCE_MOTEURS_D,
        x_lim_table: float = X_LIM_TABLE,
        y_lim_table: float = Y_LIM_TABLE,
        rayon_balle: float = RAYON_BALLE,
        marge_validite: float = MARGE_VALIDITE,
        horizon_prediction: float = HORIZON_PREDICTION,
        n_pas_prediction: int = NB_PAS_PREDICTION,
        restitution_x: float = RESTITUTION_X,
        v_lim: float = V_LIM,
        y_attente_robot: float = Y_ATTENTE_ROBOT,
        delai_perte_balle: float = DELAI_PERTE_BALLE,
        delai_balle_bloquee: float = DELAI_BALLE_BLOQUEE,
        marge_zone_sure: float = MARGE_ZONE_SURE,
        marge_ligne_mediane: float = MARGE_LIGNE_MEDIANE,
        repere_sortie: RepereSortie = REPERE_SORTIE_CMD,
    ) -> None:
        self.d_moteurs = d_moteurs
        self.x_lim_table = x_lim_table
        self.y_lim_table = y_lim_table
        self.rayon_balle = rayon_balle
        self.marge_validite = marge_validite
        self.horizon_prediction = horizon_prediction
        self.n_pas_prediction = n_pas_prediction
        self.restitution_x = restitution_x
        self.v_lim = v_lim
        self.y_attente_robot = y_attente_robot
        self.delai_perte_balle = delai_perte_balle
        self.delai_balle_bloquee = delai_balle_bloquee
        self.marge_zone_sure = marge_zone_sure
        self.marge_ligne_mediane = marge_ligne_mediane
        self.repere_sortie = repere_sortie

        self.etat = EtatJeu()
        self.reinitialiser()

    def reinitialiser(self) -> None:
        """Remet a zero l'etat de jeu (debut de point ou engagement)."""
        att_j1 = position_attente("J1", d_moteurs=self.d_moteurs, y_attente_robot=self.y_attente_robot)
        att_j2 = position_attente("J2", d_moteurs=self.d_moteurs, y_attente_robot=self.y_attente_robot)

        verif_j1 = verifier_cible(
            "J1",
            att_j1[0],
            att_j1[1],
            d_moteurs=self.d_moteurs,
            marge_sure=self.marge_zone_sure,
            x_lim_table=self.x_lim_table,
            y_lim_table=self.y_lim_table,
            marge_mediane=self.marge_ligne_mediane,
            repere_sortie=self.repere_sortie,
        )
        verif_j2 = verifier_cible(
            "J2",
            att_j2[0],
            att_j2[1],
            d_moteurs=self.d_moteurs,
            marge_sure=self.marge_zone_sure,
            x_lim_table=self.x_lim_table,
            y_lim_table=self.y_lim_table,
            marge_mediane=self.marge_ligne_mediane,
            repere_sortie=self.repere_sortie,
        )

        self.etat = EtatJeu(
            dernier_t=None,
            dernier_joueur_touche=None,
            temps_non_vue=0.0,
            temps_immobile_hors_portee=0.0,
            derniere_cible_j1_table=verif_j1.cible_table,
            derniere_cible_j2_table=verif_j2.cible_table,
            derniere_cibles_cmd=Cibles(
                t=0.0,
                j1_x=verif_j1.cible_cmd[0],
                j1_y=verif_j1.cible_cmd[1],
                j2_x=verif_j2.cible_cmd[0],
                j2_y=verif_j2.cible_cmd[1],
            ),
        )

    def _calculer_dt(self, t_courant: float) -> float:
        """Calcule l'intervalle de temps ecoule depuis l'image precedente (>= 0)."""
        if self.etat.dernier_t is None or not _est_nombre_fini(t_courant):
            return 0.0
        dt = float(t_courant) - self.etat.dernier_t
        return dt if dt > 0.0 else 0.0

    def _mettre_a_jour_touches_et_blocage(self, balle: Balle, dt: float) -> None:
        """Met a jour le compteur d'immobilite et la detection de double touche."""
        # 1. Reinitialiser le droit de touche des que la balle franchit la ligne mediane (Y=0)
        if self.etat.dernier_joueur_touche == "J1" and balle.y > self.marge_ligne_mediane:
            self.etat.dernier_joueur_touche = None
        elif self.etat.dernier_joueur_touche == "J2" and balle.y < -self.marge_ligne_mediane:
            self.etat.dernier_joueur_touche = None

        # 2. Detection d'une touche probable (balle proche de la cible active et repartant vers l'autre camp)
        if self.etat.derniere_cible_j1_table is not None and balle.y < 0.0 and balle.vy > 0.05:
            d1 = math.hypot(
                balle.x - self.etat.derniere_cible_j1_table[0],
                balle.y - self.etat.derniere_cible_j1_table[1],
            )
            if d1 <= DISTANCE_TOUCHE_SEUIL:
                self.etat.dernier_joueur_touche = "J1"

        if self.etat.derniere_cible_j2_table is not None and balle.y > 0.0 and balle.vy < -0.05:
            d2 = math.hypot(
                balle.x - self.etat.derniere_cible_j2_table[0],
                balle.y - self.etat.derniere_cible_j2_table[1],
            )
            if d2 <= DISTANCE_TOUCHE_SEUIL:
                self.etat.dernier_joueur_touche = "J2"

        # 3. Suivi d'une balle immobile hors de portee (regle 14 : relance apres 2 s)
        vitesse = math.hypot(balle.vx, balle.vy)
        hors_portee_j1 = math.hypot(
            balle.x - (self.etat.derniere_cible_j1_table[0] if self.etat.derniere_cible_j1_table else 0.0),
            balle.y - (self.etat.derniere_cible_j1_table[1] if self.etat.derniere_cible_j1_table else -0.11),
        ) > DISTANCE_TOUCHE_SEUIL
        hors_portee_j2 = math.hypot(
            balle.x - (self.etat.derniere_cible_j2_table[0] if self.etat.derniere_cible_j2_table else 0.0),
            balle.y - (self.etat.derniere_cible_j2_table[1] if self.etat.derniere_cible_j2_table else 0.11),
        ) > DISTANCE_TOUCHE_SEUIL

        if vitesse < VITESSE_IMMOBILE_SEUIL and hors_portee_j1 and hors_portee_j2:
            self.etat.temps_immobile_hors_portee += dt
        else:
            self.etat.temps_immobile_hors_portee = 0.0

    def step(self, balle: Balle) -> Cibles:
        """Execute un cycle complet de decision pour une mesure `Balle`."""
        t_mesure = float(balle.t) if _est_nombre_fini(balle.t) else (self.etat.dernier_t or 0.0)
        dt = self._calculer_dt(t_mesure)
        self.etat.dernier_t = t_mesure

        exploitable = balle_exploitable(
            balle,
            x_lim=self.x_lim_table,
            y_lim=self.y_lim_table,
            marge=self.marge_validite,
        )

        # Regle 15 : balle non vue (valide == False) -> garder la derniere cible pendant <= 1 s
        if not exploitable:
            self.etat.temps_non_vue += dt
            if self.etat.temps_non_vue <= self.delai_perte_balle and self.etat.derniere_cibles_cmd is not None:
                return Cibles(
                    t=t_mesure,
                    j1_x=self.etat.derniere_cibles_cmd.j1_x,
                    j1_y=self.etat.derniere_cibles_cmd.j1_y,
                    j2_x=self.etat.derniere_cibles_cmd.j2_x,
                    j2_y=self.etat.derniere_cibles_cmd.j2_y,
                )

            # Au-dela de 1 s sans balle : retour en position d'attente et mise en pause
            decision_pause = choisir_joueur(
                balle_valide=False,
                t=t_mesure,
                x_balle=0.0,
                y_balle=0.0,
                vx_balle=0.0,
                vy_balle=0.0,
                x_pred=0.0,
                y_pred=0.0,
                temps_non_vue=self.etat.temps_non_vue,
                d_moteurs=self.d_moteurs,
                y_attente_robot=self.y_attente_robot,
                delai_perte_balle=self.delai_perte_balle,
            )
            cible_j1_brute = decision_pause.cible_j1_table
            cible_j2_brute = decision_pause.cible_j2_table
        else:
            # La balle est visible et valide
            self.etat.temps_non_vue = 0.0
            self._mettre_a_jour_touches_et_blocage(balle, dt)

            # Etape 1 : Prediction de trajectoire
            prediction = predire(
                balle,
                horizon=self.horizon_prediction,
                n_pas=self.n_pas_prediction,
                x_bord=self.x_lim_table,
                rayon_balle=self.rayon_balle,
                restitution_x=self.restitution_x,
                x_lim_table=self.x_lim_table,
                y_lim_table=self.y_lim_table,
                marge_validite=self.marge_validite,
            )

            # Etape 2 : Choix du joueur actif et calcul des cibles brutes (repere table)
            decision = choisir_joueur(
                balle_valide=prediction.valide,
                t=t_mesure,
                x_balle=balle.x,
                y_balle=balle.y,
                vx_balle=balle.vx,
                vy_balle=balle.vy,
                x_pred=prediction.x,
                y_pred=prediction.y,
                dernier_joueur_touche=self.etat.dernier_joueur_touche,
                temps_non_vue=0.0,
                temps_immobile_hors_portee=self.etat.temps_immobile_hors_portee,
                v_lim=self.v_lim,
                d_moteurs=self.d_moteurs,
                y_attente_robot=self.y_attente_robot,
                delai_perte_balle=self.delai_perte_balle,
                delai_balle_bloquee=self.delai_balle_bloquee,
            )

            if decision.relancer_point:
                self.etat.dernier_joueur_touche = None
                self.etat.temps_immobile_hors_portee = 0.0

            cible_j1_brute = decision.cible_j1_table
            cible_j2_brute = decision.cible_j2_table

        # Etape 3 : Verification stricte de zone sure et conversion vers le repere CMD
        verif_j1 = verifier_cible(
            "J1",
            cible_j1_brute[0],
            cible_j1_brute[1],
            d_moteurs=self.d_moteurs,
            marge_sure=self.marge_zone_sure,
            x_lim_table=self.x_lim_table,
            y_lim_table=self.y_lim_table,
            marge_mediane=self.marge_ligne_mediane,
            repere_sortie=self.repere_sortie,
        )
        verif_j2 = verifier_cible(
            "J2",
            cible_j2_brute[0],
            cible_j2_brute[1],
            d_moteurs=self.d_moteurs,
            marge_sure=self.marge_zone_sure,
            x_lim_table=self.x_lim_table,
            y_lim_table=self.y_lim_table,
            marge_mediane=self.marge_ligne_mediane,
            repere_sortie=self.repere_sortie,
        )

        cibles_sortie = Cibles(
            t=t_mesure,
            j1_x=verif_j1.cible_cmd[0],
            j1_y=verif_j1.cible_cmd[1],
            j2_x=verif_j2.cible_cmd[0],
            j2_y=verif_j2.cible_cmd[1],
        )

        self.etat.derniere_cible_j1_table = verif_j1.cible_table
        self.etat.derniere_cible_j2_table = verif_j2.cible_table
        self.etat.derniere_cibles_cmd = cibles_sortie
        return cibles_sortie


# Instance globale par defaut pour respecter directement la signature `decider(balle: Balle) -> Cibles`
_DECIDEUR_GLOBAL = DecideurJeu()


def reinitialiser_decision() -> None:
    """Reinitialise l'instance globale (a appeler avant chaque nouveau point ou test)."""
    _DECIDEUR_GLOBAL.reinitialiser()


def decider(balle: Balle) -> Cibles:
    """Point d'entree officiel appele a chaque image camera : `decider(balle: Balle) -> Cibles`."""
    return _DECIDEUR_GLOBAL.step(balle)


if __name__ == "__main__":
    # Scenario de test complet bout-en-bout
    reinitialiser_decision()

    # 1. Balle dans le camp de J1 se dirigeant vers J1 a vitesse moderee (frappe)
    b1 = Balle(t=0.033, x=0.02, y=-0.09, vx=-0.10, vy=-0.20, valide=True)
    print("Cycle 1 (J1 agit, J2 attend) :", decider(b1))

    # 2. Balle temporairement cachee (< 1 s) -> maintien de la derniere cible
    b2 = Balle(t=0.200, x=0.0, y=0.0, vx=0.0, vy=0.0, valide=False)
    print("Cycle 2 (balle cachee < 1s)   :", decider(b2))

    # 3. Balle cachee > 1 s -> retour en position d'attente / pause
    b3 = Balle(t=1.300, x=0.0, y=0.0, vx=0.0, vy=0.0, valide=False)
    print("Cycle 3 (balle cachee > 1s)   :", decider(b3))