"""Orchestrateur principal de la prise de decision (`decider.py`).

Expose :
- La dataclass `Cibles` (contrat de sortie vers l'equipe CMD).
- La classe `DecideurJeu` qui maintient l'etat temporel et le score entre
  deux images camera (duree de perte de balle, balle bloquee, anti-double touche,
  points jusqu'a 5, derniere cible).
- La fonction `decider(balle: Balle) -> Cibles` conforme au document de cadrage.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

from choisir_joueur import choisir_joueur, position_attente
from config import (
    ALGORITHME_SUIVI_ACTIF,
    DELAI_BALLE_BLOQUEE,
    DELAI_PERTE_BALLE,
    DISTANCE_ROBOTS_J1_J2,
    DISTANCE_TOUCHE_SEUIL,
    DT_MIN_MAJ_CIBLE,
    HORIZON_PREDICTION,
    IMPULSION_FRAPPE_X,
    IMPULSION_FRAPPE_Y,
    MARGE_LIGNE_MEDIANE,
    MARGE_VALIDITE,
    MARGE_ZONE_SURE,
    NB_PAS_PREDICTION,
    RAYON_BALLE,
    REPERE_SORTIE_CMD,
    RESTITUTION_X,
    SCORE_VICTOIRE,
    SEUIL_DEPLACEMENT_CIBLE,
    VITESSE_IMMOBILE_SEUIL,
    V_LIM,
    X_LIM_TABLE,
    Y_ATTENTE_ROBOT,
    Y_LIM_TABLE,
    ActionJoueur,
    AlgorithmeSuivi,
    JoueurID,
    RepereSortie,
)
from predire import Balle, _est_nombre_fini, balle_exploitable, predire
from suivi import calculer_cible_suivi
from verifier_cible import verifier_cible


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
    score_j1: int = 0
    score_j2: int = 0
    partie_terminee: bool = False
    point_deja_compte: bool = False
    derniere_cible_j1_table: Optional[Tuple[float, float]] = None
    derniere_cible_j2_table: Optional[Tuple[float, float]] = None
    derniere_cibles_cmd: Optional[Cibles] = None
    dernier_t_envoi_cible: Optional[float] = None
    derniere_action_j1: Optional[ActionJoueur] = None
    derniere_action_j2: Optional[ActionJoueur] = None


class DecideurJeu:
    """Machine a etats encapsulant : predire -> choisir_joueur -> suivre -> verifier_cible."""

    def __init__(
        self,
        d_robot_j1_j2: float = DISTANCE_ROBOTS_J1_J2,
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
        score_victoire: int = SCORE_VICTOIRE,
        impulsion_frappe_y: float = IMPULSION_FRAPPE_Y,
        impulsion_frappe_x: float = IMPULSION_FRAPPE_X,
        dt_min_maj_cible: float = DT_MIN_MAJ_CIBLE,
        seuil_deplacement_cible: float = SEUIL_DEPLACEMENT_CIBLE,
        algorithme_suivi: AlgorithmeSuivi = ALGORITHME_SUIVI_ACTIF,
    ) -> None:
        self.d_robot_j1_j2 = d_robot_j1_j2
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
        self.score_victoire = score_victoire
        self.impulsion_frappe_y = impulsion_frappe_y
        self.impulsion_frappe_x = impulsion_frappe_x
        self.dt_min_maj_cible = dt_min_maj_cible
        self.seuil_deplacement_cible = seuil_deplacement_cible
        self.algorithme_suivi = algorithme_suivi

        self.etat = EtatJeu()
        self.reinitialiser_partie()

    def _cibles_attente_cmd(
        self,
        t_mesure: float,
    ) -> Tuple[Cibles, Tuple[float, float], Tuple[float, float]]:
        """Calcule les cibles d'attente securisees pour J1 et J2."""
        att_j1 = position_attente(
            "J1", d_robot_j1_j2=self.d_robot_j1_j2, y_attente_robot=self.y_attente_robot
        )
        att_j2 = position_attente(
            "J2", d_robot_j1_j2=self.d_robot_j1_j2, y_attente_robot=self.y_attente_robot
        )

        verif_j1 = verifier_cible(
            "J1",
            att_j1[0],
            att_j1[1],
            d_robot_j1_j2=self.d_robot_j1_j2,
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
            d_robot_j1_j2=self.d_robot_j1_j2,
            marge_sure=self.marge_zone_sure,
            x_lim_table=self.x_lim_table,
            y_lim_table=self.y_lim_table,
            marge_mediane=self.marge_ligne_mediane,
            repere_sortie=self.repere_sortie,
        )

        cibles = Cibles(
            t=t_mesure,
            j1_x=verif_j1.cible_cmd[0],
            j1_y=verif_j1.cible_cmd[1],
            j2_x=verif_j2.cible_cmd[0],
            j2_y=verif_j2.cible_cmd[1],
        )
        return cibles, verif_j1.cible_table, verif_j2.cible_table

    def reinitialiser_point(self) -> None:
        """Remet a zero l'etat d'un point tout en conservant le score courant."""
        cibles_att, t_j1, t_j2 = self._cibles_attente_cmd(self.etat.dernier_t or 0.0)
        self.etat.dernier_joueur_touche = None
        self.etat.temps_non_vue = 0.0
        self.etat.temps_immobile_hors_portee = 0.0
        self.etat.point_deja_compte = False
        self.etat.derniere_cible_j1_table = t_j1
        self.etat.derniere_cible_j2_table = t_j2
        self.etat.derniere_cibles_cmd = cibles_att
        self.etat.dernier_t_envoi_cible = None
        self.etat.derniere_action_j1 = "ATTENTE"
        self.etat.derniere_action_j2 = "ATTENTE"

    def reinitialiser_partie(self) -> None:
        """Remet a zero le score et l'etat de jeu pour une nouvelle partie."""
        self.etat = EtatJeu(score_j1=0, score_j2=0, partie_terminee=False)
        self.reinitialiser_point()

    def _calculer_dt(self, t_courant: float) -> float:
        """Calcule l'intervalle de temps ecoule depuis l'image precedente (>= 0)."""
        if self.etat.dernier_t is None or not _est_nombre_fini(t_courant):
            return 0.0
        dt = float(t_courant) - self.etat.dernier_t
        return dt if dt > 0.0 else 0.0

    def _attribuer_point(self, gagnant: JoueurID) -> None:
        """Ajoute un point au joueur gagnant et verifie la condition de victoire."""
        if self.etat.point_deja_compte or self.etat.partie_terminee:
            return
        if gagnant == "J1":
            self.etat.score_j1 += 1
        else:
            self.etat.score_j2 += 1
        self.etat.point_deja_compte = True
        if self.etat.score_j1 >= self.score_victoire or self.etat.score_j2 >= self.score_victoire:
            self.etat.partie_terminee = True

    def _verifier_sorties_et_score(self, balle: Balle) -> None:
        """Verifie le franchissement des lignes de fond (regle 10) et sorties laterales (regle 11)."""
        if self.etat.partie_terminee or self.etat.point_deja_compte:
            return

        if balle.y > self.y_lim_table:
            self._attribuer_point("J1")
            return
        if balle.y < -self.y_lim_table:
            self._attribuer_point("J2")
            return

        if abs(balle.x) > self.x_lim_table:
            if self.etat.dernier_joueur_touche == "J1":
                self._attribuer_point("J2")
            elif self.etat.dernier_joueur_touche == "J2":
                self._attribuer_point("J1")

    def _mettre_a_jour_touches_et_blocage(self, balle: Balle, dt: float) -> None:
        """Met a jour le compteur d'immobilite et la detection de double touche."""
        if self.etat.dernier_joueur_touche == "J1" and balle.y > self.marge_ligne_mediane:
            self.etat.dernier_joueur_touche = None
        elif self.etat.dernier_joueur_touche == "J2" and balle.y < -self.marge_ligne_mediane:
            self.etat.dernier_joueur_touche = None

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

        vitesse = math.hypot(balle.vx, balle.vy)
        hors_portee_j1 = (
            math.hypot(
                balle.x
                - (self.etat.derniere_cible_j1_table[0] if self.etat.derniere_cible_j1_table else 0.0),
                balle.y
                - (self.etat.derniere_cible_j1_table[1] if self.etat.derniere_cible_j1_table else -0.11),
            )
            > DISTANCE_TOUCHE_SEUIL
        )
        hors_portee_j2 = (
            math.hypot(
                balle.x
                - (self.etat.derniere_cible_j2_table[0] if self.etat.derniere_cible_j2_table else 0.0),
                balle.y
                - (self.etat.derniere_cible_j2_table[1] if self.etat.derniere_cible_j2_table else 0.11),
            )
            > DISTANCE_TOUCHE_SEUIL
        )

        if vitesse < VITESSE_IMMOBILE_SEUIL and hors_portee_j1 and hors_portee_j2:
            self.etat.temps_immobile_hors_portee += dt
        else:
            self.etat.temps_immobile_hors_portee = 0.0

    def _doit_mettre_a_jour_cible(
        self,
        t_mesure: float,
        nouvelles_cibles: Cibles,
        action_j1: ActionJoueur,
        action_j2: ActionJoueur,
    ) -> bool:
        """Determine si la cible envoyee a CMD doit etre actualisee (cadence + deadband)."""
        if self.etat.derniere_cibles_cmd is None or self.etat.dernier_t_envoi_cible is None:
            return True

        if action_j1 != self.etat.derniere_action_j1 or action_j2 != self.etat.derniere_action_j2:
            return True

        if (t_mesure - self.etat.dernier_t_envoi_cible) < self.dt_min_maj_cible:
            return False

        precedent = self.etat.derniere_cibles_cmd
        ecart_max = max(
            abs(nouvelles_cibles.j1_x - precedent.j1_x),
            abs(nouvelles_cibles.j1_y - precedent.j1_y),
            abs(nouvelles_cibles.j2_x - precedent.j2_x),
            abs(nouvelles_cibles.j2_y - precedent.j2_y),
        )
        return ecart_max >= self.seuil_deplacement_cible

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
                partie_terminee=self.etat.partie_terminee,
                d_robot_j1_j2=self.d_robot_j1_j2,
                y_attente_robot=self.y_attente_robot,
                delai_perte_balle=self.delai_perte_balle,
            )
            action_j1 = decision_pause.action_j1
            action_j2 = decision_pause.action_j2
            cible_j1_brute = decision_pause.cible_j1_table
            cible_j2_brute = decision_pause.cible_j2_table
        else:
            self.etat.temps_non_vue = 0.0
            self._mettre_a_jour_touches_et_blocage(balle, dt)
            self._verifier_sorties_et_score(balle)

            if self.etat.point_deja_compte and not self.etat.partie_terminee:
                self.reinitialiser_point()

            prediction = predire(
                balle,
                horizon=self.horizon_prediction,
                n_pas=self.n_pas_prediction,
                x_bord=self.x_lim_table,
                y_fond=self.y_lim_table,
                rayon_balle=self.rayon_balle,
                restitution_x=self.restitution_x,
                x_lim_table=self.x_lim_table,
                y_lim_table=self.y_lim_table,
                marge_validite=self.marge_validite,
            )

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
                partie_terminee=self.etat.partie_terminee,
                v_lim=self.v_lim,
                d_robot_j1_j2=self.d_robot_j1_j2,
                y_attente_robot=self.y_attente_robot,
                delai_perte_balle=self.delai_perte_balle,
                delai_balle_bloquee=self.delai_balle_bloquee,
            )

            if decision.relancer_point:
                self.reinitialiser_point()

            action_j1 = decision.action_j1
            action_j2 = decision.action_j2
            cible_j1_brute = decision.cible_j1_table
            cible_j2_brute = decision.cible_j2_table

            # Appel unique au module de suivi pour le joueur actif
            if decision.joueur_actif == "J1":
                x_cur, y_cur = self.etat.derniere_cible_j1_table or cible_j1_brute
                cible_j1_brute = calculer_cible_suivi(
                    joueur="J1",
                    action=action_j1,
                    x_courant=x_cur,
                    y_courant=y_cur,
                    x_pred=prediction.x,
                    y_pred=prediction.y,
                    vx_balle=balle.vx,
                    vy_balle=balle.vy,
                    algorithme=self.algorithme_suivi,
                )
            elif decision.joueur_actif == "J2":
                x_cur, y_cur = self.etat.derniere_cible_j2_table or cible_j2_brute
                cible_j2_brute = calculer_cible_suivi(
                    joueur="J2",
                    action=action_j2,
                    x_courant=x_cur,
                    y_courant=y_cur,
                    x_pred=prediction.x,
                    y_pred=prediction.y,
                    vx_balle=balle.vx,
                    vy_balle=balle.vy,
                    algorithme=self.algorithme_suivi,
                )

        verif_j1 = verifier_cible(
            "J1",
            cible_j1_brute[0],
            cible_j1_brute[1],
            d_robot_j1_j2=self.d_robot_j1_j2,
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
            d_robot_j1_j2=self.d_robot_j1_j2,
            marge_sure=self.marge_zone_sure,
            x_lim_table=self.x_lim_table,
            y_lim_table=self.y_lim_table,
            marge_mediane=self.marge_ligne_mediane,
            repere_sortie=self.repere_sortie,
        )

        cibles_candidates = Cibles(
            t=t_mesure,
            j1_x=verif_j1.cible_cmd[0],
            j1_y=verif_j1.cible_cmd[1],
            j2_x=verif_j2.cible_cmd[0],
            j2_y=verif_j2.cible_cmd[1],
        )

        if not self._doit_mettre_a_jour_cible(t_mesure, cibles_candidates, action_j1, action_j2):
            assert self.etat.derniere_cibles_cmd is not None
            return Cibles(
                t=t_mesure,
                j1_x=self.etat.derniere_cibles_cmd.j1_x,
                j1_y=self.etat.derniere_cibles_cmd.j1_y,
                j2_x=self.etat.derniere_cibles_cmd.j2_x,
                j2_y=self.etat.derniere_cibles_cmd.j2_y,
            )

        self.etat.derniere_cible_j1_table = verif_j1.cible_table
        self.etat.derniere_cible_j2_table = verif_j2.cible_table
        self.etat.derniere_cibles_cmd = cibles_candidates
        self.etat.dernier_t_envoi_cible = t_mesure
        self.etat.derniere_action_j1 = action_j1
        self.etat.derniere_action_j2 = action_j2
        return cibles_candidates


_DECIDEUR_GLOBAL = DecideurJeu()


def reinitialiser_decision() -> None:
    """Reinitialise la partie complete sur l'instance globale."""
    _DECIDEUR_GLOBAL.reinitialiser_partie()


def decider(balle: Balle) -> Cibles:
    #-----> 1. Entreé: Equipe OBS ------> 2. Sortie: Equipe CMD
    return _DECIDEUR_GLOBAL.step(balle)