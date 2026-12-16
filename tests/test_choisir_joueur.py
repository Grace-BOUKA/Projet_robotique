"""Tests unitaires separes pour `choisir_joueur.py`."""

import unittest

from choisir_joueur import choisir_joueur, position_attente


class TestChoisirJoueur(unittest.TestCase):
    def test_position_attente_j1_et_j2(self):
        att_j1 = position_attente("J1", d_robot_j1_j2=0.38, y_attente_robot=0.08)
        att_j2 = position_attente("J2", d_robot_j1_j2=0.38, y_attente_robot=0.08)
        self.assertAlmostEqual(att_j1[0], 0.0)
        self.assertAlmostEqual(att_j1[1], -0.11)
        self.assertAlmostEqual(att_j2[0], 0.0)
        self.assertAlmostEqual(att_j2[1], 0.11)

    def test_frappe_quand_balle_dans_camp_sous_v_lim(self):
        dec = choisir_joueur(
            balle_valide=True,
            t=1.0,
            x_balle=0.01,
            y_balle=-0.08,
            vx_balle=0.0,
            vy_balle=-0.15,  # |vy| = 0.15 <= V_LIM (0.30)
            x_pred=0.02,
            y_pred=-0.10,
            v_lim=0.30,
        )
        self.assertEqual(dec.joueur_actif, "J1")
        self.assertEqual(dec.action_j1, "FRAPPE")
        self.assertEqual(dec.action_j2, "ATTENTE")
        # En frappe pour J1, y cible est decale vers +Y par rapport a y_pred
        self.assertGreater(dec.cible_j1_table[1], -0.10)

    def test_defense_quand_vitesse_vers_camp_depasse_v_lim(self):
        dec = choisir_joueur(
            balle_valide=True,
            t=1.0,
            x_balle=0.0,
            y_balle=0.07,
            vx_balle=0.0,
            vy_balle=0.45,  # +0.45 vers le camp de J2 (> 0.30)
            x_pred=0.01,
            y_pred=0.11,
            v_lim=0.30,
        )
        self.assertEqual(dec.joueur_actif, "J2")
        self.assertEqual(dec.action_j2, "DEFENSE")
        self.assertEqual(dec.action_j1, "ATTENTE")
        self.assertAlmostEqual(dec.cible_j2_table[0], 0.01)
        self.assertAlmostEqual(dec.cible_j2_table[1], 0.11)

    def test_interdiction_double_touche(self):
        dec = choisir_joueur(
            balle_valide=True,
            t=1.0,
            x_balle=0.0,
            y_balle=-0.06,
            vx_balle=0.0,
            vy_balle=-0.10,
            x_pred=0.0,
            y_pred=-0.08,
            dernier_joueur_touche="J1",
        )
        self.assertIsNone(dec.joueur_actif)
        self.assertEqual(dec.action_j1, "ATTENTE")
        self.assertEqual(dec.action_j2, "ATTENTE")

    def test_perte_balle_et_balle_bloquee_et_fin_partie(self):
        dec_attente = choisir_joueur(
            balle_valide=False,
            t=1.0,
            x_balle=0.0,
            y_balle=0.0,
            vx_balle=0.0,
            vy_balle=0.0,
            x_pred=0.0,
            y_pred=0.0,
            temps_non_vue=0.4,
            delai_perte_balle=1.0,
        )
        self.assertFalse(dec_attente.pause_jeu)
        self.assertEqual(dec_attente.action_j1, "ATTENTE")

        dec_pause = choisir_joueur(
            balle_valide=False,
            t=2.5,
            x_balle=0.0,
            y_balle=0.0,
            vx_balle=0.0,
            vy_balle=0.0,
            x_pred=0.0,
            y_pred=0.0,
            temps_non_vue=1.2,
            delai_perte_balle=1.0,
        )
        self.assertTrue(dec_pause.pause_jeu)
        self.assertEqual(dec_pause.action_j1, "PAUSE")

        dec_relance = choisir_joueur(
            balle_valide=True,
            t=3.0,
            x_balle=0.0,
            y_balle=0.0,
            vx_balle=0.0,
            vy_balle=0.0,
            x_pred=0.0,
            y_pred=0.0,
            temps_immobile_hors_portee=2.0,
            delai_balle_bloquee=2.0,
        )
        self.assertTrue(dec_relance.relancer_point)

        dec_fin = choisir_joueur(
            balle_valide=True,
            t=4.0,
            x_balle=0.0,
            y_balle=-0.05,
            vx_balle=0.0,
            vy_balle=-0.1,
            x_pred=0.0,
            y_pred=-0.07,
            partie_terminee=True,
        )
        self.assertEqual(dec_fin.action_j1, "FIN_PARTIE")
        self.assertEqual(dec_fin.action_j2, "FIN_PARTIE")


if __name__ == "__main__":
    unittest.main()