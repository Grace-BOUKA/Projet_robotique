"""Tests unitaires separes pour `verifier_cible.py`."""

import math
import unittest

from verifier_cible import (
    point_dans_zone_sure,
    robot_vers_table,
    table_vers_robot,
    verifier_cible,
)


class TestVerifierCible(unittest.TestCase):
    def test_changement_base_aller_retour(self):
        for joueur in ("J1", "J2"):
            x_t, y_t = 0.03, -0.11 if joueur == "J1" else 0.11
            x_r, y_r = table_vers_robot(joueur, x_t, y_t, d_robot_j1_j2=0.38)
            x_ret, y_ret = robot_vers_table(joueur, x_r, y_r, d_robot_j1_j2=0.38)
            self.assertAlmostEqual(x_ret, x_t, places=7)
            self.assertAlmostEqual(y_ret, y_t, places=7)

    def test_point_valide_dans_zone_sure(self):
        self.assertTrue(point_dans_zone_sure("J1", 0.0, -0.11, d_robot_j1_j2=0.38))
        res = verifier_cible("J1", 0.0, -0.11, d_robot_j1_j2=0.38, repere_sortie="table")
        self.assertTrue(res.etait_valide)
        self.assertFalse(res.a_ete_corrigee)
        self.assertAlmostEqual(res.cible_cmd[0], 0.0)
        self.assertAlmostEqual(res.cible_cmd[1], -0.11)

    def test_projection_si_franchit_ligne_mediane_ou_hors_table(self):
        # J1 tente d'aller en Y = +0.05 (camp de J2)
        res = verifier_cible("J1", 0.0, 0.05, d_robot_j1_j2=0.38)
        self.assertFalse(res.etait_valide)
        self.assertTrue(res.a_ete_corrigee)
        self.assertLess(res.cible_table[1], 0.0)
        self.assertTrue(point_dans_zone_sure("J1", res.cible_table[0], res.cible_table[1], d_robot_j1_j2=0.38))

    def test_sortie_repere_robot_vs_table(self):
        res_table = verifier_cible("J2", 0.0, 0.11, d_robot_j1_j2=0.38, repere_sortie="table")
        res_robot = verifier_cible("J2", 0.0, 0.11, d_robot_j1_j2=0.38, repere_sortie="robot")
        self.assertAlmostEqual(res_table.cible_cmd[1], 0.11)
        self.assertAlmostEqual(res_robot.cible_cmd[1], 0.08)

    def test_entree_nan_securisee(self):
        res = verifier_cible("J1", math.nan, math.nan, d_robot_j1_j2=0.38)
        self.assertFalse(res.etait_valide)
        self.assertTrue(res.a_ete_corrigee)
        self.assertTrue(math.isfinite(res.cible_cmd[0]) and math.isfinite(res.cible_cmd[1]))


if __name__ == "__main__":
    unittest.main()