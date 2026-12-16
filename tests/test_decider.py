"""Tests unitaires separes pour `decider.py`."""

import unittest

from decider import Cibles, DecideurJeu, decider, reinitialiser_decision
from predire import Balle


class TestDecider(unittest.TestCase):
    def setUp(self):
        reinitialiser_decision()

    def test_signature_et_type_retour_decider(self):
        balle = Balle(t=0.1, x=0.0, y=-0.10, vx=0.0, vy=-0.15, valide=True)
        out = decider(balle)
        self.assertIsInstance(out, Cibles)
        self.assertAlmostEqual(out.t, 0.1)

    def test_maintien_cible_puis_pause_sur_perte_vision(self):
        decideur = DecideurJeu(delai_perte_balle=1.0)
        c1 = decideur.step(Balle(t=0.0, x=0.0, y=-0.11, vx=0.0, vy=-0.1, valide=True))
        c2 = decideur.step(Balle(t=0.5, x=0.0, y=0.0, vx=0.0, vy=0.0, valide=False))
        self.assertAlmostEqual(c2.j1_x, c1.j1_x)
        self.assertAlmostEqual(c2.j1_y, c1.j1_y)

        # Au-dela de 1.0 s sans balle -> retour en attente (Y_table = -0.11 pour D=0.38, Y_att=0.08)
        c3 = decideur.step(Balle(t=1.2, x=0.0, y=0.0, vx=0.0, vy=0.0, valide=False))
        self.assertAlmostEqual(c3.j1_x, 0.0)
        self.assertAlmostEqual(c3.j1_y, -0.11)

    def test_comptage_points_et_fin_de_partie_a_5_points(self):
        decideur = DecideurJeu(y_lim_table=0.19, score_victoire=5)
        t = 0.0
        for _ in range(5):
            t += 0.1
            decideur.step(Balle(t=t, x=0.0, y=0.20, vx=0.0, vy=0.2, valide=True))

        self.assertEqual(decideur.etat.score_j1, 5)
        self.assertTrue(decideur.etat.partie_terminee)


if __name__ == "__main__":
    unittest.main()