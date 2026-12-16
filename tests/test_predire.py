"""Tests unitaires separes pour `predire.py`."""

import math
import unittest

from predire import Balle, balle_exploitable, predire


class TestPredire(unittest.TestCase):
    def test_balle_exploitable_cas_nominal(self):
        balle = Balle(t=1.0, x=0.02, y=-0.05, vx=0.10, vy=-0.15, valide=True)
        self.assertTrue(balle_exploitable(balle))

    def test_balle_non_exploitable_si_invalide_ou_nan(self):
        balle_cachee = Balle(t=1.0, x=0.02, y=-0.05, vx=0.10, vy=-0.15, valide=False)
        self.assertFalse(balle_exploitable(balle_cachee))

        balle_nan = Balle(t=1.0, x=math.nan, y=-0.05, vx=0.10, vy=-0.15, valide=True)
        self.assertFalse(balle_exploitable(balle_nan))

        balle_bool_t = Balle(t=True, x=0.02, y=-0.05, vx=0.10, vy=-0.15, valide=True)  # type: ignore[arg-type]
        self.assertFalse(balle_exploitable(balle_bool_t))

    def test_balle_hors_enveloppe_table(self):
        balle_loin = Balle(t=1.0, x=0.25, y=0.0, vx=0.0, vy=0.0, valide=True)
        self.assertFalse(balle_exploitable(balle_loin))

    def test_equation_horaire_sans_rebond(self):
        balle = Balle(t=2.0, x=0.0, y=0.0, vx=0.08, vy=-0.12, valide=True)
        pred = predire(balle, horizon=0.5, n_pas=10, rayon_balle=0.0)
        self.assertTrue(pred.valide)
        self.assertAlmostEqual(pred.t_cible, 2.5)
        self.assertAlmostEqual(pred.x, 0.04, places=6)
        self.assertAlmostEqual(pred.y, -0.06, places=6)
        self.assertEqual(pred.nb_rebonds, 0)
        self.assertFalse(pred.hors_ligne_fond)

    def test_rebond_lateral_avec_rayon_balle(self):
        """Verifie la reflexion sur x_bord - rayon_balle et l'inversion de vx."""
        balle = Balle(t=0.0, x=0.06, y=-0.05, vx=0.20, vy=0.0, valide=True)
        # x_rebond = 0.08 - 0.01 = 0.07 ; en 0.1 s avec vx=0.20 -> avance de 0.02 -> 0.08 -> reflechi a 0.06
        pred = predire(
            balle,
            horizon=0.10,
            n_pas=20,
            x_bord=0.08,
            rayon_balle=0.01,
            restitution_x=1.0,
        )
        self.assertTrue(pred.valide)
        self.assertEqual(pred.nb_rebonds, 1)
        self.assertAlmostEqual(pred.x, 0.06, places=5)
        self.assertAlmostEqual(pred.vx, -0.20, places=5)

    def test_arret_sur_ligne_de_fond(self):
        balle = Balle(t=1.0, x=0.0, y=0.17, vx=0.0, vy=0.20, valide=True)
        pred = predire(balle, horizon=0.5, n_pas=50, y_fond=0.19, rayon_balle=0.0)
        self.assertTrue(pred.valide)
        self.assertTrue(pred.hors_ligne_fond)
        self.assertLessEqual(abs(pred.y), 0.19 + 1e-9)
        self.assertLess(pred.t_cible, 1.5)


if __name__ == "__main__":
    unittest.main()