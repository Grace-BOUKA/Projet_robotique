"""Tests unitaires separes pour `config.py`."""

import unittest

import config


class TestConfig(unittest.TestCase):
    def test_unites_et_ordres_de_grandeur_si(self):
        """Verifie que les dimensions et seuils sont en metres / m/s / secondes."""
        self.assertAlmostEqual(config.X_LIM_TABLE, 0.08)
        self.assertAlmostEqual(config.Y_LIM_TABLE, 0.19)
        self.assertGreater(config.DISTANCE_ROBOTS_J1_J2, 0.0)
        self.assertAlmostEqual(config.RAYON_BALLE, config.DIAMETRE_BALLE / 2.0)
        self.assertGreater(config.V_LIM, 0.0)
        self.assertLess(config.V_LIM, 5.0)

    def test_parametres_temporels_et_cinematiques_positifs(self):
        """Verifie que les delais, pas et longueurs de bras sont strictement positifs."""
        self.assertGreater(config.HORIZON_PREDICTION, 0.0)
        self.assertGreater(config.NB_PAS_PREDICTION, 0)
        self.assertGreater(config.DELAI_PERTE_BALLE, 0.0)
        self.assertGreater(config.DELAI_BALLE_BLOQUEE, 0.0)
        self.assertGreater(config.L1_BRAS, 0.0)
        self.assertGreater(config.L2_AVANT_BRAS, 0.0)
        self.assertGreater(config.ECART_MOTEURS, 0.0)
        self.assertGreaterEqual(config.MARGE_ZONE_SURE, 0.0)
        self.assertGreaterEqual(config.Y_MIN_DEVANT_MOTEURS, 0.0)
        self.assertGreaterEqual(config.RAYON_EXCLUSION_MOTEUR, 0.0)
        self.assertGreaterEqual(config.PAS_GRILLE_PROJECTION, 0.0)
        self.assertGreaterEqual(config.SCORE_VICTOIRE, 1)

    def test_repere_sortie_valide(self):
        """Verifie que le repere de sortie CMD est l'une des valeurs autorisees."""
        self.assertIn(config.REPERE_SORTIE_CMD, ("table", "robot"))


if __name__ == "__main__":
    unittest.main()