"""Simulation parallele de matchs (2 threads dans un seul processus) pour J1 et J2
avec affichage par partie (sans entrelacement au milieu d'une partie),
scores varies et pause interruptible entre deux matchs.
"""

import math
import random
import threading
import time
from typing import Callable, List, Optional

from decider import DecideurJeu
from generateur_balle import generer_trajectoire_coherent
from predire import Balle

PRINT_LOCK = threading.Lock()
STOP_EVENT = threading.Event()
T0_SIM = time.monotonic()


def log_safe(message: str) -> None:
    """Affichage thread-safe prefixe par l'horodatage global de simulation."""
    t_sim = time.monotonic() - T0_SIM
    with PRINT_LOCK:
        print(f"[{t_sim:7.3f}s] {message}", flush=True)


def log_bloc_safe(lignes: List[str]) -> None:
    """Affiche un bloc de lignes d'un seul tenant sous verrou d'affichage."""
    if not lignes:
        return
    t_sim = time.monotonic() - T0_SIM
    texte = "\n".join(f"[{t_sim:7.3f}s] {ligne}" for ligne in lignes)
    with PRINT_LOCK:
        print(texte, flush=True)


def _distance_joueur_balle(nom_joueur: str, balle: Balle, cibles) -> float:
    """Calcule la distance euclidienne entre la cible du joueur et la balle."""
    if nom_joueur == "J1":
        return math.hypot(balle.x - cibles.j1_x, balle.y - cibles.j1_y)
    return math.hypot(balle.x - cibles.j2_x, balle.y - cibles.j2_y)


def boucle_match_robot(
    nom_joueur: str,
    generateur_balle: Callable[[], List[Balle]],
    delai_pas: float = 0.0,
    pas_suivi_console: int = 50,
    pause_entre_matchs: float = 0.5,
) -> None:
    """Execute des matchs complets partie par partie avec pause avant le match suivant."""
    decideur = DecideurJeu()
    match_num = 0

    while not STOP_EVENT.is_set():
        match_num += 1
        decideur.reinitialiser_partie()
        partie_num = 0
        derniere_cible = None

        log_safe(
            f"=== [{nom_joueur} | Match M{match_num}] Debut du match "
            f"(objectif: {decideur.score_victoire} pts | algo: {decideur.algorithme_suivi}) ==="
        )

        while not STOP_EVENT.is_set() and not decideur.etat.partie_terminee:
            partie_num += 1
            tir_dans_partie = 0
            partie_gagnee = False
            lignes_partie: List[str] = [
                f"  -- [{nom_joueur} | M{match_num} | Partie P{partie_num}] "
                f"Debut de partie (score actuel: {decideur.etat.score_j1}-{decideur.etat.score_j2}) --"
            ]

            while (
                not STOP_EVENT.is_set()
                and not decideur.etat.partie_terminee
                and not partie_gagnee
            ):
                tir_dans_partie += 1
                score_avant_j1 = decideur.etat.score_j1
                score_avant_j2 = decideur.etat.score_j2
                mesures = generateur_balle()
                point_marque_sur_tir = False

                for idx, balle in enumerate(mesures):
                    if STOP_EVENT.is_set() or decideur.etat.partie_terminee:
                        break

                    derniere_cible = decideur.step(balle)

                    if (
                        decideur.etat.score_j1 != score_avant_j1
                        or decideur.etat.score_j2 != score_avant_j2
                    ):
                        point_marque_sur_tir = True
                        partie_gagnee = True
                        gagnant_partie = (
                            "J1" if decideur.etat.score_j1 > score_avant_j1 else "J2"
                        )
                        lignes_partie.append(
                            f"  >> [{nom_joueur} | M{match_num} | Partie P{partie_num} / Tir T{tir_dans_partie}] "
                            f"Partie remportee par {gagnant_partie} (t_balle={balle.t:.2f}s) | "
                            f"Score match: J1={decideur.etat.score_j1}/{decideur.score_victoire} "
                            f"- J2={decideur.etat.score_j2}/{decideur.score_victoire}"
                        )
                        if not decideur.etat.partie_terminee:
                            decideur.reinitialiser_point()
                        break

                    if pas_suivi_console > 0 and (idx % pas_suivi_console == 0):
                        dist = _distance_joueur_balle(nom_joueur, balle, derniere_cible)
                        lignes_partie.append(
                            f"     [{nom_joueur} | M{match_num} | P{partie_num} T{tir_dans_partie}] "
                            f"t_balle={balle.t:4.2f}s | balle=({balle.x:+.3f}, {balle.y:+.3f}) | "
                            f"dist={dist:.3f}m | score {decideur.etat.score_j1}-{decideur.etat.score_j2}"
                        )

                    if delai_pas > 0.0:
                        time.sleep(delai_pas)

                if (
                    not STOP_EVENT.is_set()
                    and not decideur.etat.partie_terminee
                    and not point_marque_sur_tir
                ):
                    lignes_partie.append(
                        f"     [{nom_joueur} | M{match_num} | P{partie_num} T{tir_dans_partie}] "
                        f"Tir termine sans issue ({len(mesures)} pas) -> poursuite de la partie P{partie_num}"
                    )

            if len(lignes_partie) > 1:
                if STOP_EVENT.is_set() and not partie_gagnee:
                    lignes_partie.append(
                        f"     [{nom_joueur} | M{match_num} | P{partie_num}] Partie interrompue"
                    )
                log_bloc_safe(lignes_partie)

        if decideur.etat.partie_terminee:
            vainqueur = (
                "J1" if decideur.etat.score_j1 >= decideur.score_victoire else "J2"
            )
            cible_str = (
                f"({derniere_cible.j1_x:.4f}, {derniere_cible.j1_y:.4f} / "
                f"{derniere_cible.j2_x:.4f}, {derniere_cible.j2_y:.4f})"
                if derniere_cible is not None
                else "N/A"
            )
            log_safe(
                f"*** [{nom_joueur} | Match M{match_num}] FIN DU MATCH -> Vainqueur: {vainqueur} "
                f"({decideur.etat.score_j1}-{decideur.etat.score_j2} en {partie_num} parties) | "
                f"Derniere cible: {cible_str} ***"
            )

            if pause_entre_matchs > 0.0 and not STOP_EVENT.is_set():
                log_safe(
                    f"     [{nom_joueur}] Pause de {pause_entre_matchs:.2f}s avant le match M{match_num + 1}..."
                )
                STOP_EVENT.wait(pause_entre_matchs)

        elif STOP_EVENT.is_set():
            log_safe(
                f"--- [{nom_joueur} | Match M{match_num}] Match interrompu en cours ---"
            )


def main(
    seed: Optional[int] = None,
    delai_pas: float = 0.0,
    pas_suivi_console: int = 50,
    pause_entre_matchs: float = 0.5,
) -> None:
    """Lance deux threads paralleles (J1 et J2) dans un seul processus."""
    global T0_SIM
    T0_SIM = time.monotonic()

    rng_j1 = random.Random(seed)
    rng_j2 = random.Random(None if seed is None else seed + 1)

    gen_j1: Callable[[], List[Balle]] = lambda: generer_trajectoire_coherent(
        rng_j1.choice(["J1", "J2"]), n_points=500, dt=0.01, rng=rng_j1
    )
    gen_j2: Callable[[], List[Balle]] = lambda: generer_trajectoire_coherent(
        rng_j2.choice(["J1", "J2"]), n_points=500, dt=0.01, rng=rng_j2
    )

    kwargs_thread = {
        "delai_pas": delai_pas,
        "pas_suivi_console": pas_suivi_console,
        "pause_entre_matchs": pause_entre_matchs,
    }

    thread_j1 = threading.Thread(
        target=boucle_match_robot,
        args=("J1", gen_j1),
        kwargs=kwargs_thread,
        name="Thread-J1",
        daemon=True,
    )
    thread_j2 = threading.Thread(
        target=boucle_match_robot,
        args=("J2", gen_j2),
        kwargs=kwargs_thread,
        name="Thread-J2",
        daemon=True,
    )

    thread_j1.start()
    thread_j2.start()

    try:
        while thread_j1.is_alive() and thread_j2.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        log_safe("Arret demande (Ctrl+C), fermeture des threads...")
        STOP_EVENT.set()
        thread_j1.join(timeout=2.0)
        thread_j2.join(timeout=2.0)
        log_safe("Simulation arretee proprement.")


if __name__ == "__main__":
    main()