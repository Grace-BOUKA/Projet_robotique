"""Exemple minimal appelant uniquement `decider` depuis `decider.py`."""

from decider import Balle, decider


def main() -> None:
    # Suite de mesures simulées (repère table, unités SI : m, m/s, s)
    mesures = [
        Balle(t=0.00, x=0.01, y=-0.09, vx=0.05, vy=-0.18, valide=True),
        Balle(t=0.03, x=0.01, y=-0.10, vx=0.05, vy=-0.18, valide=True),
        Balle(t=0.06, x=0.02, y=0.08, vx=-0.04, vy=0.22, valide=True),
        Balle(t=0.09, x=0.02, y=0.09, vx=-0.04, vy=0.22, valide=False),
    ]

    for balle in mesures:
        cibles = decider(balle)
        print(
            f"t={cibles.t:.2f}s | "
            f"J1=({cibles.j1_x:.4f}, {cibles.j1_y:.4f}) | "
            f"J2=({cibles.j2_x:.4f}, {cibles.j2_y:.4f})"
        )


if __name__ == "__main__":
    main()