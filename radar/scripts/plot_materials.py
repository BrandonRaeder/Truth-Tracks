"""Plot X-band sigma0 vs local incidence for key materials -> out/materials_sigma0.png."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rfecho import materials as M  # noqa: E402

GROUPS = {
    "Paved / port surfaces": ["asphalt_new", "asphalt_aged", "concrete_smooth", "concrete_apron", "gravel",
                              "rail_track"],
    "Natural: soil / vegetation / rock": ["bare_soil_dry", "bare_soil_moist", "grass_short",
                                          "deciduous_canopy", "granite", "scree_talus"],
    "Water": ["water_calm", "water_harbour", "water_rough", "mud_flat"],
    "Roofs / metal": ["metal_roof_flat", "metal_roof_corrugated", "membrane_roof", "tile_roof",
                      "painted_steel", "glass"],
}


def main(out="radar/out/materials_sigma0.png", band="X"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    th = np.linspace(0, 85, 1701)
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    axs = axs.ravel()
    for ax, (title, names) in zip(axs, GROUPS.items()):
        for n in names:
            vv = M.sigma0_curve(n, np.deg2rad(th), band, "VV", db=True)
            (l,) = ax.plot(th, vv, lw=1.8, label=n)
            ax.plot(th, M.sigma0_curve(n, np.deg2rad(th), band, "HV", db=True), lw=0.9, ls=":",
                    color=l.get_color())
        ax.axvline(42, color="0.6", lw=0.8, ls="--")
        ax.set(title=f"{title} ({band} VV solid, HV dotted)", xlabel="local incidence [deg]",
               ylabel="sigma0 [dB]", ylim=(-50, 30), xlim=(0, 85))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    # bar chart of all materials at 42 deg
    ax = axs[4]
    rows = M.material_table(42.0, band)
    vals = np.array([r[1] for r in rows])
    order = np.argsort(vals)
    cols = {"literature": "tab:green", "semi-empirical": "tab:blue", "estimate": "tab:orange"}
    ax.barh(np.arange(len(rows)), vals[order] + 50, left=-50,
            color=[cols[rows[i][4]] for i in order])
    ax.set_yticks(np.arange(len(rows)), [rows[i][0] for i in order], fontsize=5.5)
    ax.set(title=f"All {len(rows)} materials, {band} VV @ 42 deg (green lit., blue semi-emp., orange est.)",
           xlabel="sigma0 [dB]", xlim=(-50, 10))
    ax.title.set_fontsize(8)
    ax.grid(alpha=0.3, axis="x")

    # randomisation demo: concrete apron patch with colour + noise
    ax = axs[5]
    ny, nx = 200, 200
    yy, xx = np.mgrid[0:ny, 0:nx] * 1.0
    mid = np.where(xx < 100, M.MATERIAL_IDS["concrete_apron"], M.MATERIAL_IDS["asphalt_aged"])
    mid[(yy > 120)] = M.MATERIAL_IDS["grass_short"]
    s = M.sigma0(mid, np.full(mid.shape, np.deg2rad(42)), xy=(xx, yy))
    im = ax.imshow(10 * np.log10(s + 1e-6), cmap="gray", vmin=-30, vmax=0, origin="lower")
    ax.set(title="Per-cell randomisation demo (1 m cells): apron | asphalt / grass", xlabel="x [m]",
           ylabel="y [m]")
    ax.title.set_fontsize(9)
    fig.colorbar(im, ax=ax, label="sigma0 [dB]")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
