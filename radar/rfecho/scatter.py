"""Scene -> point scatterers for one collect.

Surface: jittered points per DSM cell, complex-Gaussian amplitudes with E|a|^2 = sigma0 * area / n, removed where
shadowed. Walls: points on DSM steps that face the sensor. Dihedrals: wall/ground corner returns with an
aspect-dependent RCS. Outer clutter: coarse, strong points on a flat ring outside the scene for sidelobes/ambiguities.
All geometry stays in the scene ENU frame until the final conversion to ECEF.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .cphd_io import C



@dataclass
class Scatterers:
    pts: np.ndarray                  # (M, 3) ECEF float64
    amps: np.ndarray                 # (M,) complex64
    kind: np.ndarray                 # (M,) uint8: 0 surface, 1 wall, 2 dihedral, 3 outer, 4 lattice, 5 hard point, 6 facade,
                                     # 7 water double bounce, 8 water triple bounce
    timings: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    s0_db: np.ndarray | None = None  # (M,) float16: sigma0 (dB) for surface/wall samples, RCS (dBsm) for the rest

    def __len__(self):
        return len(self.amps)


def look_geometry(collect, scene):
    """Unit vector from scene origin towards the aperture-centre antenna, in scene ENU, plus graze (rad)."""
    ref = collect.num_vectors // 2
    arp = 0.5 * (collect.pvp["TxPos"][ref] + collect.pvp["RcvPos"][ref])
    u = scene.ecef_to_enu(arp)
    u = u / np.linalg.norm(u)
    graze = np.arcsin(u[2])
    return u, graze


def material_lut(scene):
    """Scene material id -> rfecho.materials id (via the legend names)."""
    from . import materials

    lut = np.full(256, materials.resolve_material("unknown"), np.int16)
    for mid, name in scene.legend.items():
        lut[int(mid)] = materials.resolve_material(str(name))
    return lut


def band_for(fc_hz):
    """Material-library band (X, C or L) nearest to a centre frequency (log scale)."""
    from .materials import BANDS_HZ

    return min(BANDS_HZ, key=lambda b: abs(np.log(BANDS_HZ[b] / fc_hz)))


def sigma0_lookup(scene, mat_ids, inc, rgb=None, xy=None, seed=0, band="X"):
    from . import materials

    ids = material_lut(scene)[np.asarray(mat_ids).astype(np.int64)]
    return np.asarray(materials.sigma0(ids, inc, rgb=rgb, xy=xy, seed=seed, band=band), np.float64)


MANMADE = ("roof", "building", "wall", "steel", "container", "glass", "bridge", "ship", "vehicle", "solar",
           "crane", "tank", "concrete_smooth", "metal")


def _rms_lut(scene):
    """Scene material id -> rms surface height (m) of its rfecho material."""
    from . import materials

    rms = np.array([materials.MATERIALS[n].rms_height_m for n in materials.MATERIAL_NAMES])
    return rms[material_lut(scene)]


def _ids_matching(scene, names):
    names = [n.lower() for n in (names or ())]
    return [mid for mid, nm in scene.legend.items() if any(n in str(nm).lower() for n in names)]


def prepare_scene(scene, remap=None, drop=("ship",), lattice=("crane",)):
    """Scene edits before scattering. Returns (scene', lattice cells (i, j, ground, top)).

    remap: {legend name: material name}, e.g. {"water": "water_rough"} (changes what sigma0 model a class uses).
    drop: classes whose DSM heights are removed (set to the bare-earth/water level), e.g. ships that moved since
          the lidar was flown; their cells take the nearest remaining class.
    lattice: open-frame structures (cranes) that a max-height DSM turns into solid blocks. Their cells are flattened
             to the ground for surface/shadow/walls and returned so sparse lattice scatterers can be added.
    """
    import dataclasses

    legend = dict(scene.legend)
    for k, v in (remap or {}).items():
        for mid in _ids_matching(scene, [k]):
            legend[mid] = v
    dsm = scene.dsm.astype(np.float32).copy()
    mat = scene.material.copy()
    ground = scene.dtm if scene.dtm is not None else ndimage.minimum_filter(dsm, size=41)
    drop_ids, lat_ids = _ids_matching(scene, drop), _ids_matching(scene, lattice)
    lat_mask = np.isin(mat, lat_ids)
    lat_cells = None
    if lat_mask.any():
        li, lj = np.nonzero(lat_mask)
        lat_cells = (li, lj, ground[li, lj].astype(np.float64), dsm[li, lj].astype(np.float64))
    fix = np.isin(mat, drop_ids) | lat_mask
    if fix.any():
        dsm[fix] = ground[fix]
        # nearest remaining class underneath
        idx = ndimage.distance_transform_edt(fix, return_distances=False, return_indices=True)
        mat = mat[idx[0], idx[1]]
    return dataclasses.replace(scene, dsm=dsm, material=mat, legend=legend), lat_cells


def shadow_height(dsm, res, u_enu, graze):
    """Minimum visible height per pixel: a point at (pixel, z) is lit iff z >= hvis.

    Rotate the DSM so the sensor is towards +column, then along each row q = h - s*tan(graze) and
    hvis(s0) = max_{s > s0} q(s) + s0*tan(graze) (reverse cumulative max).
    """
    az = np.degrees(np.arctan2(u_enu[1], u_enu[0]))      # angle of sensor direction from east (CCW)
    big = float(dsm.max())
    # ndimage.rotate rotates the array (row down = -north); rotating by -az aligns the sensor with +columns
    rot = ndimage.rotate(dsm.astype(np.float32), -az, reshape=True, order=1, mode="constant", cval=-1e9)
    tg = np.tan(graze)
    s = np.arange(rot.shape[1], dtype=np.float32) * res
    q = rot - s[None, :] * tg
    qmax = np.maximum.accumulate(q[:, ::-1], axis=1)[:, ::-1]
    qahead = np.concatenate([qmax[:, 1:], np.full((rot.shape[0], 1), -1e9, np.float32)], axis=1)
    hv = qahead + s[None, :] * tg
    back = ndimage.rotate(hv, az, reshape=True, order=0, mode="constant", cval=-1e9)
    # crop the centre back to the original shape
    h, w = dsm.shape
    bi, bj = (back.shape[0] - h) // 2, (back.shape[1] - w) // 2
    out = back[bi:bi + h, bj:bj + w]
    return np.where(out < -1e8, -np.inf, np.minimum(out, big + 1.0)).astype(np.float32)


def generate(scene, collect, density=16.0, wall_density=None, wall_min_step=1.5, dihedral=True,
             dihedral_len=2.0, outer_halfwidth_m=0.0, outer_cell_m=8.0, outer_sigma0_db=-12.0,
             seed=0, wavelength=None, max_points=None, remap=None, drop=("ship",), lattice=("crane",),
             lattice_density=0.3, lattice_rcs=0.5, top_offsets_db=None, wall_offsets_db=None,
             dihedral_loss_db=0.0, dihedral_manmade=True, hardpoint_density=0.0, hardpoint_rcs_db=0.0,
             hardpoint_spread_db=6.0, facade_rcs_db=None, facade_floor_m=3.8, facade_bay_m=1.5,
             facade_min_height=8.0, facade_wall_db=-6.0, water_multibounce=False, deck_thickness=4.0,
             street_clutter_density=0.0, street_clutter_rcs_db=8.0, street_clutter_spread_db=6.0, street_urban_radius_m=50.0):
    """Point scatterers (ECEF) for `scene` as seen by `collect`.

    density: surface points per m^2 (default 16 ~ 1 point per 0.06 m^2, i.e. ~1 per Umbra spotlight
    resolution cell; speckle statistics need >= ~1 per cell). wall_density defaults to density.
    outer_halfwidth_m > 0 adds a coarse flat ring out to that half-width at outer_cell_m spacing.
    remap / drop / lattice: see prepare_scene. Lattice cells get lattice_density random points per metre of
    height, each a strong isotropic return of lattice_rcs m^2 (crossed members and joints).
    top_offsets_db: {legend name: dB} applied to near-horizontal surfaces of that class (e.g. container tops).
    facade_rcs_db: if set, man-made walls taller than facade_min_height get a window grid: one point per floor
    (facade_floor_m) and bay (facade_bay_m) with log-normal RCS (median facade_rcs_db dBsm, 4 dB spread, scaled
    by the wall's cos incidence), and their diffuse wall points are lowered by facade_wall_db.
    hardpoint_density: discrete man-made reflectors per m^2 on lit man-made cells (roof furniture, parapets,
    gutters, poles, cars), each isotropic with log-normal RCS: median hardpoint_rcs_db dBsm, spread
    hardpoint_spread_db (1 sigma). They give the scattered bright dots of built areas that a 2.5-D DSM misses.
    bridge_deck cells are open below: their walls are only deck_thickness tall, they cast no shadow onto the water
    under them, and they get no wall/ground dihedral.
    street_clutter_density: street-level hard targets (parked cars, poles, signs, railings, kerbside clutter) per m^2 of
    lit paved ground (asphalt, rough concrete), scaled by the local building share within street_urban_radius_m
    (saturating at 25 %): isotropic, log-normal RCS (median street_clutter_rcs_db dBsm, street_clutter_spread_db 1 sigma),
    0-2 m above the ground; kind 5 like the hard points. 0 = off.
    water_multibounce: image-method multipath over flat water for elevated scatterers whose specular point is lit
    water (bridges, piers, ships, quay walls): sensor-water-P / P-water-sensor (double bounce, appears at the water
    level below P, amplitude 2*Gamma*a) and sensor-water-P-water-sensor (triple, at P mirrored in the water,
    amplitude Gamma^2*a). Gamma: VV Fresnel coefficient of the water material times its coherent roughness loss.
    """
    t0 = time.perf_counter()
    scene, lat_cells = prepare_scene(scene, remap=remap, drop=drop, lattice=lattice)
    rng = np.random.default_rng(seed)
    wall_density = density if wall_density is None else wall_density
    lam = wavelength or C / collect.fxc
    band = band_for(C / lam)
    u, graze = look_geometry(collect, scene)
    res = scene.res
    dsm = scene.dsm.astype(np.float64)
    h, w = dsm.shape
    timings = {}

    # ---------------- normals, local incidence, shadow
    gy, gx = np.gradient(dsm, res)          # d/drow, d/dcol
    dzde, dzdn = gx, -gy                     # row index increases southward
    nrm = np.stack([-dzde, -dzdn, np.ones_like(dsm)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    cos_inc = nrm @ u
    inc = np.arccos(np.clip(cos_inc, -1, 1))
    deck = np.isin(scene.material, _ids_matching(scene, ["bridge_deck"]))
    solid = scene.dsm
    if deck.any():
        under = scene.dtm if scene.dtm is not None else scene.dsm - deck_thickness
        solid = np.where(deck, np.minimum(scene.dsm - deck_thickness, under), scene.dsm)
    hvis = shadow_height(solid, res, u, graze)
    lit = (scene.dsm >= hvis - 0.05) & (cos_inc > 0)
    timings["shadow_s"] = time.perf_counter() - t0

    # ---------------- surface points
    t1 = time.perf_counter()
    rgb = None if scene.rgb is None else scene.rgb.reshape(h, w, -1)
    E, N = scene.pixel_enu(np.arange(h)[:, None], np.arange(w)[None, :])
    E, N = np.broadcast_to(E, (h, w)), np.broadcast_to(N, (h, w))
    sig = sigma0_lookup(scene, scene.material, inc, rgb=rgb, xy=np.stack([E, N], -1), seed=seed, band=band)
    area = res * res / np.clip(nrm[..., 2], 0.2, 1)          # surface area of the cell
    lam_pts = density * res * res
    npts = rng.poisson(lam_pts, size=(h, w)) if lam_pts < 4 else np.full((h, w), int(round(lam_pts)))
    npts = np.where(lit, npts, 0)
    ii, jj = np.nonzero(npts)
    reps = npts[ii, jj]
    ii, jj = np.repeat(ii, reps), np.repeat(jj, reps)
    m = len(ii)
    if max_points and m > max_points:
        keep = rng.choice(m, max_points, replace=False)
        ii, jj, m = ii[keep], jj[keep], max_points
    dx, dy = rng.uniform(-0.5, 0.5, m) * res, rng.uniform(-0.5, 0.5, m) * res
    e, n = scene.pixel_enu(ii, jj)
    e, n = e + dx, n + dy
    z = dsm[ii, jj] + dzde[ii, jj] * dx + dzdn[ii, jj] * dy
    for name, off in (top_offsets_db or {}).items():
        tops = np.isin(scene.material, _ids_matching(scene, [name])) & (nrm[..., 2] > 0.9)
        sig[tops] *= 10 ** (off / 10)
    pw = sig[ii, jj] * area[ii, jj] / np.maximum(npts[ii, jj], 1)
    amp = np.sqrt(pw / 2) * (rng.standard_normal(m) + 1j * rng.standard_normal(m))
    parts = [(np.stack([e, n, z], -1), amp, np.zeros(m, np.uint8))]
    s0_by_part = {0: sig[ii, jj]}            # sigma0 of the facet each distributed point samples
    timings["surface_s"] = time.perf_counter() - t1

    # ---------------- walls and dihedrals (DSM steps facing the sensor)
    t2 = time.perf_counter()
    nw = nd = nfac = 0
    uh = u[:2] / np.linalg.norm(u[:2])
    # smoothed gradient gives the true wall orientation instead of the grid staircase
    sm = ndimage.gaussian_filter(dsm, 1.5)
    sgy, sgx = np.gradient(sm, res)
    for axis, sign in ((1, 1), (1, -1), (0, 1), (0, -1)):
        # neighbour in direction (east=+col, north=-row)
        step_e, step_n = (sign, 0) if axis == 1 else (0, sign)
        if step_e * uh[0] + step_n * uh[1] <= 0.05:
            continue                                         # this wall orientation faces away
        shift = (0, -sign) if axis == 1 else (sign, 0)       # array roll bringing the neighbour onto the cell
        nb = np.roll(dsm, shift, axis=(0, 1))
        dh = dsm - nb                                        # cell higher than its sensor-side neighbour
        valid = np.ones_like(dsm, bool)
        if axis == 1:
            valid[:, -1 if sign > 0 else 0] = False
        else:
            valid[0 if sign > 0 else -1, :] = False
        wi, wj = np.nonzero(valid & (dh > wall_min_step))
        if len(wi) == 0:
            continue
        top, low = dsm[wi, wj], nb[wi, wj]
        isdeck = deck[wi, wj]
        low = np.where(isdeck, np.maximum(low, top - deck_thickness), low)
        # wall normal from smoothed gradient (points downhill, towards the low side)
        wn = np.stack([-sgx[wi, wj], sgy[wi, wj]], -1)
        wn /= np.linalg.norm(wn, axis=-1, keepdims=True) + 1e-12
        cos_w = (wn @ uh) * np.cos(graze)                    # vertical wall: cos(incidence) = n_h . u
        ok = cos_w > 0.02
        wi, wj, top, low, wn, cos_w, isdeck = wi[ok], wj[ok], top[ok], low[ok], wn[ok], cos_w[ok], isdeck[ok]
        ni_, nj_ = wi - shift[0], wj - shift[1]             # the low neighbour's indices
        hv_low = hvis[ni_, nj_]
        e0, n0 = scene.pixel_enu(wi, wj)
        e0, n0 = e0 + step_e * res / 2, n0 + step_n * res / 2  # on the shared cell edge
        mat_w = scene.material[wi, wj]
        sig_w = sigma0_lookup(scene, mat_w, np.arccos(np.clip(cos_w, 0, 1)), seed=seed + 1, band=band)
        wgain = np.ones(len(wi))
        for name, off in (wall_offsets_db or {}).items():
            wgain[np.isin(mat_w, _ids_matching(scene, [name]))] *= 10 ** (off / 10)
        sig_w = sig_w * wgain
        tall = None
        if facade_rcs_db is not None:
            tall = ((top - low) > facade_min_height) & np.isin(mat_w, _ids_matching(scene, MANMADE))
            sig_w = np.where(tall, sig_w * 10 ** (facade_wall_db / 10), sig_w)
        # wall points
        hgt = top - low
        cnt = np.maximum(1, rng.poisson(wall_density * res * hgt))
        k = np.repeat(np.arange(len(wi)), cnt)
        zz = low[k] + rng.uniform(0, 1, len(k)) * hgt[k]
        vis = zz >= hv_low[k] - 0.05
        k, zz = k[vis], zz[vis]
        along = rng.uniform(-0.5, 0.5, len(k)) * res
        tang = np.stack([-wn[k, 1], wn[k, 0]], -1)
        pe, pn = e0[k] + along * tang[:, 0], n0[k] + along * tang[:, 1]
        pw = sig_w[k] * res * hgt[k] / cnt[k]
        a = np.sqrt(pw / 2) * (rng.standard_normal(len(k)) + 1j * rng.standard_normal(len(k)))
        s0_by_part[len(parts)] = sig_w[k]
        parts.append((np.stack([pe, pn, zz], -1), a, np.ones(len(k), np.uint8)))
        nw += len(k)
        if tall is not None and tall.any():
            # window grid: cells whose along-wall coordinate starts a bay, one point per floor
            tng = np.stack([-wn[:, 1], wn[:, 0]], -1)
            sa = e0 * tng[:, 0] + n0 * tng[:, 1]
            bay = tall & (np.mod(sa, facade_bay_m) < res)
            fi = np.nonzero(bay)[0]
            nfl = np.floor((top[fi] - low[fi]) / facade_floor_m).astype(int)
            kf = np.repeat(fi, nfl)
            lvl = np.concatenate([np.arange(1, m + 1) for m in nfl]) if len(nfl) else np.zeros(0)
            zf = low[kf] + lvl * facade_floor_m - 0.3
            visf = zf >= hv_low[kf] - 0.05
            kf, zf = kf[visf], zf[visf]
            rcs = 10 ** ((facade_rcs_db + 4.0 * rng.standard_normal(len(kf))) / 10) * cos_w[kf]
            af = np.sqrt(rcs) * np.exp(2j * np.pi * rng.uniform(size=len(kf)))
            parts.append((np.stack([e0[kf], n0[kf], zf], -1), af, np.full(len(kf), 6, np.uint8)))
            nfac += len(kf)
        if dihedral:
            # corner at the wall base, lit if the ground in front is lit; RCS of a dihedral of length L and
            # height b at aspect phi off the wall normal: 8 pi L^2 b^2 / lam^2 * sinc^2(2 L sin(phi) / lam),
            # L = dihedral_len (coherence length along the wall), split over the res-long edge segments.
            base_lit = (low >= hv_low - 0.05) & ~isdeck
            if dihedral_manmade:      # corners only on man-made walls (not canopy edges, berms, terrain steps)
                base_lit = base_lit & np.isin(mat_w, _ids_matching(scene, MANMADE))
            # ground-bounce roughness loss of the base material: exp(-(4 pi s sin(graze) / lam)^2)
            rms = _rms_lut(scene)[scene.material[ni_, nj_].astype(np.int64)]
            base_lit = base_lit * np.exp(-(4 * np.pi * rms * np.sin(graze) / lam) ** 2)
            b = np.minimum(hgt, 6.0)
            sphi = np.clip(wn[:, 0] * uh[1] - wn[:, 1] * uh[0], -1, 1)
            from .materials import dihedral_rcs

            L = dihedral_len
            rcs = dihedral_rcs(b, L, lam, np.arcsin(sphi)) * (res / L)
            refl = 0.6 * np.cos(graze) ** 2 * 10 ** (dihedral_loss_db / 10)  # Fresnel-ish, imperfect corner, roughness
            rcs = rcs * refl * base_lit * wgain
            sel = rcs > 1e-6
            pd = np.stack([e0[sel], n0[sel], low[sel]], -1)
            ad = np.sqrt(rcs[sel]) * np.exp(2j * np.pi * rng.uniform(size=sel.sum()))
            parts.append((pd, ad, np.full(sel.sum(), 2, np.uint8)))
            nd += int(sel.sum())
    timings["walls_s"] = time.perf_counter() - t2

    # ---------------- open lattice structures (cranes): sparse strong points through the structure's height
    nl = 0
    if lat_cells is not None and lattice_density > 0:
        li, lj, g, top = lat_cells
        hgt = np.maximum(top - g, 0)
        cnt = rng.poisson(lattice_density * hgt * (res / 1.0))
        k = np.repeat(np.arange(len(li)), cnt)
        zz = g[k] + rng.uniform(0, 1, len(k)) * hgt[k]
        vis = zz >= hvis[li[k], lj[k]] - 0.05
        k, zz = k[vis], zz[vis]
        le, ln = scene.pixel_enu(li[k], lj[k])
        le = le + rng.uniform(-0.5, 0.5, len(k)) * res
        ln = ln + rng.uniform(-0.5, 0.5, len(k)) * res
        a = np.sqrt(lattice_rcs) * np.exp(2j * np.pi * rng.uniform(size=len(k)))
        parts.append((np.stack([le, ln, zz], -1), a, np.full(len(k), 4, np.uint8)))
        nl = len(k)

    # ---------------- discrete man-made reflectors
    nh = 0
    if hardpoint_density > 0:
        mm = lit & np.isin(scene.material, _ids_matching(scene, MANMADE))
        hi_, hj_ = np.nonzero(mm)
        cnt = rng.poisson(hardpoint_density * res * res, len(hi_))
        k = np.repeat(np.arange(len(hi_)), cnt)
        he, hn = scene.pixel_enu(hi_[k], hj_[k])
        he = he + rng.uniform(-0.5, 0.5, len(k)) * res
        hn = hn + rng.uniform(-0.5, 0.5, len(k)) * res
        hz = dsm[hi_[k], hj_[k]] + rng.uniform(0, 1.0, len(k))
        rcs = 10 ** ((hardpoint_rcs_db + hardpoint_spread_db * rng.standard_normal(len(k))) / 10)
        a = np.sqrt(rcs) * np.exp(2j * np.pi * rng.uniform(size=len(k)))
        parts.append((np.stack([he, hn, hz], -1), a, np.full(len(k), 5, np.uint8)))
        nh = len(k)

    if street_clutter_density > 0:
        paved = lit & np.isin(scene.material, _ids_matching(scene, ["asphalt", "concrete_rough"]))
        bld = np.isin(scene.material, _ids_matching(scene, ["roof", "building"])) & ((dsm - (scene.dtm if scene.dtm is not None else dsm)) > 2.5)
        r_px = max(1, int(round(street_urban_radius_m / res)))
        urban = np.clip(ndimage.uniform_filter(bld.astype(np.float32), 2 * r_px + 1) / 0.25, 0, 1)
        si_, sj_ = np.nonzero(paved)
        cnt = rng.poisson(street_clutter_density * urban[si_, sj_] * res * res)
        k = np.repeat(np.arange(len(si_)), cnt)
        se, sn = scene.pixel_enu(si_[k], sj_[k])
        se = se + rng.uniform(-0.5, 0.5, len(k)) * res
        sn = sn + rng.uniform(-0.5, 0.5, len(k)) * res
        sz = dsm[si_[k], sj_[k]] + rng.uniform(0, 2.0, len(k))
        rcs = 10 ** ((street_clutter_rcs_db + street_clutter_spread_db * rng.standard_normal(len(k))) / 10)
        a = np.sqrt(rcs) * np.exp(2j * np.pi * rng.uniform(size=len(k)))
        parts.append((np.stack([se, sn, sz], -1), a, np.full(len(k), 5, np.uint8)))
        nh += len(k)

    # ---------------- multipath over water (image method)
    nwd = nwt = 0
    if water_multibounce and scene.water is not None and scene.water.any():
        from . import materials

        t4 = time.perf_counter()
        W = scene.water & lit
        lvl = (scene.dtm if scene.dtm is not None else scene.dsm).astype(np.float64)
        # coherent VV reflection coefficient per scene material (water ones matter)
        mids = material_lut(scene)
        gam = np.zeros(256)
        for sid, name in scene.legend.items():
            spec = materials.MATERIALS[materials.MATERIAL_NAMES[mids[int(sid)]]]
            if spec.category != "water":
                continue
            rv, _ = materials.fresnel(materials._eps_for(spec, band), np.pi / 2 - graze)
            gam[int(sid)] = np.sqrt(rv) * np.exp(-2 * (2 * np.pi / lam * spec.rms_height_m * np.sin(graze)) ** 2)
        P = np.concatenate([p[0] for p in parts])
        A = np.concatenate([p[1] for p in parts])
        K = np.concatenate([p[2] for p in parts])
        # sources: everything but dihedrals and near-horizontal surface points (lit only from above)
        n_s = parts[0][0].shape[0]
        # lattice points are isotropic stand-ins for members of towers / cranes: their water images (esp. the triple-bounce
        # mirror, spread along range with height) made a ghost wedge beside the Talmadge bridge pylons at Savannah that
        # the real image does not have, so they are not multibounce sources
        src = (K != 2) & (K != 4)
        src[:n_s] = nrm[ii, jj, 2] < 0.5
        idx = np.nonzero(src)[0]
        tg = np.tan(graze)

        def cell(e_, n_):
            j_ = np.rint((e_ - scene.x0) / res).astype(np.int64)
            i_ = np.rint((scene.y0 - n_) / res).astype(np.int64)
            ok_ = (i_ >= 0) & (i_ < h) & (j_ >= 0) & (j_ < w)
            return np.clip(i_, 0, h - 1), np.clip(j_, 0, w - 1), ok_

        pe, pn, pz = P[idx, 0], P[idx, 1], P[idx, 2]
        i0, j0, ok0 = cell(pe, pn)
        hz = pz - lvl[i0, j0]
        for _ in range(2):                  # specular point: towards the sensor by h / tan(graze), at its level
            si, sj, oks = cell(pe + uh[0] * hz / tg, pn + uh[1] * hz / tg)
            hz = pz - lvl[si, sj]
        g = gam[scene.material[si, sj]]
        keep = ok0 & oks & ~scene.water[i0, j0] & W[si, sj] & (hz > 1.0) & (g > 1e-3)
        idx, si, sj, hz, g = idx[keep], si[keep], sj[keep], hz[keep], g[keep]
        wl = lvl[si, sj]
        P2 = np.stack([P[idx, 0], P[idx, 1], wl], -1)
        P3 = np.stack([P[idx, 0], P[idx, 1], wl - hz], -1)
        parts.append((P2, (2 * g * A[idx]).astype(np.complex128), np.full(len(idx), 7, np.uint8)))
        parts.append((P3, (g * g * A[idx]).astype(np.complex128), np.full(len(idx), 8, np.uint8)))
        nwd = nwt = len(idx)
        timings["multibounce_s"] = time.perf_counter() - t4

    # ---------------- coarse outer clutter ring
    t3 = time.perf_counter()
    no = 0
    if outer_halfwidth_m > 0:
        ext_e = (scene.x0 - res / 2, scene.x0 + (w - 0.5) * res)
        ext_n = (scene.y0 - (h - 0.5) * res, scene.y0 + res / 2)
        g = np.arange(-outer_halfwidth_m, outer_halfwidth_m, outer_cell_m) + outer_cell_m / 2
        GE, GN = np.meshgrid(g, g)
        GE = GE + rng.uniform(-0.5, 0.5, GE.shape) * outer_cell_m
        GN = GN + rng.uniform(-0.5, 0.5, GN.shape) * outer_cell_m
        out = ~((GE > ext_e[0]) & (GE < ext_e[1]) & (GN > ext_n[0]) & (GN < ext_n[1]))
        ge, gn = GE[out], GN[out]
        no = len(ge)
        gz = np.full(no, float(np.median(dsm)))
        pw = 10 ** (outer_sigma0_db / 10) * outer_cell_m ** 2
        a = np.sqrt(pw / 2) * (rng.standard_normal(no) + 1j * rng.standard_normal(no))
        parts.append((np.stack([ge, gn, gz], -1), a, np.full(no, 3, np.uint8)))
    timings["outer_s"] = time.perf_counter() - t3

    enu = np.concatenate([p[0] for p in parts])
    enu[:, 2] -= scene.origin_llh[2]          # DSM heights are absolute HAE; ENU up is relative to the origin
    amps = np.concatenate([p[1] for p in parts]).astype(np.complex64)
    kind = np.concatenate([p[2] for p in parts])
    # per point: sigma0 (dB) for facet samples (surface, wall); RCS (dBsm) = |a|^2 for discrete reflectors
    s0db = np.concatenate([10 * np.log10(np.maximum(s0_by_part[i], 1e-12)) if i in s0_by_part else
                           10 * np.log10(np.maximum(np.abs(p[1]) ** 2, 1e-12)) for i, p in enumerate(parts)])
    pts = scene.enu_to_ecef(enu)
    timings["total_s"] = time.perf_counter() - t0
    info = {"surface": int(parts[0][1].size), "wall": nw, "dihedral": nd, "outer": no, "lattice": nl, "hardpoint": nh, "facade": nfac,
            "water_double": nwd, "water_triple": nwt,
            "lit_fraction": float(lit.mean()), "band": band, "graze_deg": float(np.degrees(graze)),
            "look_az_deg": float(np.degrees(np.arctan2(u[0], u[1])) % 360)}
    return Scatterers(pts, amps, kind, timings, info, s0db.astype(np.float16))
