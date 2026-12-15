"""Tests of gao2.geometry (no GPU):  python gao2/tests/test_geometry.py"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from gao2 import geometry as G  # noqa: E402


def ellipse(shape, c, axes, angle):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(c[0]), int(c[1])), (int(axes[0]), int(axes[1])), angle, 0, 360, 1, -1)
    return m > 0


def main():
    S = (512, 512)
    ref = ellipse(S, (150, 200), (40, 10), 20)       # elongated reference defect
    for mode in ("translate", "similarity", "match", "cover"):
        for tgt in (ellipse(S, (360, 300), (60, 20), -50), ellipse(S, (100, 400), (25, 25), 0),
                    ellipse(S, (300, 120), (90, 8), 100)):
            A = G.fit_affine(ref, tgt, mode)
            w = G.warp_mask(ref, A, S)
            cw, ct = G.moments(w)["c"], G.moments(tgt)["c"]
            assert np.abs(cw - ct).max() < 1.5, (mode, cw, ct)                      # centroid on centroid
            if mode == "translate":
                assert abs(w.sum() - ref.sum()) < 0.03 * ref.sum()                  # shape and size kept
            if mode in ("similarity", "match"):
                assert abs(w.sum() - tgt.sum()) < 0.06 * tgt.sum(), (mode, w.sum(), tgt.sum())  # equal areas
            if mode == "cover":
                assert (w & tgt).sum() >= 0.97 * tgt.sum() or np.linalg.det(A[:, :2]) > 8.5 * tgt.sum() / ref.sum()
    # moment match of two ellipses with a moderate difference in aspect ratio is close to exact
    tgt = ellipse(S, (330, 330), (60, 25), -30)
    assert G.iou(G.warp_mask(ref, G.fit_affine(ref, tgt, "match"), S), tgt) > 0.9
    # elongated shapes are rotated by the smaller of the two equivalent angles
    A = G.fit_affine(ref, ellipse(S, (300, 300), (40, 10), 30), "similarity")
    ang = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    assert abs(ang - 10) < 3, ang

    # ---- IoA placement
    obj = ellipse(S, (256, 256), (120, 90), 0)
    sdf = G.signed_distance(obj)
    assert sdf[256, 256] < -80 and sdf[10, 10] > 100
    gy, gx = np.gradient(sdf)
    gmax = float(np.hypot(gx, gy).max())             # 1 for the exact distance; the pixel grid adds a little
    assert gmax < 1.1, gmax
    dft = ellipse(S, (40, 60), (14, 9), 30)          # far outside the object: hard IoA = 0, zero gradient there
    assert G.ioa(dft, obj) == 0.0
    ys, xs = np.nonzero(dft)
    pts = (xs.astype(float), ys.astype(float))
    for kappa in (2.0, 8.0, 40.0):                   # analytic gradient == finite differences; |grad| <= 1/(4k)
        for t in ((0.0, 0.0), (60.0, 50.0), (150.0, 120.0), (215.0, 196.0)):
            E, g, _ = G.ioa_energy(pts, sdf, (gx, gy), np.array(t), kappa)
            num = np.zeros(2)
            for a in range(2):
                e = np.zeros(2)
                e[a] = 0.5
                num[a] = (G.ioa_energy(pts, sdf, (gx, gy), np.array(t) + e, kappa)[0]
                          - G.ioa_energy(pts, sdf, (gx, gy), np.array(t) - e, kappa)[0])
            assert np.linalg.norm(g) <= 1.0 / (4 * kappa) * gmax + 1e-9
            if np.linalg.norm(num) > 1e-6:
                assert np.linalg.norm(g - num) <= 0.25 * np.linalg.norm(num) + 1e-6, (kappa, t, g, num)
    t, hist = G.place_on_object(dft, obj)
    moved = G.warp_mask(dft, G.similarity((0, 0), offset=t), S)
    assert G.ioa(moved, obj) >= 0.97, G.ioa(moved, obj)
    E = [h[3] for h in hist]
    assert hist[0][3] == 0.0 and len(hist) < 120 and all(b >= a - 0.05 for a, b in zip(E, E[1:])), (len(hist), E[-5:])
    # a defect already on the object is not moved
    t2, h2 = G.place_on_object(ellipse(S, (256, 256), (10, 6), 0), obj)
    assert np.allclose(t2, 0) and len(h2) == 1
    # a defect that straddles the boundary moves by about its overhang, not across the object
    edge = ellipse(S, (256 + 120, 256), (15, 8), 0)
    t3, h3 = G.place_on_object(edge, obj)
    assert G.ioa(G.warp_mask(edge, G.similarity((0, 0), offset=t3), S), obj) >= 0.97 and np.linalg.norm(t3) < 30, t3
    # from every side of the object, also from outside the image centre region
    for c in ((500, 256), (256, 20), (480, 490), (15, 300)):
        d = ellipse(S, c, (8, 8), 0)
        tt, hh = G.place_on_object(d, obj)
        assert G.ioa(G.warp_mask(d, G.similarity((0, 0), offset=tt), S), obj) >= 0.97, (c, tt, len(hh))
    print(f"placement from IoA 0: {len(hist)} iterations, t = ({t[0]:.1f}, {t[1]:.1f}), final IoA {hist[-1][3]:.3f}")
    # overlap search: a reference of two far-apart blobs, a small region near a corner. The best placement
    # puts the reference centroid outside the image; the shift must not wrap around
    two = ellipse(S, (60, 60), (25, 18), 0) | ellipse(S, (450, 440), (30, 20), 0)
    for c in ((30, 30), (480, 40), (40, 480), (490, 490), (256, 256)):
        reg = ellipse(S, c, (16, 16), 0)
        A, fo = G.fit_overlap(two, reg)
        assert (G.warp_mask(two, A, S) & reg).sum() >= 0.8 * reg.sum(), (c, fo)
    assert len(G.components(two)) == 2 and len(G.components(ellipse(S, (200, 200), (30, 30), 0))) == 1
    # build_plan, fit mode "auto": a reference of two separate blobs is not treated as one thin shape; the blob
    # nearest in size to the drawn region is fitted by itself, and the deformation stays bounded
    from gao2 import core
    rng = np.random.default_rng(0)
    img_n = rng.integers(90, 110, (512, 512, 3), dtype=np.uint8)
    img_r = img_n.copy()
    big, small = ellipse(S, (150, 150), (90, 70), 0), ellipse(S, (420, 400), (18, 14), 0)
    img_r[big | small] = 30
    reg = ellipse(S, (300, 120), (20, 15), 30)
    plan = core.build_plan(img_n, img_r, big | small, target_mask=reg, mode="auto")
    A = np.asarray(plan["affine"])[:, :2]
    assert plan["info"]["mode"] == "match" and plan["info"]["component"]["count"] == 2, plan["info"]
    assert len(G.components(big | small)) == 2 and len(G.components(big | ellipse(S, (420, 400), (2, 2), 0))) == 1
    assert abs(np.sqrt(abs(np.linalg.det(A))) - 1.0) < 0.25, A                 # the small blob, hardly rescaled
    assert plan["paste_mask"].sum() >= 0.8 * reg.sum() and not (plan["paste_mask"] & ~reg).any()
    plan = core.build_plan(img_n, img_r, big, target_mask=reg, mode="auto")     # a much larger defect: cut, not shrunk
    s_lin = float(np.sqrt(abs(np.linalg.det(np.asarray(plan["affine"])[:, :2]))))
    assert s_lin >= 1 / 1.8 - 1e-6 and plan["paste_mask"].sum() >= 0.95 * reg.sum(), (s_lin, plan["paste_mask"].sum())
    assert np.abs(plan["composite"].astype(int) - img_n)[~G.dilate(plan["paste_mask"], 3)].max() == 0
    for cm in (True, "local", False):                                            # the three colour settings run
        core.build_plan(img_n, img_r, big | small, offset=(40, 60), color_match=cm)
    # context placement: the normal image is the reference scene turned by 40 degrees and shifted, without the defect.
    # The surroundings of the defect must be found again there, and a placement that is already right must stay.
    base = cv2.GaussianBlur(rng.uniform(40, 200, (512, 512, 3)).astype(np.float32), (0, 0), 18)
    base = (base - base.min()) / (base.max() - base.min()) * 180 + 30
    for _ in range(14):
        c = tuple(int(v) for v in rng.integers(40, 470, 2))
        col = tuple(float(v) for v in rng.uniform(20, 230, 3))
        cv2.circle(base, c, int(rng.integers(8, 30)), col, -1)
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    dm = ellipse(S, (200, 230), (14, 14), 0)
    ref_c = base.copy()
    ref_c[dm] = 15
    T = G.similarity((256, 256), 1.0, 40.0, offset=(30, -20))
    moved = cv2.warpAffine(base, T, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)   # noqa: E731
    sr = G.context_search(u8(ref_c), dm, u8(moved), G.similarity((0, 0)))
    for mode in ("best", "nearest"):
        A1, R, ci = G.context_place(sr, mode)
        err = np.linalg.norm((A1[:, :2] @ np.array([200.0, 230.0]) + A1[:, 2]) - (T[:, :2] @ np.array([200.0, 230.0]) + T[:, 2]))
        assert ci["moved"] and err < 6 and abs(ci["rotation"] - 40.0) < 1e-6, (mode, err, ci)
    assert not G.context_place(G.context_search(u8(ref_c), dm, u8(base), G.similarity((0, 0))), "nearest")[2]["moved"]
    plan = core.build_plan(u8(moved), u8(ref_c), dm, context="best")
    assert plan["info"]["context"]["moved"] and plan["info"]["context"]["d_after"] < 5, plan["info"]["context"]
    # a mask made of specks only (tiny defects, as in VisA) still has a component, and auto mode still gives a plan
    specks = ellipse(S, (100, 100), (2, 2), 0) | ellipse(S, (140, 120), (2, 1), 0) | ellipse(S, (120, 160), (1, 2), 0)
    assert len(G.components(specks)) == 1
    img_s = img_n.copy()
    img_s[G.dilate(specks, 1)] = 20
    assert core.build_plan(img_n, img_s, specks, target_mask=reg, mode="auto")["paste_mask"].any()
    print("geometry test passed")


class GeometryTest(unittest.TestCase):
    def test_geometry(self):
        main()


if __name__ == "__main__":
    main()
