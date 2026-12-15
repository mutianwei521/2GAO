"""
gao2.geometry - where the defect goes (numpy + OpenCV only, no PyTorch).

1. fit_affine(): the affine map that carries the reference defect onto a target region
   (translate / similarity / moment "match" / "cover").
2. place_on_object(): moves a defect mask onto the object by gradient descent on a smooth
   intersection-over-defect-area (IoA) energy built from the object's signed distance function.

   E_k(t) = 1 - (1/|D|) * sum_{p in D} s(-d_O(p + t) / k),      s = logistic function,
   d_O = signed distance to the object boundary (< 0 inside), D = defect pixels, t = translation.
   For a continuous 1-Lipschitz distance function, the translation gradient has norm at most
   1/(4k). The implementation samples an estimated gradient of a discrete distance field.
   Complete separation can still yield a direction, but symmetry or saturation can suppress it.
"""
import math

import cv2
import numpy as np


def as_bool(mask):
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.dtype == bool:
        return m
    if m.dtype == np.uint8:
        return m > (127 if m.max() > 1 else 0)   # 0/255 images and 0/1 arrays
    return m > 0.5


def moments(mask):
    """Area, centroid, covariance and principal axes (columns: major, minor; right-handed) of a mask."""
    ys, xs = np.nonzero(as_bool(mask))
    if xs.size == 0:
        raise ValueError("the mask is empty")
    c = np.array([xs.mean(), ys.mean()])
    X = np.stack([xs - c[0], ys - c[1]]).astype(np.float64)
    cov = X @ X.T / xs.size + np.eye(2) / 12.0  # + variance of a unit pixel: one-pixel-wide masks stay regular
    w, V = np.linalg.eigh(cov)
    axes = np.stack([V[:, 1], V[:, 0]], axis=1)
    if np.linalg.det(axes) < 0:
        axes[:, 1] = -axes[:, 1]
    return {"area": int(xs.size), "c": c, "cov": cov, "axes": axes, "len": np.sqrt(w[::-1])}


def similarity(center, scale=1.0, angle_deg=0.0, offset=(0.0, 0.0)):
    """2x3 matrix: rotate by angle and scale about `center`, then shift by `offset`."""
    a = math.radians(angle_deg)
    L = scale * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.asarray(center, dtype=np.float64)
    return np.hstack([L, (c - L @ c + np.asarray(offset, dtype=np.float64))[:, None]])


def compose(B, A):
    """The map 'A first, then B' for two 2x3 matrices."""
    A3, B3 = np.vstack([A, [0, 0, 1]]), np.vstack([B, [0, 0, 1]])
    return (B3 @ A3)[:2]


def warp_image(img, A, size):
    return cv2.warpAffine(img, np.asarray(A, dtype=np.float64), (size[1], size[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def warp_mask(mask, A, size):
    m = as_bool(mask).astype(np.uint8) * 255
    return cv2.warpAffine(m, np.asarray(A, dtype=np.float64), (size[1], size[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127


def dilate(mask, r):
    if r <= 0:
        return as_bool(mask)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(as_bool(mask).astype(np.uint8), k) > 0


def iou(a, b):
    a, b = as_bool(a), as_bool(b)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def ioa(defect, obj):
    d = as_bool(defect)
    n = d.sum()
    return float((d & as_bool(obj)).sum() / n) if n else 0.0


def fit_affine(ref_mask, tgt_mask, mode="match", max_aniso=3.0, cover_cap=3.0, elongated=1.25, max_scale=None):
    """2x3 matrix that maps reference-image coordinates onto the target region.
    translate : centroid onto centroid, shape and size of the reference kept
    similarity: + one scale (equal areas) and, if both shapes are elongated, a rotation onto the target's axis
    match     : + separate scales along the principal axes (second moments of the two masks agree)
    cover     : similarity, then enlarged until the warped reference covers the target region
    max_scale : if given, the linear scale is kept within [1/max_scale, max_scale]: a reference much larger
                than the region is then cut by the region's outline instead of being shrunk into it, and a much
                smaller one does not fill the region. Texture inside the defect keeps a believable size."""
    r, t = moments(ref_mask), moments(tgt_mask)
    if mode == "translate":
        L = np.eye(2)
    else:
        Ur, Ut = r["axes"].copy(), t["axes"].copy()
        er, et = r["len"][0] / r["len"][1], t["len"][0] / t["len"][1]
        if er < elongated and et < elongated:
            Ur = Ut = np.eye(2)            # both roundish: no rotation
        elif er < elongated:
            Ur = Ut                        # round reference: stretch along the target's axes, no rotation
        elif et < elongated:
            Ut = Ur
        elif np.trace(Ut @ Ur.T) < 0:      # the same axes rotated by 180 degrees: take the smaller rotation
            Ut = -Ut
        s_iso = math.sqrt(t["area"] / r["area"])
        if max_scale is not None:
            s_iso = float(np.clip(s_iso, 1.0 / max_scale, max_scale))
        if mode == "match":
            sc = t["len"] / r["len"]
            ratio = float(np.clip(sc[0] / sc[1], 1.0 / max_aniso, max_aniso))
            sc = s_iso * np.array([math.sqrt(ratio), 1.0 / math.sqrt(ratio)])  # area kept equal to the target's
            L = Ut @ np.diag(sc) @ Ur.T
        elif mode in ("similarity", "cover"):
            L = s_iso * (Ut @ Ur.T)
        else:
            raise ValueError(f"unknown mode {mode!r}")
    A = np.hstack([L, (t["c"] - L @ r["c"])[:, None]])
    if mode == "cover":
        tgt = as_bool(tgt_mask)
        f = 1.0
        while f < cover_cap:
            if (warp_mask(ref_mask, A, tgt.shape) & tgt).sum() >= 0.98 * tgt.sum():
                break
            f *= 1.08
            A = np.hstack([f * L, (t["c"] - f * L @ r["c"])[:, None]])
    return A


def solidity(mask):
    """Mask area / area of its convex hull: near 1 for compact shapes and straight strokes, small for thin
    curved or branching shapes (cracks), whose area and second moments say little about where they are."""
    m = as_bool(mask)
    pts = cv2.findNonZero(m.astype(np.uint8))
    if pts is None:
        return 0.0
    hull_area = cv2.contourArea(cv2.convexHull(pts))
    return float(min(1.0, m.sum() / max(hull_area, 1.0)))


def components(mask, min_area=30, min_share=0.02):
    """Connected parts of a mask, largest first; specks (< min_area pixels or < min_share of the largest) dropped.
    Many reference masks hold several separate defects (holes, stains): each of them is a defect of its own."""
    m = as_bool(mask).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return [m > 0]
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = [k for k in np.argsort(-areas) if areas[k] >= max(min_area, min_share * areas.max())]
    keep = keep or [int(np.argmax(areas))]      # only specks (a few pixels each): the largest of them
    return [lab == (k + 1) for k in keep]


def fit_overlap(ref_mask, tgt_mask, scale=1.0, angle_step=15, rotation_penalty=0.03):
    """Rotation and translation (at the given scale) that put as much of the reference mask as possible
    inside the target region: for every angle the best shift is the maximum of the cross-correlation of
    the two masks (FFT, at half resolution). Meant for thin curved defects: a piece of the crack is laid
    through the drawn region at its own width, instead of the whole crack being squeezed into it.
    Returns (2x3 matrix, {"angle", "coverage" = share of the target covered, "used" = share of the reference used})."""
    ref, tgt = as_bool(ref_mask), as_bool(tgt_mask)
    H, W = tgt.shape
    c = moments(ref)["c"]
    h = 0.5                                        # search resolution
    P = int(2 * max(H, W))                         # canvas at half resolution = 4x the image side: no wrap-around
    T = np.zeros((P, P), np.float32)
    small = cv2.resize(tgt.astype(np.float32), (int(W * h), int(H * h)), interpolation=cv2.INTER_AREA)
    T[:small.shape[0], :small.shape[1]] = small
    FT = np.fft.rfft2(T)
    S = np.diag([h, h])
    best = None
    for ang in range(0, 360, int(angle_step)):
        A0 = similarity(c, scale, ang)                                   # about the reference centroid
        A0h = np.hstack([S @ A0[:, :2], (S @ A0[:, 2] + (P / 2 - h * c))[:, None]])   # ... to the canvas centre
        R = cv2.warpAffine(ref.astype(np.float32), A0h, (P, P), flags=cv2.INTER_LINEAR)
        corr = np.fft.irfft2(FT * np.conj(np.fft.rfft2(R)), s=(P, P))
        k = int(np.argmax(corr))
        dy, dx = divmod(k, P)
        # the shift is known modulo P. The reference centroid may have to lie outside the image (a mask of
        # several blobs, one of them in the region), so shifts are read in [-3P/4, P/4): centroid positions
        # from -P/4 to 3P/4 on the canvas, i.e. from one image side before the image to two sides after it
        dy, dx = (dy - P if dy >= P // 4 else dy), (dx - P if dx >= P // 4 else dx)
        raw = float(corr.flat[k])
        score = raw * (1.0 - rotation_penalty * min(ang, 360 - ang) / 180.0)
        if best is None or score > best[0]:
            best = (score, ang, dx, dy)
    _, ang, dx, dy = best
    # centroid: c -> canvas centre (half res) + shift, back to full resolution
    target_c = (np.array([P / 2 + dx, P / 2 + dy])) / h
    A = similarity(c, scale, ang, offset=target_c - c)
    w = warp_mask(ref, A, (H, W))
    inter = float((w & tgt).sum())
    return A, {"angle": int(ang), "coverage": inter / max(float(tgt.sum()), 1.0),
               "used": inter / max(float(ref.sum()) * scale * scale, 1.0)}


# ----------------------------------------------------------------------------- IoA placement
def signed_distance(mask):
    """Signed Euclidean distance to the mask boundary in pixels: negative inside, positive outside."""
    m = as_bool(mask).astype(np.uint8)
    if not m.any():
        raise ValueError("the object mask is empty")
    inside = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64)
    if m.all():
        return -(inside - 0.5)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64)
    return np.where(m > 0, -(inside - 0.5), outside - 0.5)  # the boundary lies half a pixel from both sides


def _bilinear(f, x, y):
    h, w = f.shape
    xc, yc = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(xc).astype(int), np.floor(yc).astype(int)
    ax, ay = xc - x0, yc - y0
    return (f[y0, x0] * (1 - ax) * (1 - ay) + f[y0, x0 + 1] * ax * (1 - ay)
            + f[y0 + 1, x0] * (1 - ax) * ay + f[y0 + 1, x0 + 1] * ax * ay)


def ioa_energy(pts, sdf, grad_xy, t, kappa):
    """Soft energy, approximate translation gradient and hard IoA for shifted defect points."""
    x, y = pts[0] + t[0], pts[1] + t[1]
    h, w = sdf.shape
    out = np.hypot(x - np.clip(x, 0, w - 1), y - np.clip(y, 0, h - 1))  # points shifted out of the image
    d = _bilinear(sdf, x, y) + out
    z = np.clip(-d / kappa, -60, 60)
    s = 1.0 / (1.0 + np.exp(-z))
    wgt = s * (1.0 - s)
    g = np.array([(wgt * _bilinear(grad_xy[0], x, y)).mean(), (wgt * _bilinear(grad_xy[1], x, y)).mean()]) / kappa
    return 1.0 - s.mean(), g, float((d <= 0).mean())


def place_on_object(defect_mask, object_mask, t0=(0.0, 0.0), tau=0.98, kappa_min=2.0, max_iter=400, max_points=4000):
    """Translation t (pixels, x then y) that brings the defect mask onto the object: gradient descent on E_k
    with step 8 k^2 times the sampled translation gradient. The adaptive k follows the distance of
    the defect pixels still outside the object and never drops below kappa_min.
    Returns (t, history) with history rows (iteration, kappa, E, hard IoA, tx, ty)."""
    ys, xs = np.nonzero(as_bool(defect_mask))
    if xs.size == 0:
        raise ValueError("the defect mask is empty")
    if xs.size > max_points:
        sel = np.linspace(0, xs.size - 1, max_points).astype(int)
        xs, ys = xs[sel], ys[sel]
    pts = (xs.astype(np.float64), ys.astype(np.float64))
    sdf = signed_distance(object_mask)
    gy, gx = np.gradient(sdf)
    t = np.array(t0, dtype=np.float64)
    hist = []
    for it in range(max_iter):
        x, y = pts[0] + t[0], pts[1] + t[1]
        h, w = sdf.shape
        d = _bilinear(sdf, x, y) + np.hypot(x - np.clip(x, 0, w - 1), y - np.clip(y, 0, h - 1))
        kappa = max(kappa_min, 0.5 * float(np.maximum(d, 0).mean()))
        E, g, hard = ioa_energy(pts, sdf, (gx, gy), t, kappa)
        hist.append((it, kappa, float(E), hard, float(t[0]), float(t[1])))
        if hard >= tau or np.linalg.norm(g) < 1e-12:
            break
        t = t - 8.0 * kappa * kappa * g
    return t, hist


# ----------------------------------------------------------------------------- context-consistent placement
def context_search(ref_img, ref_mask, normal, A0, obj=None, res=256, angle_step=10.0, margin=None, offset_weight=0.5,
                   exclude=None):
    """Where in the normal image do the surroundings look like the surroundings of the defect in the reference?

    Template: a ring of `margin` pixels around the defect in the reference image (the defect itself is left out:
    at a valid target the normal image shows sound material there). Candidates: the placement A0 (reference ->
    normal image, from the fit) turned by an extra angle about the defect centroid and shifted so that the centroid
    lands on any pixel. For every candidate the dissimilarity between template and image under the ring is

        d = sqrt( mean_ring |(T - mean T) - (I - mean I)|^2  +  offset_weight^2 * |mean T - mean I|^2 )

    in grey levels (mean over the colour channels): the first term compares structure, the second the mean colour,
    with less weight because illumination differs between images. All shifts of one angle are obtained at once
    from FFT cross-correlations at reduced resolution (res x res; edges of the image replicated outside).

    exclude: further pixels of the reference image that are defect (other parts of its mask) and must not serve as context.
    Returns {"angles", "d" (n_angles, res, res), "in_image" and "on_object" (same shape: share of the defect that
    lies within the image / on the object; on_object is None without an object mask), "h" (res / image side),
    "c0" (defect centroid under A0), "A0", "margin"}.
    """
    ref_mask = as_bool(ref_mask)
    A0 = np.asarray(A0, dtype=np.float64)
    H, W = normal.shape[:2]
    h = res / float(max(H, W))
    mo = moments(ref_mask)
    c_r = mo["c"]
    sv = np.linalg.svd(A0[:, :2], compute_uv=False)
    c0 = A0[:, :2] @ c_r + A0[:, 2]
    if margin is None:
        margin = float(np.clip(0.75 * math.sqrt(mo["area"]), 20, 72))
    ring = dilate(ref_mask, int(round(margin))) & ~dilate(ref_mask if exclude is None else (ref_mask | as_bool(exclude)), 2)
    ys, xs = np.nonzero(ring)
    if xs.size < 20:
        raise ValueError("no surroundings left around the reference defect")
    r_t = float(np.hypot(xs - c_r[0], ys - c_r[1]).max()) * h * float(sv[0])
    P = int(min(math.ceil(r_t) + 2, res // 2))
    Pz = int(math.ceil((res + 2 * P) / 32.0) * 32)
    # the same low-pass for both images before they are subsampled
    blur = lambda im, f: cv2.GaussianBlur(im, (0, 0), 0.6 * f) if f > 1.2 else im   # noqa: E731
    small = cv2.resize(blur(normal.astype(np.float32), 1.0 / h), (res, res), interpolation=cv2.INTER_LINEAR)
    ref_f = blur(ref_img.astype(np.float32), 1.0 / (h * float(np.sqrt(sv[0] * sv[1]))))
    I = cv2.copyMakeBorder(small, P, Pz - res - P, P, Pz - res - P, cv2.BORDER_REPLICATE)
    V = np.zeros((Pz, Pz), np.float32)
    V[P:P + res, P:P + res] = 1.0
    FV, FO = np.fft.rfft2(V), None
    if obj is not None:
        O = np.zeros((Pz, Pz), np.float32)
        O[P:P + res, P:P + res] = cv2.resize(as_bool(obj).astype(np.float32), (res, res), interpolation=cv2.INTER_AREA)
        FO = np.fft.rfft2(O)
    FI = [np.fft.rfft2(I[..., c]) for c in range(3)]
    FI2 = np.fft.rfft2((I ** 2).sum(axis=2))
    yy, xx = np.mgrid[0:Pz, 0:Pz]
    near = np.hypot(xx - Pz // 2, yy - Pz // 2) <= P
    angles = np.arange(0.0, 360.0, float(angle_step))
    d = np.full((len(angles), res, res), np.inf, np.float32)
    in_image = np.zeros((len(angles), res, res), np.float32)
    on_object = None if FO is None else np.zeros((len(angles), res, res), np.float32)
    corr = lambda Fa, Fb: np.fft.irfft2(np.conj(Fa) * Fb, s=(Pz, Pz))[P:P + res, P:P + res]   # noqa: E731
    centre = np.array([Pz // 2, Pz // 2], dtype=np.float64)
    for k, ang in enumerate(angles):
        M = h * (compose(similarity(c0, 1.0, ang), A0)[:, :2])
        Ac = np.hstack([M, (centre - M @ c_r)[:, None]])
        warp = lambda a, border: cv2.warpAffine(a, Ac, (Pz, Pz), flags=cv2.INTER_LINEAR, borderMode=border)   # noqa: E731
        w = warp(ring.astype(np.float32), cv2.BORDER_CONSTANT) * near
        n = float(w.sum())
        if n < 20:
            continue
        T = warp(ref_f, cv2.BORDER_REFLECT_101)
        m = warp(ref_mask.astype(np.float32), cv2.BORDER_CONSTANT) * near
        mu_t = (T * w[..., None]).sum(axis=(0, 1)) / n
        Tc = (T - mu_t) * w[..., None]
        var_t = float(((T - mu_t) ** 2 * w[..., None]).sum() / n)
        FW = np.fft.rfft2(np.fft.ifftshift(w))
        mu_i = [corr(FW, FI[c]) / n for c in range(3)]
        var_i = corr(FW, FI2) / n - sum(v ** 2 for v in mu_i)
        FT = sum(np.conj(np.fft.rfft2(np.fft.ifftshift(Tc[..., c]))) * FI[c] for c in range(3))
        cross = np.fft.irfft2(FT, s=(Pz, Pz))[P:P + res, P:P + res] / n
        struct = np.maximum(var_t + var_i - 2.0 * cross, 0.0) / 3.0
        offset2 = sum((mu_i[c] - mu_t[c]) ** 2 for c in range(3)) / 3.0
        d[k] = np.sqrt(struct + offset_weight ** 2 * offset2)
        FM, area = np.fft.rfft2(np.fft.ifftshift(m)), max(float(m.sum()), 1e-6)
        in_image[k] = corr(FM, FV) / area
        if FO is not None:
            on_object[k] = corr(FM, FO) / area
    return {"angles": angles, "d": d, "in_image": in_image, "on_object": on_object, "h": h, "c0": c0, "A0": A0, "margin": margin}


def context_place(search, mode="nearest", rng=None, tol_abs=2.0, tol_rel=0.12, keep_abs=4.0, keep_rel=0.25, rot_cost=1.0,
                  min_in_image=0.9, min_on_object=0.25):
    """Choose a placement from context_search().

    nearest : keep A0 if its dissimilarity is within max(keep_abs, keep_rel * d_min) of the smallest one, d_min;
              otherwise the consistent candidate that is closest to A0 (pixels + rot_cost * degrees)
    best    : the most consistent candidate
    sample  : a random consistent candidate (rng)
    consistent = dissimilarity within max(tol_abs, tol_rel * d_min) of d_min.
    Candidates keep at least min_in_image of the defect inside the image and min_on_object of it on the object.
    The object condition is loose on purpose: a defect at the rim of an object (a missing tip) has a mask that
    reaches into the background, and the background is told apart by the comparison itself.
    Returns (A1, R, info): A1 = R o A0, R = the rigid correction in normal-image coordinates."""
    d, ang, h, c0, A0 = search["d"], search["angles"], search["h"], search["c0"], search["A0"]
    res = d.shape[-1]
    info = {"mode": mode, "moved": False, "shift": [0.0, 0.0], "rotation": 0.0}
    ok = (search["in_image"] >= min_in_image) & np.isfinite(d)
    if search["on_object"] is not None:
        ok &= search["on_object"] >= min_on_object
    if not ok.any():
        info["note"] = "no placement keeps the defect inside the image/object"
        return A0, similarity((0, 0)), info
    dv = np.where(ok, d, np.inf)
    d_min = float(dv.min())
    tol, keep = max(tol_abs, tol_rel * d_min), max(keep_abs, keep_rel * d_min)
    half = 0.5 - 0.5 * h                        # pixel i of the reduced image sits at (i + half) / h in the full image
    ix0, iy0 = int(round(c0[0] * h - half)), int(round(c0[1] * h - half))
    d0 = float(dv[0, iy0, ix0]) if 0 <= ix0 < res and 0 <= iy0 < res else float("inf")
    cand = dv <= d_min + tol
    info.update(d_before=None if not np.isfinite(d0) else round(d0, 2), d_min=round(d_min, 2), tolerance=round(tol, 2),
                candidates=int(cand.sum()), candidates_share=round(float(cand.sum() / max(ok.sum(), 1)), 4))
    if mode == "nearest" and d0 <= d_min + keep:
        info["d_after"] = info["d_before"]
        return A0, similarity((0, 0)), info
    ks, ys, xs = np.nonzero(cand)
    if mode == "best":
        j = int(np.argmin(dv[ks, ys, xs]))
    elif mode == "sample":
        j = int((rng or np.random.default_rng()).integers(len(ks)))
    elif mode == "nearest":
        turn = np.minimum(ang[ks], 360.0 - ang[ks])
        j = int(np.argmin(np.hypot(xs - c0[0] * h, ys - c0[1] * h) / h + rot_cost * turn))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    target = np.array([(xs[j] + half) / h, (ys[j] + half) / h])
    R = similarity(c0, 1.0, float(ang[ks[j]]), offset=target - c0)
    turn = float(ang[ks[j]])
    info.update(moved=True, shift=[round(float(target[0] - c0[0]), 1), round(float(target[1] - c0[1]), 1)],
                rotation=turn if turn <= 180 else turn - 360.0, d_after=round(float(dv[ks[j], ys[j], xs[j]]), 2))
    return compose(R, A0), R, info
