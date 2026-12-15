"""
gao2.core - reference-guided, training-free defect synthesis at an arbitrary target region.

Two parts:

build_plan()   (numpy/OpenCV, no model)  geometry and masks.
    The reference defect (image + mask) is carried by ONE affine map onto the target region of the normal
    image: image content and mask move together. Output: the pixel composite (reference defect pasted at
    the target), the defect mask at the target position, the region the model may repaint, the blend weights.

Gao2Generator.generate()   (Stable Diffusion inpainting, DDIM)  harmonisation / re-synthesis.
    z_c = E(composite), z_n = E(normal). Start from z_c noised to the level of `strength` (not from pure
    noise), then denoise with the inpainting UNet. After every step, with the SAME noise level as the
    current latent:
        outside the repaint region   z <- noised z_n                 (background kept)
        inside the defect, first `anchor` share of the steps   z <- noised z_c   (reference structure kept)
    The remaining steps run free inside the repaint region, so that seams, lighting and fine texture are
    produced by the model. Final image = blend(decoded, normal) with feathered weights; outside the repaint
    region the normal image is returned unchanged, pixel for pixel.

    Optional: cross-attention maps of chosen prompt tokens are recorded (real maps from the UNet), and an
    attention-guided latent update can be switched on (focus of the defect token inside the defect mask
    + contrast against the object token), for the mechanism study.
"""
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import geometry as G

ROOT = Path(__file__).resolve().parent.parent
SIZE = 512
MODEL_ID = "runwayml/stable-diffusion-inpainting"


def load_rgb(path, size=SIZE):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size)), dtype=np.uint8)


def load_mask(path, size=SIZE):
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.NEAREST)) > 127


def _ring_median(img, mask, inner=3, outer=15, limit=None, exclude=None):
    ring = G.dilate(mask, outer) & ~G.dilate(mask if exclude is None else (mask | exclude), inner)
    if limit is not None:
        ring &= limit
    if ring.sum() < 20:
        return None
    return np.median(img[ring].astype(np.float64), axis=0)


def context_shift(src, dst, defect, allowed, where, inner=3, outer=12, blur=9, max_pts=400, power=3.0):
    """Colour offsets that carry the surroundings of the defect in `src` (the warped reference image) onto
    the colours of `dst` (the normal image). The offset dst - src is measured on a band around the defect,
    where both images show sound material (local means; defect pixels of src left out), and is carried
    across the defect by inverse-distance weighting: an offset field that equals the measured offsets at the
    band and varies smoothly inside. Unlike one global shift it follows a background that changes across
    the defect. Returns an HxWx3 field that is zero outside `where`, or None when there is no usable band."""
    band = G.dilate(defect, outer) & ~G.dilate(defect, inner) & allowed
    if band.sum() < 30 or not where.any():
        return None
    w = (~G.dilate(defect, 1)).astype(np.float32)
    k = (blur, blur)
    src_m = cv2.blur(src.astype(np.float32) * w[..., None], k) / np.maximum(cv2.blur(w, k), 1e-3)[..., None]
    dst_m = cv2.blur(dst.astype(np.float32), k)
    by, bx = np.nonzero(band)
    sel = np.linspace(0, len(bx) - 1, min(max_pts, len(bx))).astype(int)
    by, bx = by[sel], bx[sel]
    d = dst_m[by, bx] - src_m[by, bx]                                   # (n, 3)
    py, px = np.nonzero(where)
    field = np.zeros(src.shape, np.float32)
    for i in range(0, len(px), 20000):                                   # in blocks: memory stays small
        d2 = (py[i:i + 20000, None] - by[None]).astype(np.float32) ** 2 + (px[i:i + 20000, None] - bx[None]).astype(np.float32) ** 2
        wgt = 1.0 / (d2 + 1.0) ** (power / 2.0)
        field[py[i:i + 20000], px[i:i + 20000]] = (wgt @ d) / wgt.sum(1, keepdims=True)
    return field


def context_difference(normal, ref_img, ref_mask, A, paste, obj=None, inner=3, outer=14):
    """How different the surroundings of the defect are in the reference image and at the target position:
    mean difference in grey levels, after removal of the mean colour offset, between the reference image
    carried by the map A and the normal image, over a ring of `outer` pixels around the pasted defect (local
    9x9 means). Small: the defect sits on the kind of background it came from. Large: another part of the
    object, another colour or another phase of a pattern - the pasted pixels will not fit their surroundings."""
    H, W = paste.shape
    full = G.warp_mask(ref_mask, A, (H, W))
    ring = G.dilate(paste, outer) & ~G.dilate(full | paste, inner) & G.warp_mask(np.ones_like(ref_mask), A, (H, W))
    if obj is not None:
        ring &= obj
    if ring.sum() < 30:
        return None
    k = (9, 9)
    d = cv2.blur(G.warp_image(ref_img, A, (H, W)).astype(np.float32), k)[ring] - cv2.blur(normal.astype(np.float32), k)[ring]
    d -= np.median(d, axis=0)
    return round(float(np.abs(d).max(axis=1).mean()), 2)


def choose_window(edit_mask, zoom="auto", min_side=160, context=1.6):
    """Square window (x0, y0, side) around the repaint region that is enlarged to the model's resolution.
    A small defect then covers enough latent cells (the VAE compresses 8x) not to be smoothed away.
    zoom=1 (or a region that already fills most of the image): the whole image."""
    H, W = edit_mask.shape
    full = (0, 0, min(H, W))
    if zoom in (1, "off", None) or H != W:
        return full
    x, y, w, h = cv2.boundingRect(G.as_bool(edit_mask).astype(np.uint8))
    side = max(int(math.ceil(max(w, h) * context / 8.0) * 8), int(min_side))
    if side >= 0.85 * H:
        return full
    x0 = int(round(min(max(x + w / 2.0 - side / 2.0, 0), W - side)))
    y0 = int(round(min(max(y + h / 2.0 - side / 2.0, 0), H - side)))
    return x0, y0, side


def build_plan(normal, ref_img, ref_mask, target_mask=None, mode="auto", offset=(0.0, 0.0), scale=1.0, angle=0.0,
               object_mask=None, snap=False, clip_to_object=True, color_match=True, edit_margin=12, feather=6,
               max_pieces=4, auto_max_scale=1.8, auto_max_aniso=2.0, context="off", context_seed=0,
               context_tolerance=(2.0, 0.12), context_margin=None):
    """Geometry and masks for one synthesis.

    normal, ref_img : HxWx3 uint8 (same size).   ref_mask : HxW, defect in the reference image.
    target_mask     : HxW region drawn on the normal image, or None.
        given -> the reference is fitted to it and, except for mode "translate", cut to the drawn outline:
                 match / similarity / cover : fit_affine (position, size, orientation from the masks' moments);
                 overlap : fit_overlap (a piece of the reference laid through the region at `scale`, for thin
                           curved defects such as cracks). If the drawn region is itself a thin stroke that one
                           rigid piece cannot follow (a bend, a zigzag), further pieces are laid into what is
                           left of the stroke, up to max_pieces;
                 auto    : match for compact reference masks (solidity >= 0.5), overlap for thin curved ones,
                           and overlap whenever match would leave less than half of the region covered. A
                           reference mask made of several separate defects is not one shape: the defect
                           nearest in area to the drawn region is taken and fitted by itself. In auto the
                           deformation of "match" is bounded (scale within 1/auto_max_scale..auto_max_scale,
                           axis ratio changed by at most auto_max_aniso); what does not fit is cut by the outline.
        None  -> the reference shape is used, scaled and rotated about its centroid and shifted by `offset`.
    object_mask     : HxW foreground of the normal image (optional). snap=True moves the defect onto the
                      object (place_on_object); clip_to_object removes what still falls outside.
    context         : "off", or a correction of the position by the surroundings (geometry.context_search): the ring
                      around the defect in the reference image is compared with the normal image at every position
                      and rotation.  "nearest" = leave the placement alone if its surroundings are as consistent as
                      anywhere, otherwise move it to the closest consistent one;  "best" = the most consistent one;
                      "sample" = a random consistent one (context_seed). Replaces snap. One placement only.
    color_match     : True  = one colour shift for the whole defect (median of the surroundings, at most 20 levels);
                      "local" = an offset field measured around the defect and carried across it (context_shift);
                      False = the reference pixels as they are.
    """
    normal = np.ascontiguousarray(normal)
    H, W = normal.shape[:2]
    ref_mask = G.as_bool(ref_mask)
    if not ref_mask.any():
        raise ValueError("the reference defect mask is empty")
    obj = G.as_bool(object_mask) if object_mask is not None else None
    if obj is not None and not obj.any():
        obj = None
    info = {"snap_shift": [0.0, 0.0]}
    ref_fit = ref_mask                               # the part of the reference mask that is used
    placements = []                                  # [(2x3 matrix, mask of this piece on the normal image)]
    if target_mask is not None:
        target_mask = G.as_bool(target_mask)
        if target_mask.sum() < 9:
            raise ValueError("the drawn region is empty or too small")
        use = mode
        if mode == "auto":
            comps = G.components(ref_mask)
            if len(comps) > 1 or comps[0].sum() < ref_mask.sum():   # several separate defects: the one nearest in size
                ta = float(target_mask.sum())
                ref_fit = min(comps, key=lambda c: abs(math.log(c.sum() / ta)))
                info["component"] = {"count": len(comps), "area": int(ref_fit.sum())}
            info["solidity"] = G.solidity(ref_fit)
            use = "match" if info["solidity"] >= 0.5 else "overlap"
        else:
            info["solidity"] = G.solidity(ref_mask)
        if use != "overlap":
            if mode == "auto":   # bounded deformation: the defect is not squeezed or blown up beyond recognition
                A = G.fit_affine(ref_fit, target_mask, use, max_aniso=auto_max_aniso, max_scale=auto_max_scale)
            else:
                A = G.fit_affine(ref_fit, target_mask, use)
            if mode == "auto":
                cov = float((G.warp_mask(ref_fit, A, (H, W)) & target_mask).sum() / target_mask.sum())
                if cov < 0.5 and G.fit_overlap(ref_mask, target_mask, scale=scale)[1]["coverage"] > cov:
                    use = "overlap"
        if use == "overlap":
            ref_fit = ref_mask
        if use == "overlap":
            region = target_mask & obj if (obj is not None and clip_to_object) else target_mask
            if region.sum() < 9:
                raise ValueError("the drawn region lies outside the object")
            half_t = float(cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3).max())
            half_r = float(cv2.distanceTransform(ref_mask.astype(np.uint8), cv2.DIST_L2, 3).max()) * scale
            # a stroke: long compared with its width, and not much wider than the defect itself
            stroke_like = region.sum() >= 4.0 * (2.0 * half_t) ** 2 and half_t <= 3.0 * half_r
            remaining, fits = region.copy(), []
            for k in range(max_pieces if stroke_like else 1):
                A, fo = G.fit_overlap(ref_mask, remaining, scale=scale)
                piece = G.warp_mask(ref_mask, A, (H, W)) & remaining
                if k > 0 and piece.sum() < max(150, 0.08 * region.sum()):
                    break
                placements.append((A, piece))
                fits.append(fo)
                remaining = remaining & ~G.dilate(piece, 6)
                if remaining.sum() < 0.15 * region.sum():
                    break
            info["overlap"] = {"pieces": len(placements), "angles": [f["angle"] for f in fits], "stroke_like": bool(stroke_like)}
        info["mode"] = use
    else:
        A = G.similarity(G.moments(ref_mask)["c"], scale, angle, offset)
        info["mode"] = "reference_shape"
    if not placements:                               # one placement: optional IoA snap, cut to the drawn outline
        paste = G.warp_mask(ref_fit, A, (H, W))
        if context != "off":
            sr = G.context_search(ref_img, ref_fit, normal, A, obj=obj if clip_to_object else None, margin=context_margin,
                                  exclude=ref_mask)
            A1, R, cinfo = G.context_place(sr, context, rng=np.random.default_rng(int(context_seed)),
                                           tol_abs=context_tolerance[0], tol_rel=context_tolerance[1])
            info["context"] = cinfo
            if cinfo["moved"]:
                A, paste = A1, G.warp_mask(ref_fit, A1, (H, W))
                if target_mask is not None:
                    target_mask = G.warp_mask(target_mask, R, (H, W))
        elif obj is not None and snap and paste.any():
            t, hist = G.place_on_object(paste, obj)
            if np.abs(t).max() >= 0.5:
                A = G.compose(G.similarity((0, 0), offset=t), A)
                paste = G.warp_mask(ref_fit, A, (H, W))
                if target_mask is not None:
                    target_mask = G.warp_mask(target_mask, G.similarity((0, 0), offset=t), (H, W))
            info["snap_shift"] = [float(t[0]), float(t[1])]
            info["snap_iterations"] = len(hist)
        if target_mask is not None and info["mode"] != "translate":
            paste &= target_mask
        placements = [(A, paste)]
    paste = np.zeros((H, W), dtype=bool)
    for _, piece in placements:
        paste |= piece
    if obj is not None:
        info["ioa_before_clip"] = G.ioa(paste, obj)
        if clip_to_object:
            paste &= obj
    if paste.sum() < 4:
        raise ValueError("no defect area is left at the target position (outside the image or outside the object)")

    shift = np.zeros(3)
    if color_match:  # shift the reference towards the colour of the target's surroundings (median, at most 20 levels)
        mr = _ring_median(ref_img, ref_fit, exclude=ref_mask)
        mt = _ring_median(normal, paste, limit=obj)
        if mr is not None and mt is not None:
            shift = np.clip(mt - mr, -20, 20)
            info["color_shift"] = [float(v) for v in shift]
    warped = normal.astype(np.float64).copy()
    n_local = 0
    for A_k, piece in placements:
        near = G.dilate(piece & paste, 2)
        wr = G.warp_image(ref_img, A_k, (H, W)).astype(np.float64)
        field = None
        if color_match == "local":
            allowed = G.warp_mask(np.ones_like(ref_mask), A_k, (H, W))
            if obj is not None:
                allowed &= obj
            field = context_shift(wr, normal, G.warp_mask(ref_mask, A_k, (H, W)), allowed, near)
        if field is not None:
            n_local += 1
            warped[near] = np.clip(wr + field, 0, 255)[near]
        else:
            warped[near] = np.clip(wr + shift, 0, 255)[near]
    if color_match == "local":
        info["color_local"] = n_local
    a = cv2.GaussianBlur(paste.astype(np.float32), (0, 0), 1.2)
    a = np.clip(np.maximum(a, 0) * G.dilate(paste, 2), 0, 1)[..., None]
    a = np.where(paste[..., None], np.maximum(a, 0.85), a)
    composite = np.clip(a * warped + (1 - a) * normal, 0, 255).round().astype(np.uint8)

    edit = G.dilate(paste, edit_margin)
    blend = cv2.GaussianBlur(edit.astype(np.float32), (0, 0), max(feather, 1) / 2.0)
    blend = np.clip((blend - 0.5) * 2.0, 0, 1) * edit   # 0 at the edge of the repaint region and outside, 1 well inside
    A = placements[0][0]
    info["context_diff"] = context_difference(normal, ref_img, ref_mask, A, paste, obj)
    info.update(affine=[[float(v) for v in row] for row in A], paste_area=int(paste.sum()),
                paste_area_frac=float(paste.mean()), edit_area_frac=float(edit.mean()))
    return {"normal": normal, "composite": composite, "paste_mask": paste, "edit_mask": edit, "blend": blend,
            "warped_ref": warped.round().astype(np.uint8), "affine": A, "info": info}


def paste_only(plan):
    """The result without the diffusion model: the pixel composite and its mask."""
    return {"image": plan["composite"].copy(), "mask": plan["paste_mask"].astype(np.uint8) * 255}


def find_tokens(tokenizer, prompt, phrase):
    """Positions of `phrase` among the tokens of `prompt` (position 0 is the start token)."""
    ids = tokenizer(prompt, truncation=True, max_length=tokenizer.model_max_length).input_ids
    sub = tokenizer(phrase, add_special_tokens=False).input_ids
    for i in range(1, len(ids) - len(sub) + 1):
        if ids[i:i + len(sub)] == sub:
            return list(range(i, i + len(sub)))
    return []


class _AttnStore:
    def __init__(self):
        self.keep_graph = False
        self.maps = {}

    def reset(self, keep_graph=False):
        self.keep_graph = keep_graph
        self.maps = {}

    def add(self, probs, batch, heads):
        n = probs.shape[1]
        if n not in (256, 1024):          # 16x16 and 32x32 layers
            return
        p = probs.reshape(batch, heads, n, probs.shape[-1]).mean(1)[-1]   # last batch entry = text-conditioned
        self.maps.setdefault(n, []).append(p.float() if self.keep_graph else p.detach().float())

    def mean_map(self, n):
        import torch
        return torch.stack(self.maps[n]).mean(0) if self.maps.get(n) else None


class _CrossAttnProcessor:
    """Plain attention (as diffusers' AttnProcessor) that also hands the attention probabilities to a store."""

    def __init__(self, store):
        self.store = store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kwargs):
        import torch
        batch = hidden_states.shape[0]
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        q = attn.head_to_batch_dim(attn.to_q(hidden_states))
        k = attn.head_to_batch_dim(attn.to_k(ctx))
        v = attn.head_to_batch_dim(attn.to_v(ctx))
        probs = attn.get_attention_scores(q, k, attention_mask)
        self.store.add(probs, batch, attn.heads)
        out = attn.batch_to_head_dim(torch.bmm(probs, v))
        out = attn.to_out[0](out)
        return attn.to_out[1](out)


class Gao2Generator:
    def __init__(self, model_id=None, cache_dir=None, device=None, log=print):
        try:
            import torch
            from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Install gao2/requirements-diffusion.txt to enable refinement. "
                "启用扩散细化前，请安装 gao2/requirements-diffusion.txt 中的依赖。"
            ) from exc
        self.torch = torch
        self.log = log
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        if model_id is None:
            folder = os.environ.get("GAO2_MODEL_DIR")
            plain = Path(folder).expanduser() if folder else ROOT / "models_plain" / "stable-diffusion-inpainting"
            if (plain / "model_index.json").is_file():
                model_id = str(plain.resolve())
            elif not folder and (ROOT / "models" / ("models--" + MODEL_ID.replace("/", "--"))).is_dir():
                model_id = MODEL_ID
            else:
                raise FileNotFoundError(
                    "Set GAO2_MODEL_DIR to a local inpainting directory containing model_index.json. "
                    "请将 GAO2_MODEL_DIR 设为含 model_index.json 的本地修复模型目录。"
                )
        if cache_dir is None and not Path(model_id).exists():
            cache_dir = str(ROOT / "models")
        kw = dict(torch_dtype=self.dtype, cache_dir=cache_dir, safety_checker=None)
        t0 = time.time()
        pipe = StableDiffusionInpaintPipeline.from_pretrained(model_id, local_files_only=True, **kw)
        self.vae, self.unet = pipe.vae.to(self.device), pipe.unet.to(self.device)
        self.text_encoder, self.tokenizer = pipe.text_encoder.to(self.device), pipe.tokenizer
        for m in (self.vae, self.unet, self.text_encoder):
            m.requires_grad_(False)
            m.eval()
        self.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        self.sf = float(self.vae.config.scaling_factor)
        self.model_id = model_id
        self._store = _AttnStore()
        self._default_procs = None
        log(f"model loaded in {time.time() - t0:.1f} s on {self.device} ({self.dtype})")

    # ------------------------------------------------------------------ building blocks
    def _to_tensor(self, img):
        pixels = np.require(img, requirements=["C", "W"])
        t = self.torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 127.5 - 1.0
        return t.to(self.device, self.dtype)

    def encode(self, x):
        with self.torch.no_grad():
            return self.vae.encode(x).latent_dist.mean * self.sf

    def decode(self, z):
        with self.torch.no_grad():
            x = self.vae.decode(z / self.sf).sample
        x = ((x.float() / 2 + 0.5).clamp(0, 1) * 255).round()
        return x[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8)

    def embed(self, prompt):
        tok = self.tokenizer(prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt")
        with self.torch.no_grad():
            return self.text_encoder(tok.input_ids.to(self.device))[0]

    def _attn_on(self):
        if self._default_procs is None:
            self._default_procs = dict(self.unet.attn_processors)
        procs = {name: (_CrossAttnProcessor(self._store) if name.endswith("attn2.processor") else p)
                 for name, p in self._default_procs.items()}
        self.unet.set_attn_processor(procs)

    def _attn_off(self):
        if self._default_procs is not None:
            self.unet.set_attn_processor(dict(self._default_procs))

    # ------------------------------------------------------------------ synthesis
    def generate(self, plan, prompt, strength=0.4, anchor=0.5, steps=50, cfg=5.0, seed=0, object_phrase=None,
                 defect_phrase=None, record_attention=False, guide_eta=0.0, guide_iters=1, guide_share=0.5,
                 guide_contrast=1.0, guide_after_anchor=False, zoom="auto", progress=None):
        """Returns {"image", "mask", "raw", "seconds", "info"} (+ "attention" when recorded).
        zoom    : "auto" = work on a window around the defect enlarged to the model's resolution; 1 = whole image.
        strength: share of the diffusion trajectory that is run (0 = pixel composite, no model).
        anchor  : share of the run steps during which the defect interior is tied to the reference.
        guide_eta > 0 switches the attention-guided latent update on (needs object_phrase and defect_phrase). It acts on
        guide_share of the run steps: the first ones, or with guide_after_anchor the ones that follow the anchored steps.
        While the defect interior is anchored it is reset to the reference after every step, so an update made there is
        discarded; guidance after the anchor phase is the setting in which it can change the defect itself."""
        torch = self.torch
        F = torch.nn.functional
        t_begin = time.time()
        normal, comp = plan["normal"], plan["composite"]
        mask_u8 = plan["paste_mask"].astype(np.uint8) * 255
        info = dict(plan["info"], prompt=prompt, strength=strength, anchor=anchor, steps=steps, cfg=cfg, seed=seed)
        if strength <= 0:
            return {"image": comp.copy(), "mask": mask_u8, "raw": comp.copy(), "seconds": 0.0, "info": info}

        x0, y0, side = choose_window(plan["edit_mask"], zoom)
        info["window"] = [x0, y0, side]
        win = (slice(y0, y0 + side), slice(x0, x0 + side))

        def cut(a, interp):
            a = np.ascontiguousarray(a[win])
            return a if side == SIZE else cv2.resize(a, (SIZE, SIZE), interpolation=interp)

        normal_w, comp_w = cut(normal, cv2.INTER_CUBIC), cut(comp, cv2.INTER_CUBIC)
        edit_w = cut(plan["edit_mask"].astype(np.uint8), cv2.INTER_NEAREST) > 0
        paste_w = cut(plan["paste_mask"].astype(np.uint8), cv2.INTER_NEAREST) > 0
        x_n, x_c = self._to_tensor(normal_w), self._to_tensor(comp_w)
        z_n, z_c = self.encode(x_n), self.encode(x_c)
        h, w = z_n.shape[-2:]
        edit_px = torch.from_numpy(edit_w.astype(np.float32))[None, None].to(self.device)
        paste_px = torch.from_numpy(paste_w.astype(np.float32))[None, None].to(self.device)
        m_edit = (F.interpolate(edit_px, size=(h, w), mode="area") > 0).to(self.dtype)       # any coverage
        m_core = (F.interpolate(paste_px, size=(h, w), mode="area") >= 0.3).to(self.dtype)   # defect cells
        z_masked = self.encode(x_n * (1 - edit_px).to(self.dtype))     # inpainting input: region blanked
        emb_c, emb_u = self.embed(prompt), self.embed("")
        emb2 = torch.cat([emb_u, emb_c])

        self.scheduler.set_timesteps(steps, device=self.device)
        ts = self.scheduler.timesteps
        ts = ts[min(int(round(steps * (1 - strength))), steps - 1):]
        n_anchor = int(round(anchor * len(ts)))
        alphas = self.scheduler.alphas_cumprod
        noise = torch.randn(z_n.shape, generator=torch.Generator("cpu").manual_seed(int(seed))).to(self.device, self.dtype)

        def renoise(z0, t):
            a = float(alphas[int(t)])
            return math.sqrt(a) * z0 + math.sqrt(1 - a) * noise

        idx_obj = find_tokens(self.tokenizer, prompt, object_phrase) if object_phrase else []
        idx_def = find_tokens(self.tokenizer, prompt, defect_phrase) if defect_phrase else []
        info.update(tokens_object=idx_obj, tokens_defect=idx_def)
        guiding = guide_eta > 0 and bool(idx_def)
        want_attn = record_attention or guiding
        attn_log, guide_log = [], []
        m16 = F.interpolate(paste_px, size=(16, 16), mode="area").flatten().float()
        guide_from = n_anchor if guide_after_anchor else 0
        info.update(guide_eta=guide_eta, guide_from=guide_from if guiding else None)
        if want_attn:
            self._attn_on()
        try:
            z = m_edit * renoise(z_c, ts[0]) + (1 - m_edit) * renoise(z_n, ts[0])
            for i, t in enumerate(ts):
                if guiding and guide_from <= i < guide_from + int(math.ceil(guide_share * len(ts))):
                    z, gl = self._guide(z, t, emb_c, m_edit, z_masked, m16, idx_def, idx_obj, guide_eta, guide_iters,
                                        guide_contrast, float(alphas[int(t)]))
                    guide_log.append(gl)
                with torch.no_grad():
                    self._store.reset()
                    zin = self.scheduler.scale_model_input(torch.cat([z, z]), t)
                    unet_in = torch.cat([zin, torch.cat([m_edit, m_edit]), torch.cat([z_masked, z_masked])], dim=1)
                    eps = self.unet(unet_in, t, encoder_hidden_states=emb2).sample
                    eps_u, eps_c = eps.chunk(2)
                    z = self.scheduler.step(eps_u + cfg * (eps_c - eps_u), t, z).prev_sample
                    last = i == len(ts) - 1
                    z = m_edit * z + (1 - m_edit) * (z_n if last else renoise(z_n, ts[i + 1]))
                    if i < n_anchor and not last:
                        z = m_core * renoise(z_c, ts[i + 1]) + (1 - m_core) * z
                    if record_attention:
                        a16 = self._store.mean_map(256)
                        if a16 is not None:
                            attn_log.append({"t": int(t),
                                             "object": a16[:, idx_obj].mean(1).reshape(16, 16).cpu().numpy() if idx_obj else None,
                                             "defect": a16[:, idx_def].mean(1).reshape(16, 16).cpu().numpy() if idx_def else None})
                if progress:
                    progress(i + 1, len(ts))
        finally:
            if want_attn:
                self._attn_off()
                self._store.reset()
        raw_w = self.decode(z)
        raw = normal.copy()
        raw[win] = raw_w if side == SIZE else cv2.resize(raw_w, (side, side), interpolation=cv2.INTER_AREA)
        b = plan["blend"][..., None].astype(np.float64)
        image = np.clip(b * raw + (1 - b) * normal, 0, 255).round().astype(np.uint8)
        out = {"image": image, "mask": mask_u8, "raw": raw, "seconds": round(time.time() - t_begin, 2), "info": info}
        if record_attention:
            out["attention"] = attn_log
        if guide_log:
            out["guide_log"] = guide_log
        return out

    def _guide(self, z, t, emb_c, m_edit, z_masked, m16, idx_def, idx_obj, eta, iters, contrast, alpha_t):
        """Attention-guided latent update at one step: descend
        L = (1 - share of the defect token's attention that falls inside the defect mask)
            + contrast * (-log(S_def / (S_def + S_obj))),   S_x = mean attention of token x inside the mask,
        with a step of eta * sqrt(1 - alpha_t) in units of the gradient's RMS, restricted to the repaint region."""
        torch = self.torch
        log = {"t": int(t), "loss": [], "share_in": []}
        for _ in range(max(1, int(iters))):
            zg = z.detach().clone().requires_grad_(True)
            self._store.reset(keep_graph=True)
            with torch.enable_grad():
                self.unet(torch.cat([zg, m_edit, z_masked], dim=1), t, encoder_hidden_states=emb_c)
                A = self._store.mean_map(256)
                a_def = A[:, idx_def].mean(1)
                share_in = (a_def * m16).sum() / (a_def.sum() + 1e-8)
                loss = 1 - share_in
                if idx_obj and contrast > 0:
                    s_def = (a_def * m16).sum() / (m16.sum() + 1e-8)
                    s_obj = (A[:, idx_obj].mean(1) * m16).sum() / (m16.sum() + 1e-8)
                    loss = loss + contrast * (-torch.log(s_def / (s_def + s_obj + 1e-8) + 1e-8))
                grad = torch.autograd.grad(loss * 100.0, zg)[0].float()
            self._store.reset()
            log["loss"].append(float(loss))
            log["share_in"].append(float(share_in))
            rms = grad.pow(2).mean().sqrt()
            if not torch.isfinite(rms) or float(rms) == 0.0:
                log["stopped"] = "zero or non-finite gradient"
                break
            z = (z.float() - eta * math.sqrt(1 - alpha_t) * (grad / rms) * m_edit.float()).to(self.dtype)
        return z.detach(), log
