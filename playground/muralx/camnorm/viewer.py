"""See what the pipeline does: every stage of a frame side by side.

Panels per camera row:
  raw          the camera frame, with the part that becomes the canonical view outlined (yellow)
  geometry     undistorted, warped to the canonical view
  colour       after the colour correction
  region       outside the table region greyed   (greyed pixels tinted magenta when overlay is on)
  background   static background greyed          (tinted cyan)
  reference    the profile's reference view, and a 50/50 blend with the result (alignment check)

Outputs: a PNG grid (one frame), an MP4 (a whole episode) and an HTML page with a frame slider (episode, sampled).
"""

from __future__ import annotations

import base64
import html
import json
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from .pipeline import Pipeline

PANEL_H = 240
REGION_TINT = np.array([255, 0, 255], np.float32)
BACKGROUND_TINT = np.array([0, 255, 255], np.float32)


def _fit(img: np.ndarray, h: int = PANEL_H) -> np.ndarray:
    w = round(img.shape[1] * h / img.shape[0])
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if img.shape[0] > h else cv2.INTER_LINEAR)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _tint(img: np.ndarray, mask: np.ndarray, colour: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    out[mask] = 0.45 * out[mask] + 0.55 * colour
    return out.astype(np.uint8)


def canonical_outline(pipe: Pipeline, camera: str, step: int = 4) -> np.ndarray:
    """The canonical view's border as a polyline in raw camera pixels."""
    mx, my = pipe.float_maps[camera]
    h, w = mx.shape
    edge = [(0, x) for x in range(0, w, step)] + [(y, w - 1) for y in range(0, h, step)] + \
           [(h - 1, x) for x in range(w - 1, -1, -step)] + [(y, 0) for y in range(h - 1, -1, -step)]
    return np.array([[mx[y, x], my[y, x]] for y, x in edge], np.float32)


def stage_panels(pipe: Pipeline, frame: np.ndarray, camera: str, overlay: bool = True,
                 reference: np.ndarray | None = None) -> list[np.ndarray]:
    """Labelled panels for one frame of one camera, all PANEL_H pixels high."""
    raw = frame.copy()
    if pipe.steps.geometry:
        pts = canonical_outline(pipe, camera)
        cv2.polylines(raw, [np.round(pts).astype(np.int32)], True, (255, 220, 0), 2, cv2.LINE_AA)
    panels = [_label(_fit(raw), f"{camera}: raw")]
    stages, greyed = pipe.stages(frame, camera, with_masks=True)
    for name, img in stages:
        if overlay and name in greyed:
            img = _tint(img, greyed[name], REGION_TINT if name == "region" else BACKGROUND_TINT)
        panels.append(_label(_fit(img), name + (" (tinted = greyed)" if overlay and name in greyed else "")))
    if reference is not None:
        final = stages[-1][1]
        panels.append(_label(_fit(reference), "profile reference"))
        if reference.shape == final.shape:
            panels.append(_label(_fit(cv2.addWeighted(final, 0.5, reference, 0.5, 0)), "result / reference blend"))
    return panels


def grid(rows: list[list[np.ndarray]], gap: int = 4) -> np.ndarray:
    widths = [sum(p.shape[1] for p in r) + gap * (len(r) - 1) for r in rows]
    W = max(widths)
    canvas = np.full((len(rows) * PANEL_H + gap * (len(rows) - 1), W, 3), 40, np.uint8)
    y = 0
    for r in rows:
        x = 0
        for p in r:
            canvas[y:y + PANEL_H, x:x + p.shape[1]] = p
            x += p.shape[1] + gap
        y += PANEL_H + gap
    return canvas


def frame_grid(pipe: Pipeline, frames: dict[str, np.ndarray], overlay: bool = True,
               references: dict[str, np.ndarray | None] | None = None) -> np.ndarray:
    references = references or {}
    return grid([stage_panels(pipe, f, cam, overlay, references.get(cam)) for cam, f in frames.items()])


def write_png(path: str | Path, img: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return path


def write_video(path: str | Path, grids: Iterable[np.ndarray], fps: int = 30) -> Path:
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = None
        for g in grids:
            g = g[: g.shape[0] // 2 * 2, : g.shape[1] // 2 * 2]  # yuv420p needs even sizes
            if s is None:
                codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
                s = c.add_stream(codec, rate=fps)
                s.width, s.height, s.pix_fmt = g.shape[1], g.shape[0], "yuv420p"
                if codec == "mpeg4":
                    s.bit_rate = 8_000_000
            for pkt in s.encode(av.VideoFrame.from_ndarray(g, format="rgb24")):
                c.mux(pkt)
        if s is not None:
            for pkt in s.encode():
                c.mux(pkt)
    return path


def write_html(path: str | Path, grids: list[np.ndarray], frame_ids: list[int], title: str,
               info: dict | None = None) -> Path:
    """A self-contained page: slider over the sampled frames, play button, the stage grid for each."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = []
    for g in grids:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(g, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        imgs.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
    info_html = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
                        for k, v in (info or {}).items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{background:#1e1e1e;color:#ddd;font:14px system-ui,sans-serif;margin:16px}}
img{{max-width:100%;image-rendering:auto}} .bar{{display:flex;gap:12px;align-items:center;margin:8px 0}}
input[type=range]{{flex:1}} table{{border-collapse:collapse;margin-top:12px}} td{{padding:2px 10px;border-bottom:1px solid #333}}
</style></head><body><h3>{html.escape(title)}</h3>
<div class="bar"><button id="play">play</button><input id="s" type="range" min="0" max="{len(imgs) - 1}" value="0">
<span id="lbl"></span></div><img id="im"><table>{info_html}</table>
<p>Yellow outline on raw: what becomes the canonical view. Magenta: greyed by the region mask. Cyan: greyed by the
background mask. Keys: arrows step, space plays.</p>
<script>const I={json.dumps(imgs)},F={json.dumps(frame_ids)};const s=document.getElementById('s'),im=document.getElementById('im'),
lb=document.getElementById('lbl'),pb=document.getElementById('play');let t=null;
function show(i){{s.value=i;im.src=I[i];lb.textContent='frame '+F[i]+'  ('+(+i+1)+'/'+I.length+')';}}
s.oninput=()=>show(s.value);function play(){{if(t){{clearInterval(t);t=null;pb.textContent='play';return;}}
pb.textContent='pause';t=setInterval(()=>show((+s.value+1)%I.length),150);}}pb.onclick=play;
document.onkeydown=e=>{{if(e.key==='ArrowRight')show(Math.min(I.length-1,+s.value+1));if(e.key==='ArrowLeft')show(Math.max(0,+s.value-1));
if(e.key===' '){{e.preventDefault();play();}}}};show(0);</script></body></html>"""
    path.write_text(page)
    return path


def view_episode(pipe: Pipeline, root: str | Path, episode: int, out_dir: str | Path, cameras=("top", "wrist"),
                 overlay: bool = True, html_frames: int = 60, video: bool = True,
                 references: dict | None = None) -> dict[str, Path]:
    """Stage view of a raw dataset episode: MP4 of every frame and an HTML page with up to html_frames samples."""
    from . import datasets

    meta = datasets.metadata(root)
    streams = [datasets.episode_frames(root, episode, cam, meta) for cam in cameras]
    n = int(meta.episodes[episode]["length"]) if meta.episodes is not None else None
    every = max(1, (n or html_frames) // html_frames)
    out_dir = Path(out_dir)
    sampled, ids = [], []

    def grids():
        for i, frs in enumerate(zip(*streams)):
            g = frame_grid(pipe, dict(zip(cameras, frs)), overlay, references)
            if i % every == 0 and len(sampled) < html_frames:
                sampled.append(cv2.resize(g, (g.shape[1] * 2 // 3, g.shape[0] * 2 // 3), interpolation=cv2.INTER_AREA))
                ids.append(i)
            yield g

    out = {}
    if video:
        out["video"] = write_video(out_dir / f"episode_{episode:03d}_stages.mp4", grids(), fps=int(meta.fps))
    else:
        for _ in grids():
            pass
    out["html"] = write_html(out_dir / f"episode_{episode:03d}_stages.html", sampled, ids,
                             f"camnorm stages: {Path(root).name} episode {episode}",
                             {"profile": f"{pipe.profile.id} ({pipe.profile.hash})", "rig": pipe.calib.rig,
                              "steps": {k: v for k, v in pipe.steps.__dict__.items() if isinstance(v, bool)}})
    return out
