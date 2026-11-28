"""Shared, GPU-independent progress text for every processing stage."""
from ..i18n import tr


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, remaining = divmod(seconds, 3600)
    minutes, seconds = divmod(remaining, 60)
    return f"{hours} h {minutes:02d} min {seconds:02d} s" if hours else f"{minutes} min {seconds:02d} s"


def progress_text(progress):
    if progress.stage == "muxing": return tr("Assemblage audio / vidéo…")
    rate = tr("{rate:.1f} i/s", rate=progress.fps) if progress.fps > 0 else tr("débit en cours de mesure")
    eta = tr("reste ≈ {duration}", duration=duration(progress.eta_seconds)) if progress.fps > 0 else tr("temps restant : estimation en cours…")
    return tr("{done:,} / {total:,} images · {rate} · écoulé {elapsed} · {eta}",
              done=progress.frames_done, total=progress.total_frames, rate=rate,
              elapsed=duration(progress.elapsed), eta=eta)
