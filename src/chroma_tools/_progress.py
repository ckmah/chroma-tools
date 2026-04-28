from __future__ import annotations

from contextlib import contextmanager


class _NoOpBar:
    def step(self, label: str, subtitle: str | None = None) -> None:
        pass

    def __enter__(self) -> _NoOpBar:
        return self

    def __exit__(self, *args: object) -> None:
        pass


class _MarimoBar:
    def __init__(self, total: int, title: str) -> None:
        import marimo as mo

        self._pb = mo.status.progress_bar(
            total=total,
            title=title,
            completion_title=title,
            completion_subtitle="done",
            show_rate=False,
        )
        self._bar = None

    def __enter__(self) -> _MarimoBar:
        self._bar = self._pb.__enter__()
        return self

    def step(self, label: str, subtitle: str | None = None) -> None:
        if self._bar is not None:
            self._bar.update(title=label, subtitle=subtitle)

    def __exit__(self, *args: object) -> None:
        self._pb.__exit__(*args)


class _TqdmBar:
    def __init__(self, total: int, title: str) -> None:
        self._total = total
        self._title = title
        self._bar = None

    def __enter__(self) -> _TqdmBar:
        from tqdm import tqdm

        self._bar = tqdm(total=self._total, desc=self._title, unit="step", leave=True)
        return self

    def step(self, label: str, subtitle: str | None = None) -> None:
        if self._bar is None:
            return
        desc = f"{self._title} › {label}"
        if subtitle:
            desc += f"  [{subtitle}]"
        self._bar.set_description(desc)
        self._bar.update(1)

    def __exit__(self, *args: object) -> None:
        if self._bar is not None:
            self._bar.close()


@contextmanager
def step_bar(total: int, title: str = "Progress", *, show: bool = True):
    """Step-based progress bar: marimo-native with tqdm fallback.

    Yields a bar object with a single method::

        bar.step(label, subtitle=None)

    Each call advances the bar by 1 and sets the current step label.
    Total should equal the number of ``bar.step`` calls made.
    """
    if not show:
        yield _NoOpBar()
        return
    try:
        bar: _MarimoBar | _TqdmBar = _MarimoBar(total=total, title=title)
    except Exception:
        bar = _TqdmBar(total=total, title=title)
    with bar:
        yield bar
