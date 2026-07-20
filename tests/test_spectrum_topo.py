# License: BSD-3-Clause
# Copyright the MNE Qt Browser contributors.

from functools import partial
from inspect import signature

import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from matplotlib.backend_bases import FigureCanvasBase, MouseEvent
from matplotlib.figure import Figure
from mne.viz.topo import _plot_timeseries, _plot_timeseries_unified, _plot_topo
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QApplication, QMainWindow

from mne_qt_browser import _spectrum_topo_instances
from mne_qt_browser._pg_figure import _init_spectrum_topo
from mne_qt_browser.figure import MNESpectrumTopo


def _spectrum_topo_kwargs():
    ch_names = ["Fp1", "Fp2", "C3", "C4"]
    info = mne.create_info(ch_names, sfreq=200, ch_types="eeg")
    montage = mne.channels.make_dig_montage(
        ch_pos={
            "Fp1": (-0.03, 0.08, 0.04),
            "Fp2": (0.03, 0.08, 0.04),
            "C3": (-0.05, 0.00, 0.08),
            "C4": (0.05, 0.00, 0.08),
        },
        coord_frame="head",
    )
    info.set_montage(montage)
    freqs = np.linspace(1, 40, 64)
    psds = np.arange(len(ch_names) * len(freqs), dtype=float).reshape(
        len(ch_names), len(freqs)
    )
    show_func = partial(
        _plot_timeseries_unified, data=[psds], color=["w"], times=[freqs]
    )
    click_func = partial(_plot_timeseries, data=[psds], color=["w"], times=[freqs])
    return dict(
        info=info,
        times=freqs,
        show_func=show_func,
        click_func=click_func,
        layout=mne.channels.find_layout(info),
        axis_facecolor="k",
        fig_facecolor="k",
        x_label="Frequency (Hz)",
        unified=True,
        y_label="dB",
    )


@pytest.mark.skipif(
    "create_child_fig" not in signature(_plot_topo).parameters,
    reason="requires MNE-Python spectrum-topography Qt hooks",
)
def test_spectrum_topo_window_and_child_lifecycle():
    """Spectrum topo and magnified channel use only Qt-owned MPL figures."""
    plt.close("all")
    mpl_figures = plt.get_fignums()
    prior_instances = list(_spectrum_topo_instances)

    window = _init_spectrum_topo(**_spectrum_topo_kwargs())
    qapp = QApplication.instance()
    try:
        assert isinstance(window, MNESpectrumTopo)
        assert isinstance(window, QMainWindow)
        assert not isinstance(window, Figure)
        assert _spectrum_topo_instances == [*prior_instances, window]
        assert plt.get_fignums() == mpl_figures

        window.show()
        qapp.processEvents()
        ax = window.figure.axes[0]
        topo_ax = ax._mne_axs[0]
        point = (
            topo_ax.pos[0] + topo_ax.pos[2] / 2,
            topo_ax.pos[1] + topo_ax.pos[3] / 2,
        )
        x, y = ax.transData.transform(point)

        event = MouseEvent("motion_notify_event", window.canvas, x, y)
        window.canvas.callbacks.process("motion_notify_event", event)
        qapp.processEvents()
        assert topo_ax._mne_ch_name in window.toolbar.locLabel.text()

        event = MouseEvent("button_press_event", window.canvas, x, y, button=1)
        window.canvas.callbacks.process("button_press_event", event)
        qapp.processEvents()

        assert len(window._child_windows) == 1
        child = next(iter(window._child_windows.values()))
        assert isinstance(child, QMainWindow)
        assert child.isVisible()
        assert plt.get_fignums() == mpl_figures

        child_point = tuple(
            np.mean(limit) for limit in (child.axes.get_xlim(), child.axes.get_ylim())
        )
        child_x, child_y = child.axes.transData.transform(child_point)
        event = MouseEvent("motion_notify_event", child.canvas, child_x, child_y)
        child.canvas.callbacks.process("motion_notify_event", event)
        qapp.processEvents()
        message = child.toolbar.locLabel.text()
        assert "Hz:" in message
        callback_errors = []
        child.canvas.callbacks.exception_handler = callback_errors.append
        closed_child_figure = child.figure

        close_sequence = QKeySequence(QKeySequence.Close)
        assert child._close_action.shortcut() == close_sequence
        child._close_action.trigger()
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()
        assert child._closed
        assert not window._child_windows

        event = MouseEvent("button_press_event", window.canvas, x, y, button=1)
        window.canvas.callbacks.process("button_press_event", event)
        qapp.processEvents()
        child = next(iter(window._child_windows.values()))

        child_point = tuple(
            np.mean(limit) for limit in (child.axes.get_xlim(), child.axes.get_ylim())
        )
        child_x, child_y = child.axes.transData.transform(child_point)
        event = MouseEvent("motion_notify_event", child.canvas, child_x, child_y)
        child.canvas.callbacks.process("motion_notify_event", event)
        qapp.processEvents()
        assert callback_errors == []
        assert type(closed_child_figure.canvas) is FigureCanvasBase

        assert window._close_action.shortcut() == close_sequence
        closed_figure = window.figure
        window._close_action.trigger()
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        qapp.processEvents()
    finally:
        if not window._closed:
            window.close()
            qapp.processEvents()

    assert window._closed
    assert child._closed
    assert not window._child_windows
    assert _spectrum_topo_instances == prior_instances
    assert type(closed_figure.canvas) is FigureCanvasBase
