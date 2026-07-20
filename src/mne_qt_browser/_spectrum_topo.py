# License: BSD-3-Clause
# Copyright the MNE Qt Browser contributors.

"""Qt window for spectrum topography figures."""

from contextvars import copy_context

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from mne.viz.backends._utils import _qt_raise_window
from mne.viz.topo import _plot_topo
from qtpy.QtCore import Qt
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QAction, QMainWindow

from mne_qt_browser import _spectrum_topo_instances
from mne_qt_browser._utils import _set_window_flags


def _bind_callbacks_to_context(canvas, context):
    """Run Matplotlib callbacks in the context that created the window."""
    process = canvas.callbacks.process

    def process_in_context(*args, **kwargs):
        return context.copy().run(process, *args, **kwargs)

    canvas.callbacks.process = process_in_context
    return process_in_context


def _unbind_callbacks_from_context(canvas, process_in_context):
    """Restore Matplotlib's callback dispatcher if it is still wrapped."""
    if process_in_context is None:
        return
    callbacks = canvas.callbacks
    if vars(callbacks).get("process") is process_in_context:
        del callbacks.process


def _add_toolbar_and_close_action(window):
    """Add standard Matplotlib interaction and a native close shortcut."""
    window.toolbar = NavigationToolbar2QT(window.canvas, window)
    window.addToolBar(window.toolbar)
    window._close_action = QAction("Close", window)
    window._close_action.setShortcut(QKeySequence.Close)
    window._close_action.triggered.connect(window.close)
    window.addAction(window._close_action)


class _MNESpectrumTopoChild(QMainWindow):
    """Magnified single-channel spectrum window."""

    def __init__(self, parent):
        super().__init__(parent)
        self._closed = False
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        _set_window_flags(self)
        self.figure = Figure(layout=None)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self._process_callbacks = _bind_callbacks_to_context(
            self.canvas, parent._callback_context
        )
        self.axes = self.figure.add_subplot()
        self.setCentralWidget(self.canvas)
        _add_toolbar_and_close_action(self)

    def show(self):  # noqa: D102
        super().show()
        _qt_raise_window(self)

    def closeEvent(self, event):  # noqa: D102
        parent = self.parent()
        if parent is not None:
            parent._child_windows.pop(self.figure, None)
        _unbind_callbacks_from_context(self.canvas, self._process_callbacks)
        self._process_callbacks = None
        self.figure._set_base_canvas()
        event.accept()
        self.deleteLater()
        self._closed = True


class MNESpectrumTopo(QMainWindow):
    """Qt window containing a Matplotlib spectrum topography."""

    def __init__(self, **plot_kwargs):
        callback_context = copy_context()
        super().__init__()
        self._callback_context = callback_context
        self._closed = False
        self._child_windows = dict()
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        _set_window_flags(self)
        self.setWindowTitle("Spectrum topography")

        # Construct Figure and canvas directly. In particular, do not involve
        # pyplot, whose current backend may be VS Code's inline backend.
        self.figure = Figure(layout=None)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self._process_callbacks = _bind_callbacks_to_context(
            self.canvas, self._callback_context
        )
        self.setCentralWidget(self.canvas)
        _add_toolbar_and_close_action(self)
        axes = self.figure.add_axes([0.015, 0.025, 0.97, 0.95])
        self.figure._current_time = None
        plot_kwargs.update(
            axes=axes,
            create_child_fig=self._create_child_figure,
            show_child_fig=self._show_child_figure,
        )
        fig = _plot_topo(**plot_kwargs)
        assert fig is self.figure
        self.canvas.draw()

        _spectrum_topo_instances.append(self)

    def _create_child_figure(self):
        child = _MNESpectrumTopoChild(self)
        self._child_windows[child.figure] = child
        return child.figure, child.axes

    def _show_child_figure(self, fig):
        child = self._child_windows[fig]
        child.canvas.draw()
        child.show()

    def show(self):  # noqa: D102
        super().show()
        _qt_raise_window(self)

    def closeEvent(self, event):  # noqa: D102
        for child in list(self._child_windows.values()):
            child.close()
        self._child_windows.clear()
        if self in _spectrum_topo_instances:
            _spectrum_topo_instances.remove(self)
        _unbind_callbacks_from_context(self.canvas, self._process_callbacks)
        self._process_callbacks = None
        self._callback_context = None
        self.figure._set_base_canvas()
        event.accept()
        self.deleteLater()
        self._closed = True
