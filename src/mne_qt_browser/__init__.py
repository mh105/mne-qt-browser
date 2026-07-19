# License: BSD-3-Clause
# Copyright the MNE Qt Browser contributors.

try:
    from importlib.metadata import version

    __version__ = version("mne_qt_browser")
except Exception:
    __version__ = "0.0.0"

# Keep references to all created browser instances to prevent them from being
# garbage-collected prematurely
_browser_instances = list()

# Spectrum topography windows are not browse-style figures. Keep their lifetime
# registry separate because MNE-Python's browser scraper assumes every entry in
# ``_browser_instances`` is an MNEQtBrowser.
_spectrum_topo_instances = list()
