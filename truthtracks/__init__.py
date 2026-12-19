"""Truth Tracks: Unreal Engine world simulation that generates labelled optical and SAR (radar) training data.

The library is a thin, stable layer over the project's tools (``tools/``) and the rfecho radar simulator (``radar/rfecho``):

    import truthtracks as tt
    tt.build_scene(name='denver_demo', latitude=39.7392, longitude=-104.9903, radius_m=400)
    tt.launch_demo(scene='denver_demo', static=True)
    plan = tt.plan_optical_dataset(name='pilot', clips=24)
    tt.render_optical_dataset(plan)
    tt.sar_ocean_dataset(out='ocean_set', split='pilot', count=16)

Every function runs the corresponding tool as a subprocess and returns its exit code (or raises ``ToolError``), so the
behaviour is exactly that of the command lines documented in docs/ and in each tool's docstring. ``truthtracks --help``
is the same API on the command line.
"""
from .paths import Paths, paths
from .api import (ToolError, build_scene, launch_demo, quit_demo, plan_optical_dataset, render_optical_dataset,
                  export_optical_clip, sar_ocean_dataset, sar_ocean_rendered, sar_site, run_tool, doctor)

__version__ = '1.1.2'
__all__ = ['Paths', 'paths', 'ToolError', 'build_scene', 'launch_demo', 'quit_demo', 'plan_optical_dataset',
           'render_optical_dataset', 'export_optical_clip', 'sar_ocean_dataset', 'sar_ocean_rendered', 'sar_site',
           'run_tool', 'doctor', '__version__']
