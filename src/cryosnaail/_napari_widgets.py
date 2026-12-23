import sys
print(sys.executable)
from magicgui import magicgui
from magicgui.widgets import Label
from skimage.feature import peak_local_max
import napari
from napari.layers import Image
import numpy as np
import mrcfile
from cryosnaail._make_IMOD_model import make_tomo_IMOD_model
from napari.utils.geometry import clamp_point_to_bounding_box
import os
import pandas as pd
import typer
from pathlib import Path
from typing import List, Optional, Tuple

app = typer.Typer()

@app.callback()
def _cli():
    """cryosnaail command line tools."""

### interactive aunp selector
def load_previous_session(outdir):
    """Load the metadata saved by a previous run of the AuNP picker.

    Parameters
    ----------
    outdir : str
        Output directory used by [`adj_rel_threshold`][cryosnaail.adj_rel_threshold].

    Returns
    -------
    dict or None
        The saved session, or None if it cannot be read.
    """
    metadata_path = f"{outdir}/napari_selected_metadata.npy"

    if not os.path.exists(metadata_path):
        return None

    try:
        metadata = np.load(metadata_path, allow_pickle=True).item()
        print(f"Loaded previous metadata from {metadata_path}")
        return metadata
    except Exception as e:
        print(f"Could not load metadata: {e}")
        return None
    
def adj_rel_threshold(tomo,             # np.array : mrcfile numpy array of tomogram
                      outdir,           # str      : path to output directory
                      aunp_size = 3,    # int      : diameter of aunp in pixels, determines how far apart dark voxels must be
                      center = None,    # tuple    : (x,y,z) coordinates of synaptic cleft center
                      radius = None,    # int      : radius of search around center (in pixels)
                        ):
    """Open a napari viewer to pick AuNPs in a tomogram.

    Candidate AuNPs update live from a relative-threshold slider and a movable "Center" point. Hold ``m`` and click to add picks by hand. "Save picks" writes ``napari_selected_imodmodel.mod`` and ``napari_selected_metadata.npy`` to ``outdir``, and a previous session found there is restored.

    Parameters
    ----------
    tomo : numpy.ndarray
        Tomogram with normal contrast, shape (z, y, x).
    outdir : str
        Existing output directory.
    aunp_size : int, default 3
        AuNP diameter in voxels.
    center : tuple of float, optional
        Starting center, in napari order (z, y, x).
    radius : int, optional
        Half-width in voxels of the search region around the center. Defaults to the previous session, else 120.
    """
    previous = load_previous_session(outdir)

    if previous is not None:
        if center is None:
            center = previous.get("center")
            #center = (center[2], center[1], center[0])
            center = tuple(center)

        if radius is None:
            radius = previous.get("radius")

        loaded_rel_thresh = previous.get("rel_threshold")
    else:
        loaded_rel_thresh = 0.8
    if radius == None:
        radius = 120
    if center == None:
        center = (tomo.shape[0]/2, tomo.shape[1]/2, tomo.shape[2]/2)
    
    @magicgui(
        auto_call=True,
        rel_threshold={
            "widget_type": "FloatSlider",
            "min": 0,
            "max": 1,
            "step": 0.01,
        },
    )
    def aunp_picker(
        viewer: "napari.Viewer",
        tomo: Image,
        rel_threshold: float = loaded_rel_thresh,
        radius=radius,
        
    ):
        # if loaded_rel_thresh != None:
        #     rel_threshold = loaded_rel_thresh

        count_label = Label(value="AuNPs: 0")
        invert_tomo = tomo.data * -1

        center_layer = viewer.layers["Center"]
        center = center_layer.data[0].astype(int)
        z0, y0, x0 = center
        r = radius

        zshape, yshape, xshape = invert_tomo.shape


        zmin, zmax = max(z0 - r, 0), min(z0 + r, zshape)
        ymin, ymax = max(y0 - r, 0), min(y0 + r, yshape)
        xmin, xmax = max(x0 - r, 0), min(x0 + r, xshape)

        inv_crop_tomo = invert_tomo[zmin:zmax,ymin:ymax,xmin:xmax]
        min_distance = aunp_size
        if inv_crop_tomo.size == 0 or min(inv_crop_tomo.shape) < 2 * min_distance + 1:
            peaks = np.empty((0, 3), dtype=int)
        else:
            peaks = peak_local_max(
            inv_crop_tomo.astype(np.float32, copy=False),
            min_distance=min_distance, ## fully forgot still gotta somehow get it to pass arg for different aunp size
            threshold_rel=rel_threshold
            )

            peaks = peaks[:, [0, 1, 2]]
            peaks[:, 0] += zmin
            peaks[:, 1] += ymin
            peaks[:, 2] += xmin
        if "AuNPs" in viewer.layers:
            viewer.layers["AuNPs"].data = peaks
        else:
            viewer.add_points(
                peaks,
                name="AuNPs",
                size=aunp_size,
                face_color="red",
            )

        n = len(peaks)
        count_label.value = f"AuNPs: {n}"

    @magicgui(call_button="Save picks")
    def save_picks(viewer: "napari.Viewer"):
        coords = viewer.layers["AuNPs"].data
        manual_coords = viewer.layers["Manually Selected"].data
        auto_coords = viewer.layers["AuNPs"].data
        coords_all = np.concatenate((coords, manual_coords), axis = 0)
        tmp = coords_all[:, 0].copy()
        coords_all[:, 0] = coords_all[:, 2]
        coords_all[:, 2] = tmp    
        make_tomo_IMOD_model(coords_all,f"{outdir}/napari_selected")

        print(f"Saved {len(coords_all)} points")

        # number of points
        n_au = len(coords)
        n_manual = len(manual_coords)
        n_total = len(coords_all)

        metadata = {
            "center": viewer.layers["Center"].data[0],
            "radius": aunp_picker.radius.value,
            "rel_threshold": aunp_picker.rel_threshold.value,
            "manual_picks": manual_coords,
            "auto_picks": auto_coords,
            "all_picks": np.concatenate((manual_coords, auto_coords), axis=0),
            "n_au_np": int(n_au),
            "n_manual": int(n_manual),
            "n_total": int(n_total),
        }

        # write metadata file
        metadata_path = f"{outdir}/napari_selected_metadata.npy"
        np.save(metadata_path, metadata, allow_pickle=True)

    viewer = napari.Viewer()
    tomo_layer = viewer.add_image(tomo, name="tomogram", rendering="minip")
    if center == None:
        viewer.add_points(
        [[tomo.data.shape[0]/2, tomo.data.shape[1]/2, tomo.data.shape[2]/2]], 
        name="Center",
        size=10,
        face_color="yellow",
        symbol="o",
        )
    else:
        center = [center]
        viewer.add_points(
        center, 
        name="Center",
        size=10,
        face_color="yellow",
        symbol="o",
        )

    viewer.dims.ndisplay = 3
    viewer.window.add_dock_widget(save_picks, area="right")

    widget = viewer.window.add_dock_widget(
        aunp_picker,
        area="right",
    )
                
    m = False
    monomer_layer = viewer.add_points(name="Manually Selected", ndim=3,face_color='cyan',size=3)
    monomer_layer.blending = 'translucent_no_depth'
    monomer_layer.edge_color = 'cyan'
    if previous is not None:
        manual_picks = previous.get("manual_picks")

        if manual_picks is not None and len(manual_picks) > 0:
            monomer_layer.data = np.asarray(manual_picks)
            print(f"Restored {len(manual_picks)} manual picks")

    @viewer.bind_key('m')
    def toggle_monomer(event):
        nonlocal m
        m = True
        yield
        m = False

    @viewer.mouse_drag_callbacks.append
    def add_point(viewer, event):
        nonlocal m
        if not m:
            return

        # Check if tomo_layer is selected
        # if viewer.layers.selection.active is tomo_layer:
        #     print("Picking in Bin4")
        active_layer = tomo_layer


        start_point, end_point = active_layer.get_ray_intersections(
            position=event.position,
            view_direction=event.view_direction,
            dims_displayed=event.dims_displayed,
            world=True
        )
        sample_ray = end_point - start_point
        length_sample_vector = np.linalg.norm(sample_ray)
        n_points = int(2 * length_sample_vector)
        sample_points = np.linspace(
            start_point, end_point, n_points, endpoint=True
        )
        im_slice = active_layer._slice.image.raw
        print(f"Adding pick at {event.position}, closest point is {start_point}, end point is {end_point}")
        bounding_box = active_layer._display_bounding_box_at_level(
            viewer.dims.displayed, active_layer.data_level
        )
        # the display bounding box is returned as a closed interval
        # (i.e. the endpoint is included) by the method, but we need
        # open intervals in the code that follows, so we add 1.
        bounding_box[:, 1] += 1

        clamped = clamp_point_to_bounding_box(
            sample_points,
            bounding_box,
        ).astype(int)
        values = im_slice[tuple(clamped.T)]
        min_index = np.argmin(values)
        event_position = clamped[min_index]
        if m:
            viewer.layers["Manually Selected"].add([event_position])
            viewer.layers["Manually Selected"].selected_data = {}

    def trigger(_):
        aunp_picker()
    viewer.layers["Center"].events.data.connect(trigger)
    napari.run()

    return 


@app.command("pick-aunps")
def adj_rel_threshold_cli(
    tomo_path: Path = typer.Argument(..., help="Tomogram (.mrc) to pick AuNPs in."),
    outdir: Optional[Path] = typer.Option(None, "--outdir", "-o", help="Output directory (created if missing) for picks and session metadata. Defaults to the current directory."),
    aunp_size: int = typer.Option(3, "--aunp-size", help="Diameter of an AuNP in pixels; sets how far apart peaks must be."),
    center: Optional[Tuple[int, int, int]] = typer.Option(None, "--center", help="Center of the search region as Z Y X voxel coordinates. Defaults to the previous session, else the tomogram center."),
    radius: Optional[int] = typer.Option(None, "--radius", help="Search radius in pixels. Defaults to the previous session, else 120."),
):
    """Open the interactive AuNP picker on a tomogram. Picks and session metadata are saved in --outdir (default: current directory)."""
    if not tomo_path.is_file():
        typer.echo(f"Tomogram not found: {tomo_path}")
        raise typer.Exit(code=1)
    outdir = Path.cwd() if outdir is None else outdir
    outdir.mkdir(parents=True, exist_ok=True)
    with mrcfile.open(tomo_path, permissive=True) as mrc:
        tomo = mrc.data.copy()
    adj_rel_threshold(tomo, str(outdir), aunp_size, center, radius)


### monomer dimer assignment 
@app.command()
def manual_monomer_dimer(
    tomos: List[Path] = typer.Option(
        ..., "--tomo", "-t",
        help="Tomogram (.mrc) to show in the viewer. Give once or twice, e.g. -t a.mrc -t b.mrc. "
             "They are shown as 'Tomo 1' and 'Tomo 2' in the order given.",
    ),
):
    """Mark AuNP monomers (hold m and click) and dimers (hold d and click) in one or two tomograms. "Save picks" writes snaail_monomers_dimers.star to the current directory."""
    if not 1 <= len(tomos) <= 2:
        typer.echo("Please give one or two tomograms with --tomo / -t")
        raise typer.Exit(code=1)
    for tomo_path in tomos:
        if not tomo_path.is_file():
            typer.echo(f"Tomogram not found: {tomo_path}")
            raise typer.Exit(code=1)

    import napari
    import numpy as np
    from napari.utils.geometry import clamp_point_to_bounding_box
    import starfile
    viewer = napari.Viewer()
    tomo_layers = []
    for i, tomo_path in enumerate(tomos, start=1):
        with mrcfile.open(tomo_path, permissive=True) as mrc:
            tomo_layers.append(viewer.add_image(mrc.data.copy(), name=f"Tomo {i}"))

    # Set viewer to 3d
    viewer.dims.ndisplay = 3
    # Set mode to minip
    for layer in tomo_layers:
        layer.rendering = 'minip'

    points_data_file = Path.cwd() / "snaail_monomers_dimers.star"

    

    # Open a points layer
    monomer_layer = viewer.add_points(name="Monomers", ndim=3,face_color='transparent',border_color='red',size=5)
    monomer_layer.blending = 'translucent_no_depth'
    dimer_layer = viewer.add_points(name="Dimers", ndim=3,face_color='transparent',border_color='blue',size=5)
    dimer_layer.blending = 'translucent_no_depth'
    if points_data_file.exists():
        points_data = starfile.read(points_data_file)
        monomer_data = points_data[points_data['type'] == 'monomer'][['faCoordinateX','faCoordinateY','faCoordinateZ']].values
        dimer_data = points_data[points_data['type'] == 'dimer'][['faCoordinateX','faCoordinateY','faCoordinateZ']].values
        monomer_layer.add(monomer_data)
        dimer_layer.add(dimer_data)
    m = False
    d = False

    @viewer.bind_key('m')
    def toggle_monomer(event):
        nonlocal m
        m = True
        yield
        m = False

    @viewer.bind_key('d')
    def toggle_dimer(event):
        nonlocal d
        d = True
        yield
        d = False

    # Add mouse event
    @viewer.mouse_drag_callbacks.append
    def add_point(viewer, event):
        nonlocal m, d
        if not (m or d):
            return

        # Pick in the selected tomogram, defaulting to the last one shown
        if viewer.layers.selection.active in tomo_layers:
            active_layer = viewer.layers.selection.active
        else:
            active_layer = tomo_layers[-1]
        print(f"Picking in {active_layer.name}")

        start_point, end_point = active_layer.get_ray_intersections(
            position=event.position,
            view_direction=event.view_direction,
            dims_displayed=event.dims_displayed,
            world=True
        )
        sample_ray = end_point - start_point
        length_sample_vector = np.linalg.norm(sample_ray)
        n_points = int(2 * length_sample_vector)
        sample_points = np.linspace(
            start_point, end_point, n_points, endpoint=True
        )
        im_slice = active_layer._slice.image.raw
        print(f"Adding monomer at {event.position}, closest point is {start_point}, end point is {end_point}")
        bounding_box = active_layer._display_bounding_box_at_level(
            viewer.dims.displayed, active_layer.data_level
        )
        # the display bounding box is returned as a closed interval
        # (i.e. the endpoint is included) by the method, but we need
        # open intervals in the code that follows, so we add 1.
        bounding_box[:, 1] += 1

        clamped = clamp_point_to_bounding_box(
            sample_points,
            bounding_box,
        ).astype(int)
        values = im_slice[tuple(clamped.T)]
        min_index = np.argmin(values)
        event_position = clamped[min_index]
        if m:
            monomer_layer.add([event_position])
            monomer_layer.selected_data = {}
        elif d:
            dimer_layer.add([event_position])
            dimer_layer.selected_data = {}
    # Add button to save points

    def save_points():
        monomer_data = monomer_layer.data
        dimer_data = dimer_layer.data
        if len(monomer_data) == 0 and len(dimer_data) == 0:
            print("No points to save")
            return
        monomer_df = pd.DataFrame(monomer_data, columns=["faCoordinateX","faCoordinateY","faCoordinateZ"])
        monomer_df['type'] = 'monomer'
        dimer_df = pd.DataFrame(dimer_data, columns=["faCoordinateX","faCoordinateY","faCoordinateZ"])
        dimer_df['type'] = 'dimer'
        all_df = pd.concat([monomer_df, dimer_df], ignore_index=True)
        starfile.write(all_df, points_data_file)
        print(f"Saved {len(monomer_data)} monomers and {len(dimer_data)} dimers to {points_data_file}")
    
    viewer.window.add_function_widget(save_points, name="Save picks")

    napari.run()

