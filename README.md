# Parametric Wall Art

A generator for Parametric Wall Art.

## Installation

Requires Python 3.12 or newer. We recommend creating a virtual environment and installing the package in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -e .
```

## Usage

Run `ocp_viewer` in a terminal with `python -m ocp_viewer` and open the respective url in a browser. In another terminal the following scripts can be run to inspect any generated objects.

### Viewing a single cell

```python
from ocp_viewer import show
from cells import WARegularPolygonCell

cell = WARegularPolygonCell(
    n_sides=6,
    height=5.0,
    diameter=10.0,
    top_radius=0.5,
    base_height=2.0,
)
show(cell.get_cell())
```

### Viewing a rectangular panel

```python
from ocp_viewer import show
from panels import WARectangularPanel

panel = WARectangularPanel(
    n_sides=4,
    width=50.0,
    height=50.0,
    depth=5.0,
    cell_diameter=10.0,
    top_radius=0.5,
    spacing=1.0,
)
show(panel.get_panel())
```

### Viewing a panel and its base connector

```python
from ocp_viewer import show
from panels import WARectangularPanel
from panel_connector import WARectangularBaseConnector

panel = WARectangularPanel(
    n_sides=4,
    width=50.0,
    height=50.0,
    depth=5.0,
    cell_diameter=10.0,
    top_radius=0.5,
    spacing=1.0,
    cut_edges=False,
    base_height=2.0,
)
connector = WARectangularBaseConnector(panel, tolerance=0.2)

show(panel.get_panel(), connector.get_connector())
```

### Running the built-in module examples

Each geometry module also includes a `__main__` example that opens the model directly in `ocp_viewer`:

```bash
python src/cells.py
python src/panels.py
python src/panel_connector.py
```


## Modules

This project is organized into the following modules under `src/`:

### Cell (`src/cells.py`)

Each panel is composed of individual cells.

- **Implemented (`WARegularPolygonCell`)**: Builds a solid lofted from a regular polygon base (`n_sides` in `3`, `4`, or `6`) to a circular top (`top_radius`). The base can be sized by either circumscribed `diameter` or `side_length`, and an optional flat polygon slab (`base_height > 0`) can be added under the loft (`get_cell()`, `get_base()`).
- **Planned**:
  - General *d*-regular polygon cells (*d* >= 3)
  - Circular cells

### Lattice (`src/lattice.py`)

- **Implemented**: Vectorized NumPy placement math (`cell_positions`, `cell_footprint`, `touch_distance`) for triangular (`3`), diamond-square (`4`), and hexagonal (`6`) patterns, with uniform `spacing` between neighboring cells.

### Panel (`src/panels.py`)

Each Wall Art piece is arranged in a panel.

- **Implemented (`WARectangularPanel`)**: Packs `WARegularPolygonCell` instances across a rectangular footprint (`width`, `height`, `depth`). Supports configurable `cell_diameter`, `top_radius`, `spacing`, `base_height`, and `cut_edges` (trim cells at the panel boundary when `True`, or keep only whole cells that fit inside when `False`). Also exposes `get_connector_positions()` for downstream connectors.
- **Planned**:
  - Circular panel
  - Hexagon panel

### Connection method (`src/panel_connector.py`)

Cells in a panel need a way to mount or connect together.

- **Implemented (`WARectangularBaseConnector`)**: Generates a rectangular base plate matching a `WARectangularPanel` (requires `base_height > 0`) with one hollow socket per whole cell. Each socket includes uniform side clearance (`tolerance`) and a bottom lip ring (`lip_height`, `lip_width`) around a central through-hole so each cell base rests flat on the lip.
- **Planned**:
  - Snap connectors
  - Glue-in-place base
  - Screw-together cells

