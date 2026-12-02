# Parametric Wall Art

A generator for Parametric Wall Art.

## Modules

This project comes with the following modules that interface with each other in
order to create your Wall Art.

### Panel

Each Wall Art comes in a panel. Currently there are no panels implemented. The
plan is to implement the following panel shapes:

 - Circular
 - Hexagon
 - Rectangular

### Cell

Each panel is composed of several cells. Currently there are no cells
implemented. The plan is to implement the following cells:

 - d-regular shape (with d >= 3)
 - circle

### Connection method

Each cell has in a panel has to have a way to connect to other cells. Currently
there are no connection methods implemented. The plan is to implement the
following connection methods:

 - Snap connectors
 - Glue in place base
 - Screw together cells


## Installation

We recommend creating a virtual environment and installing with pip -e .