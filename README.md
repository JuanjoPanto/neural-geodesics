# Learning geodesics on a one-sheet hyperboloid

Given two points on the hyperboloid, a neural network predicts a curve joining them. The endpoints are fixed by construction. Training minimizes the energy of the predicted curve without using reference paths as labels.

![Five predicted curves and numerical reference geodesics](geodesics.png)

In the saved notebook run, the mean absolute relative arc-length error was **0.19% across 2,000 validation pairs**. Each predicted length was compared with a numerical reference obtained by solving the geodesic boundary-value problem for the same endpoints.

## Run the notebook

Install a CUDA-enabled build of PyTorch for your NVIDIA GPU, then install the remaining dependencies with `python -m pip install numpy scipy matplotlib plotly nbformat jupyterlab`. Launch Jupyter with `jupyter lab`, open [the notebook](hyperboloid_en.ipynb), and run the cells in order using the environment where you installed PyTorch. Keep `geodesicas_pantalla.py` alongside the notebook.
