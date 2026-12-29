# Physics-Informed Neural Networks for Acoustic Wave Propagation in Biomedical Ultrasound

This repository contains the Python implementation developed for the MSc thesis **"Physics-Informed Neural Networks for Acoustic Wave Propagation in Biomedical Ultrasound"** at the University of Amsterdam and Centrum Wiskunde & Informatica.

## 1. Overview

This project investigates the application of Physics-Informed Neural Networks (PINNs) to one-dimensional acoustic wave propagation, with a focus on approximating solutions to linear and nonlinear acoustic wave equations.

The implementation explores different neural network architectures and PDE formulations to evaluate their performance in solving acoustic wave propagation problems.

The investigated neural network architectures include:

- **Fully Connected Neural Network (FCN)**
- **Fourier Feature Network (FFE)**
- **Sinusoidal Representation Network (SIREN)**

The models are evaluated using three training formulations:

- **Supervised learning:** Training using reference simulation data.
- **First-order formulation:** Training using the coupled first-order acoustic equations.
- **Second-order formulation:** Training using the reduced second-order acoustic wave equation.

## 2. Repository Structure

The main components of the repository are organised as follows:

```text
.
├── PINN_1d/
│   ├── model.py
│   ├── solver.py
│   └──  trainer.py
│
├── config.json
├── params.json
│
└── train_*.py
```

### Core implementation

- `model.py`: Defines the neural network architectures.
- `solver.py`: Implements the acoustic wave equations and their corresponding residuals.
- `trainer.py`: Handles model training and optimisation.
- `config.json`: Stores the configurations for different network architectures and PDE formulations.
- `params.json`: Stores the physical and computational parameters used in the experiments.

### Training scripts

The `train_*.py` scripts define individual experiments, including supervised learning and physics-informed training for different acoustic wave equations and physical conditions.&#x20;

## 3. Reference Simulations Using k-Wave

The MATLAB script `gen_1d_kwave_data.m` generates reference data using the k-Wave solver, with the physical coefficients specified in `params.json`.

## 4. Experimental Results

The figure shows the PINN predictions compared with the k-Wave reference solutions for different levels of nonlinearity ($B/A$). The prediction accuracy decreases as the degree of nonlinearity increases.



![Nonlinear acoustic wave propagation](figures/x_all_BonA_2_4_6_8_10_smaller_t.png)
