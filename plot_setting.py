from dataclasses import dataclass

@dataclass 
class plot_options:
    t_trial: float = None
    x_trial: float = True
    full_plot: bool = False
    wavefront: bool = False
    amplitude: bool = False