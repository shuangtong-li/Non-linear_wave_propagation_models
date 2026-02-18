from dataclasses import dataclass

@dataclass 
class plot_options:
    t_trial: float = None
    x_trial: float = None
    full_plot: bool = False
    wavefront: bool = False