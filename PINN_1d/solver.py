import torch
import numpy as np
import h5py
import math

from plot_setting import PlotOptions
from utils import *

class WavePropagation1D:
    def __init__(self, params, load_path=None):
        self.params = params
        self.x_fd = np.linspace(0, params.dx*(params.Nx - 1), params.Nx)
        self.t_fd = np.linspace(0, params.dt*(params.Nt - 1), params.Nt)
        
        # load data
        if load_path is None: 
            with h5py.File(
                f"data/1d_kWave_BonA_{round(self.params.BonA)}_Nt_{self.params.Nt}_Nx_{self.params.Nx}_y2.mat", "r") as f:
                self.p_fd = np.array(f["sensor_data"]["p"]).T
                self.u_fd = np.array(f["sensor_data"]["ux"]).T
                self.rho_fd = np.array(f["sensor_data"]["rhox"]).T
        else: 
            with h5py.File(load_path, "r") as f:
                self.p_fd = np.array(f["sensor_data"]["p"]).T
                self.u_fd = np.array(f["sensor_data"]["ux"]).T
                self.rho_fd = np.array(f["sensor_data"]["rhox"]).T
        
        assert self.p_fd.shape == (self.params.Nx, self.params.Nt), f"Unexpected p_fd shape: {self.p_fd.shape}"
        assert self.u_fd.shape == (self.params.Nx, self.params.Nt), f"Unexpected u_fd shape: {self.u_fd.shape}"
        assert self.rho_fd.shape == (self.params.Nx, self.params.Nt), f"Unexpected rho_fd shape: {self.rho_fd.shape}"

        # normalisation
        self.x_scale = self.x_fd.max()
        self.t_scale = self.t_fd.max()
        self.p_scale = np.std(self.p_fd)
        self.u_scale = np.std(self.u_fd)
        self.rho_scale = np.std(self.rho_fd)

        print(f'source position: {self.params.x0}')
        print(f'detector position: {self.params.x_detector}')

        # self.p_mendousse = self.load_mendousse_data()
        # self.compute_mendousse_amplitude()
        # self.compute_kwave_amplitude()

    def print_params(self): 
        for attr in dir(self.params):
            if not attr.startswith("__") and not callable(getattr(self.params, attr)):
                print(f"{attr}: {getattr(self.params, attr)}")

    # def load_mendousse_data(self):
    #     filename = f"data/1d_mendousse_BonA_{round(self.params.BonA)}_Nt_{self.params.Nt*2}_Nx_{self.params.Nx}.mat"

    #     with h5py.File(filename, "r") as f:
    #         p_mendousse = np.array(f["p_mendousse"])
    #     p_mendousse = p_mendousse.T

    #     return p_mendousse.flatten()

    def scale(self, x=None, t=None, u=None, p=None, rho=None):
        '''scale x, t, u, p, rho to x_hat, t_hat, u_hat, p_hat, rho_hat'''
        x_hat = x / self.x_scale if x is not None else None
        t_hat = t / self.t_scale if t is not None else None
        u_hat = u / self.u_scale if u is not None else None
        p_hat = p / self.p_scale if p is not None else None
        rho_hat = rho / self.rho_scale if rho is not None else None
        return x_hat, t_hat, u_hat, p_hat, rho_hat
    
    def rescale(self, x_hat=None, t_hat=None, u_hat=None, p_hat=None, rho_hat=None):
        '''rescale x_hat, t_hat, u_hat, p_hat, rho_hat to x, t, u, p, rho'''
        x = x_hat * self.x_scale if x_hat is not None else None
        t = t_hat * self.t_scale if t_hat is not None else None
        u = u_hat * self.u_scale if u_hat is not None else None
        p = p_hat * self.p_scale if p_hat is not None else None
        rho = rho_hat * self.rho_scale if rho_hat is not None else None
        return x, t, u, p, rho

    # def S_F(self, x, t):      
    #     return torch.zeros_like(x)

    def S_M(self, x, t):
        '''source term S_M in masss conservation. '''
        x0 = torch.as_tensor(self.params.x0, device=x.device, dtype=x.dtype)
        mask = torch.isclose(x, x0, atol=self.params.dx / 2, rtol=0.0)
        if not mask.any():
            return torch.zeros_like(t)
        G = torch.exp(-((t - self.params.tc) / (math.sqrt(2.0) * self.params.sigma_t))**2)
        return mask * 2 / (self.params.c0 * self.params.dx) * self.params.p0 * torch.sin(2 * np.pi * self.params.source_freq * t) * G
    
    def dS_M_dt(self, x, t):
        '''Time derivative of the source term S_M in mass conservation.'''
        x0 = torch.as_tensor(self.params.x0, device=x.device, dtype=x.dtype)
        mask = torch.isclose(x, x0, atol=self.params.dx / 2, rtol=0.0)
        if not mask.any():
            return torch.zeros_like(t)

        t_source = t[mask]
        omega = 2.0 * torch.pi * self.params.source_freq

        G = torch.exp(-((t_source - self.params.tc) / (math.sqrt(2.0) * self.params.sigma_t)) ** 2)
        dG_dt = -((t_source - self.params.tc) / self.params.sigma_t ** 2) * G

        A = (2.0 / (self.params.c0 * self.params.dx) * self.params.p0)

        dS_dt_source = A * (omega * torch.cos(omega * t_source) * G + torch.sin(omega * t_source) * dG_dt)

        dS_dt = torch.zeros_like(t)
        dS_dt[mask] = dS_dt_source

        return dS_dt

    def pressure_source(self, t): 
        '''Pressure source at the source point.'''
        G = torch.exp(-((t - self.params.tc) / (math.sqrt(2.0) * self.params.sigma_t))**2)
        return (self.params.p0 * torch.sin(2.0 * torch.pi * self.params.source_freq * t) * G)

    def compute_Lrho(self, drhodt):
        '''compute L(rho) = tau * d/dt(rho) when y=2'''
        # print("tau:", self.params.tau)
        # print("drhodt:", drhodt.mean().item())
        return self.params.tau * drhodt


    def objective_coupled_linear_homo(self, dudt, drhodt, div_p, div_u, p, rho, S_M=None): 
        '''linear homogeneous case'''
        r1 = dudt + (1.0/self.params.rho0) * div_p
        r2 = drhodt + self.params.rho0 * div_u # - S_M
        r3 = p - self.params.c0**2 * rho 

        return r1, r2, r3
    
    def objective_coupled_nonlinear_homo(self, dudt, drhodt, div_p, div_u, p, rho, Lrho, S_M=None): 
        '''nonlinear case'''
        r1 = dudt + (1.0/self.params.rho0) * div_p
        r2 = drhodt + (2*rho + self.params.rho0) * div_u # - S_M
        r3 = p - self.params.c0**2 * (rho + (self.params.BonA/2) * (rho**2)/self.params.rho0 - Lrho)
        # print("r1:", r1.mean().item())
        # print("r2:", r2.mean().item())
        # print("r3:", r3.mean().item())
        # print("drhodt:", drhodt.mean().item())
        # print("(2*rho + self.params.rho0) * div_u:", ((2*rho + self.params.rho0) * div_u).mean().item())
        # print("term1:", p.mean().item())
        # print("term2:", (self.params.c0**2 * rho).mean().item())
        # print("term3:", (self.params.c0**2 * (self.params.BonA/2) * (rho**2)/self.params.rho0).mean().item())
        # print("term4:", (self.params.c0**2 * Lrho).mean().item())

        return r1, r2, r3

    def objective_coupled_damping_homo(self, dudt, drhodt, div_p, div_u, p, rho, Lrho, S_M=None, plus_attenuation=False): 
        '''nonlinear case'''
        r1 = dudt + (1.0/self.params.rho0) * div_p
        r2 = drhodt + (2*rho + self.params.rho0) * div_u # - S_M
        if plus_attenuation is True: 
            r3 = p - self.params.c0**2 * (rho + Lrho)
            # drhodt: -90018.984375
            # (2*rho + self.params.rho0) * div_u: 244539.390625
            # term1: -15401.7177734375
            # term2: -15338.755859375
            # term4: 151907037347840.0
        else:
            r3 = p - self.params.c0**2 * (rho - Lrho)
            # drhodt: -90018.984375
            # (2*rho + self.params.rho0) * div_u: 244539.390625
            # term1: -15401.7177734375
            # term2: -15338.755859375
            # term4: 151907037347840.0

        # print("r1:", r1.mean().item())
        # print("r2:", r2.mean().item())
        # print("r3:", r3.mean().item())
        # print("drhodt:", drhodt.mean().item())
        # print("(2*rho + self.params.rho0) * div_u:", ((2*rho + self.params.rho0) * div_u).mean().item())
        # print("term1:", p.mean().item())
        # print("term2:", (self.params.c0**2 * rho).mean().item())
        # print("term4:", (self.params.c0**2 * Lrho).mean().item())

        return r1, r2, r3

    def objective_reduced_linear_homo(self, d2p_dt2, d2p_dx2, dS_M_dt=None): 
        '''r = d2p/dt2 - c0^2 * d2p/dx2 - c0^2 * dS_Mdt'''
        return d2p_dt2 - self.params.c0**2 * d2p_dx2 #- self.params.c0**2 * dS_M_dt

    def objective_reduced_nonlinear_homo(self, d3p_dx2dt, d2p_dt2, d2p_dx2, dpdt, p, dS_M_dt=None): 
        '''r = (1/c0^2) * d2p/dt2 - d2p/dx2 + tau * d3p/dtdx^2 - beta * (1/rho0c0^4) * (d2p2/dt2)'''
        d2p2_dt2 = 2 * dpdt**2 + 2 * p * d2p_dt2
        r = (
            1/(self.params.c0**2) * d2p_dt2                                            # 1e11
            - d2p_dx2                                                                  # 1e10
            + self.params.tau * d3p_dx2dt # + in Treeby's paper                          1e22
            - (self.params.beta/(self.params.rho0 * self.params.c0**4)) * d2p2_dt2     # 1e10
            # - dS_M_dt
        )
                
        # print("1:", ((1.0 / self.params.c0**2) * d2p_dt2).mean().item())
        # print("2:", (d2p_dx2).mean().item())
        # print("3:", (self.params.tau * d3p_dx2dt).mean().item())
        # print("4:", (self.params.beta / (self.params.rho0 * self.params.c0**4) * d2p2_dt2).mean().item())
        # print("d3p_dx2dt:", d3p_dx2dt.mean().item())
        # print("tau:", self.params.tau)

        return r

    def objective_reduced_nonlinear_undamped_homo(self, d2p_dt2, d2p_dx2, dpdt, p, dS_M_dt=None): 
        '''r = (1/c0^2) * d2p/dt2 - d2p/dx2 + tau * d3p/dtdx^2 - beta * (1/rho0c0^4) * (d2p2/dt2)'''
        d2p2_dt2 = 2 * dpdt**2 + 2 * p * d2p_dt2
        r = (
            1/(self.params.c0**2) * d2p_dt2                                            # 1e11
            - d2p_dx2                                                                  # 1e10
            # + self.params.tau * d3p_dx2dt # + in Treeby's paper                          1e22
            - (self.params.beta/(self.params.rho0 * self.params.c0**4)) * d2p2_dt2     # 1e10
            # - dS_M_dt
        )
                
        # print("1:", ((1.0 / self.params.c0**2) * d2p_dt2).mean().item())
        # print("2:", (d2p_dx2).mean().item())
        # print("3:", (self.params.tau * d3p_dx2dt).mean().item())
        # print("4:", (self.params.beta / (self.params.rho0 * self.params.c0**4) * d2p2_dt2).mean().item())
        # print("d3p_dx2dt:", d3p_dx2dt.mean().item())
        # print("tau:", self.params.tau)

        return r

    def objective_reduced_damping_homo(self, d3p_dx2dt, d2p_dt2, d2p_dx2, dS_M_dt=None, plus_attenuation=True): 
        '''r = (1/c0^2) * d2p/dt2 - d2p/dx2 - tau * d3p/dtdx^2'''
        if plus_attenuation: 
            r = (
                1/(self.params.c0**2) * d2p_dt2
                - d2p_dx2
                + self.params.tau * d3p_dx2dt # + in Treeby's paper
                # - dS_M_dt
            )
        else: 
            r = (
                1/(self.params.c0**2) * d2p_dt2
                - d2p_dx2
                - self.params.tau * d3p_dx2dt # + in Treeby's paper
                # - dS_M_dt
            )        
        
        return r

    def compute_residuals_linear_homo(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
        du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
        drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
        dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
        du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]

        dudt = self.u_scale / self.t_scale * du_dthat
        drhodt = self.rho_scale / self.t_scale * drho_dthat
        div_p = self.p_scale / self.x_scale * dp_dxhat
        div_u = self.u_scale / self.x_scale * du_dxhat

        p = p_hat * self.p_scale
        rho = rho_hat * self.rho_scale    

        # x = x_hat * self.x_scale
        # t = t_hat * self.t_scale
        # S_M = self.S_M(x,t)

        r1, r2, r3 = self.objective_coupled_linear_homo(dudt=dudt, drhodt=drhodt, div_p=div_p, div_u=div_u, p=p, rho=rho)

        return r1, r2, r3

    def compute_residuals_nonlinear_homo(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
        du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
        drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
        dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
        du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]

        dudt = self.u_scale / self.t_scale * du_dthat
        drhodt = self.rho_scale / self.t_scale * drho_dthat
        div_p = self.p_scale / self.x_scale * dp_dxhat
        div_u = self.u_scale / self.x_scale * du_dxhat

        p = p_hat * self.p_scale
        rho = rho_hat * self.rho_scale
        
        Lrho = self.compute_Lrho(drhodt)

        # x = x_hat * self.x_scale
        # t = t_hat * self.t_scale
        # S_M = self.S_M(x,t)

        r1, r2, r3 = self.objective_coupled_nonlinear_homo(dudt=dudt, drhodt=drhodt, div_p=div_p, div_u=div_u, p=p, rho=rho, Lrho=Lrho)

        return r1, r2, r3

    def compute_damping_first_order_residuals(self, x_hat, t_hat, u_hat, p_hat, rho_hat, plus_attenuation=False):
        du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
        drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
        dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
        du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]

        dudt = self.u_scale / self.t_scale * du_dthat
        drhodt = self.rho_scale / self.t_scale * drho_dthat
        div_p = self.p_scale / self.x_scale * dp_dxhat
        div_u = self.u_scale / self.x_scale * du_dxhat

        p = p_hat * self.p_scale
        rho = rho_hat * self.rho_scale

        Lrho = self.compute_Lrho(drhodt)
        
        # x = x_hat * self.x_scale
        # t = t_hat * self.t_scale
        # S_M = self.S_M(x,t)

        r1, r2, r3 = self.objective_coupled_damping_homo(dudt=dudt, drhodt=drhodt, div_p=div_p, div_u=div_u, p=p, rho=rho, Lrho=Lrho, plus_attenuation=plus_attenuation)

        return r1, r2, r3

    def compute_linear_second_order_residuals(self, x_hat, t_hat, p_hat):
        '''d2p/dt2 - c0^2 * d2p/dx2 - c0^2 * dS_Mdt = 0'''
        dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
        dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]

        d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
        d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]

        d2p_dt2 = (self.p_scale / self.t_scale**2) * d2p_dt2_hat
        d2p_dx2 = (self.p_scale / self.x_scale**2) * d2p_dx2_hat

        # x = x_hat * self.x_scale
        # t = t_hat * self.t_scale
        # dS_M_dt = self.dS_M_dt(x, t)

        r = self.objective_reduced_linear_homo(d2p_dt2=d2p_dt2, d2p_dx2=d2p_dx2)

        return r

    def compute_nonlinear_second_order_residuals(self, x_hat, t_hat, p_hat):
        '''d2p/dt2 - c0^2 * d2p/dx2 - c0^2 * dS_Mdt = 0'''
        dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
        dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]

        d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
        d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]

        d3p_dx2dt_hat = torch.autograd.grad(d2p_dx2_hat, t_hat,torch.ones_like(d2p_dx2_hat),create_graph=True)[0]

        dpdt = (self.p_scale / self.t_scale) * dp_dt_hat
        d2p_dt2 = (self.p_scale / self.t_scale**2) * d2p_dt2_hat
        d2p_dx2 = (self.p_scale / self.x_scale**2) * d2p_dx2_hat
        d3p_dx2dt = (self.p_scale / (self.x_scale** 2 * self.t_scale)) * d3p_dx2dt_hat

        p = p_hat * self.p_scale

        # x = x_hat * self.x_scale
        # t = t_hat * self.t_scale
        # dS_M_dt = self.dS_M_dt(x, t)

        r = self.objective_reduced_nonlinear_homo(d3p_dx2dt=d3p_dx2dt, d2p_dt2=d2p_dt2, d2p_dx2=d2p_dx2, dpdt=dpdt, p=p)

        return r

    def compute_nonlinear_undamped_second_order_residuals(self, x_hat, t_hat, p_hat):
        '''d2p/dt2 - c0^2 * d2p/dx2 - c0^2 * dS_Mdt = 0'''
        dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
        dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]

        d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
        d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]

        dpdt = (self.p_scale / self.t_scale) * dp_dt_hat
        d2p_dt2 = (self.p_scale / self.t_scale**2) * d2p_dt2_hat
        d2p_dx2 = (self.p_scale / self.x_scale**2) * d2p_dx2_hat

        p = p_hat * self.p_scale

        # x = x_hat * self.x_scale
        # t = t_hat * self.t_scale
        # dS_M_dt = self.dS_M_dt(x, t)

        r = self.objective_reduced_nonlinear_undamped_homo(d2p_dt2=d2p_dt2, d2p_dx2=d2p_dx2, dpdt=dpdt, p=p)

        return r

    def compute_damping_second_order_residuals(self, x_hat, t_hat, p_hat, plus_attenuation=False):
        '''d2p/dt2 - c0^2 * d2p/dx2 - c0^2 * dS_Mdt = 0'''
        dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
        dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]

        d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
        d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]

        d3p_dx2dt_hat = torch.autograd.grad(d2p_dx2_hat, t_hat,torch.ones_like(d2p_dx2_hat),create_graph=True)[0]

        dpdt = (self.p_scale / self.t_scale) * dp_dt_hat
        d2p_dt2 = (self.p_scale / self.t_scale**2) * d2p_dt2_hat
        d2p_dx2 = (self.p_scale / self.x_scale**2) * d2p_dx2_hat
        d3p_dx2dt = (self.p_scale / (self.x_scale** 2 * self.t_scale)) * d3p_dx2dt_hat

        p = p_hat * self.p_scale

        # x = x_hat * self.x_scale
        # t = t_hat * self.t_scale
        # dS_M_dt = self.dS_M_dt(x, t)

        r = self.objective_reduced_damping_homo(d3p_dx2dt=d3p_dx2dt, d2p_dt2=d2p_dt2, d2p_dx2=d2p_dx2, plus_attenuation=plus_attenuation)

        return r


    # def compute_linear_second_order_residuals_scaled(self, x_hat, t_hat, p_hat):
    #     '''calculate the residual of the second-order single wave equation: 
    #         d2p/dt2 - c0^2 * d2p/dx2 - c0^2 * dS_Mdt = 0

    #         d2p/dt2 = (p_scale / t_scale^2) * d2p/dt2_hat
    #         d2p/dx2 = (p_scale / x_scale^2) * d2p/dx2_hat
    #         dS_Mdt = (1.0 / t_scale) * dS_Mdt_hat (not used in the following)
            
    #         =>  1/c0^2 * d2p/dt2_hat - (t_scale^2 / x_scale^2) * d2p/dx2_hat - (t_scale/p_scale) * dS_Mdt = 0
    #         '''
    #     dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]

    #     d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
    #     d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]

    #     # x = x_hat * self.x_scale
    #     # t = t_hat * self.t_scale
    #     # dS_M_dt = self.dS_M_dt(x, t)

    #     coeff_1 = self.t_scale**2 / self.x_scale**2
    #     # coeff_2 = self.t_scale / self.p_scale
    #     r_hat = (1.0 / self.params.c0**2) * d2p_dt2_hat - coeff_1 * d2p_dx2_hat #- coeff_2 * dS_M_dt

    #     return r_hat
    
    # def compute_nonlinear_second_order_residuals_scaled(self, x_hat, t_hat, p_hat):
    #     '''calculate the residual of the second-order nonlinear heterogeneous wave equation:
    #         (1/c0^2) * d2p/dt2 - d2p/dx2 - tau * d3p/(dx2 dt) + (1/rho0) * (drho0/dx) * dp/dx (=0 in homogeneous case) = beta/(rho0*c0^4) * d2(p^2)/dt2
            
    #         d2p/dt2 = (p_scale / t_scale^2) * d2p/dt2_hat
    #         d2p/dx2 = (p_scale / x_scale^2) * d2p/dx2_hat
    #         d3p/(dx2 dt) = (p_scale / (x_scale^2 * t_scale)) * d3p/(dx2 dt)_hat 
    #         d2(p^2)/dt2 = (p_scale^2 / t_scale^2) * d2(p^2)/dt2_hat
    #         =>
    #         (1/c0^2) * d2p/dt2_hat
    #         - (t_scale**2 / x_scale**2) * d2p/dx2_hat
    #         - (t_scale / x_scale**2) * tau * d3p/(dx2 dt)_hat 
    #         + (t_scale**2 / x_scale**2) * (1/rho0) * drho0/dx_hat * dp/dx_hat (not used in homogeneous case)
    #         = beta/(rho0*c0^4) * d2(p^2)/dt2_hat
    #     '''
    #     dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
    #     d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]
    #     # d3p_dx2dt_hat = torch.autograd.grad(d2p_dx2_hat, t_hat,torch.ones_like(d2p_dx2_hat),create_graph=True)[0]
    #     d2p2_dt2_hat = 2.0 * (dp_dt_hat**2+ p_hat * d2p_dt2_hat)

    #     r_hat = (
    #         (1.0 / self.params.c0**2) * d2p_dt2_hat                                                      # 1e-4  
    #         - (self.t_scale**2 / self.x_scale**2) * d2p_dx2_hat                                          # 1e-5
    #         # - (self.t_scale / self.x_scale**2) * self.params.tau * d3p_dx2dt_hat                         # 1e6: (1e-2) * (1e3) * (1e5)
    #         # + (self.t_scale**2/ self.x_scale) * (1.0 / self.params.rho0) * drho0_dx * dp_dx_hat
    #         - self.p_scale * self.params.beta / (self.params.rho0 * self.params.c0**4) * d2p2_dt2_hat    #1e-6
    #     )

    #     # print("1:", ((1.0 / self.params.c0**2) * d2p_dt2_hat).mean().item())
    #     # print("2:", ((self.t_scale**2 / self.x_scale**2) * d2p_dx2_hat).mean().item())
    #     # print("3:", ((self.t_scale / self.x_scale**2) * self.params.tau * d3p_dx2dt_hat).mean().item())
    #     # print("4:", (self.p_scale * self.params.beta / (self.params.rho0 * self.params.c0**4) * d2p2_dt2_hat).mean().item())
    #     # print("d3p_dx2dt_hat:", d3p_dx2dt_hat.mean().item())
    #     # print("tau:", self.params.tau)
    #     # print("(self.t_scale / self.x_scale**2)", (self.t_scale / self.x_scale**2))

    #     return r_hat

    # def compute_damping_second_order_residuals_scaled(self, x_hat, t_hat, p_hat):
    #     '''calculate the residual of the second-order nonlinear heterogeneous wave equation:
    #         (1/c0^2) * d2p/dt2 - d2p/dx2 - tau * d3p/(dx2 dt) + (1/rho0) * (drho0/dx) * dp/dx (=0 in homogeneous case) = beta/(rho0*c0^4) * d2(p^2)/dt2
            
    #         d2p/dt2 = (p_scale / t_scale^2) * d2p/dt2_hat
    #         d2p/dx2 = (p_scale / x_scale^2) * d2p/dx2_hat
    #         d3p/(dx2 dt) = (p_scale / (x_scale^2 * t_scale)) * d3p/(dx2 dt)_hat 
    #         d2(p^2)/dt2 = (p_scale^2 / t_scale^2) * d2(p^2)/dt2_hat
    #         =>
    #         (1/c0^2) * d2p/dt2_hat
    #         - (t_scale**2 / x_scale**2) * d2p/dx2_hat
    #         - (t_scale / x_scale**2) * tau * d3p/(dx2 dt)_hat 
    #         + (t_scale**2 / x_scale**2) * (1/rho0) * drho0/dx_hat * dp/dx_hat (not used in homogeneous case)
    #         = beta/(rho0*c0^4) * d2(p^2)/dt2_hat
    #     '''
    #     dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
    #     d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]
    #     d3p_dx2dt_hat = torch.autograd.grad(d2p_dx2_hat, t_hat,torch.ones_like(d2p_dx2_hat),create_graph=True)[0]
    #     # d2p2_dt2_hat = 2.0 * (dp_dt_hat**2+ p_hat * d2p_dt2_hat)

    #     r_hat = (
    #         (1.0 / self.params.c0**2) * d2p_dt2_hat
    #         - (self.t_scale**2 / self.x_scale**2) * d2p_dx2_hat
    #         + (self.t_scale / self.x_scale**2) * self.params.tau * d3p_dx2dt_hat
    #         # + (self.t_scale**2/ self.x_scale) * (1.0 / self.params.rho0) * drho0_dx * dp_dx_hat
    #         # - self.p_scale * (self.params.beta / (self.params.rho0 * self.params.c0**4)) * d2p2_dt2_hat
    #     )
    #     return r_hat


    # def objective_func_linear_homo_scaled(self, dudt_hat, drhodt_hat, div_p_hat, div_u_hat, p_hat, rho_hat): 
    #     '''linear homogeneous case
    #         dp/dt = (p_scale / t_scale) * dp/dt_hat
    #         dp/dx = (p_scale / x_scale) * dp/dx_hat
    #         d2p/dt2 = (p_scale / t_scale^2) * d2p/dt2_hat
    #         d2p/dx2 = (p_scale / x_scale^2) * d2p/dx2_hat
    #         '''
    #     r1_hat = dudt_hat + (1.0/self.params.rho0) * (self.t_scale / self.x_scale) * (self.p_scale / self.u_scale) * div_p_hat
    #     r2_hat = drhodt_hat + self.params.rho0 * (self.t_scale / self.x_scale) * (self.u_scale / self.rho_scale) * div_u_hat
    #     r3_hat = p_hat - self.params.c0**2 * (self.rho_scale / self.p_scale) * rho_hat 

    #     return r1_hat, r2_hat, r3_hat
    
    # def objective_func_linear_heter(self, dudt, drhodt, div_p, div_u, p, rho, u, div_rho_0, Lrho): 
    #     '''linear heterogeneous case'''
    #     r1 = dudt + (1.0/self.params.rho0) * div_p
    #     r2 = drhodt + self.params.rho0 * div_u + u*div_rho_0    # add u*div_rho_0
    #     r3 = p - self.params.c0**2 * (rho + self.params.d * div_rho_0 - Lrho)

    #     return r1, r2, r3

    # def objective_func_nonlinear_heter(self, dudt, drhodt, div_p, div_u, p, rho, u, div_rho_0, Lrho): 
    #     '''nonlinear case'''
    #     r1 = dudt + (1.0/self.params.rho0) * div_p
    #     r2 = drhodt + (2*rho + self.params.rho0) * div_u + u*div_rho_0 
    #     r3 = p - self.params.c0**2 * (rho + self.params.d*div_rho_0 + (self.params.BonA/2) * (rho**2)/self.params.rho0 - Lrho)

    #     return r1, r2, r3

    # def objective_nonlinear_heter_p(self, d3p_dx2dt, d2p_dt2, d2p_dx2, dpdt, dpdx, p, div_rho_0): 
    #     d2p2_dt2 = 2 * dpdt**2 + 2 * p * d2p_dt2
    #     r = (
    #         1/(self.params.c0**2) * d2p_dt2
    #         - d2p_dx2
    #         - self.params.tau * d3p_dx2dt 
    #         + 1/self.params.rho0 * div_rho_0 * dpdx 
    #         - self.params.beta/(self.params.rho0 * self.params.c0**4) * d2p2_dt2
    #     )
    #     return r

    # def compute_div_rho_0(self, x_hat):
    #     """
    #     Compute d(rho_0)/dx at physical coordinates x.
    #     """
    #     rho_0 = self.rho_0(x_hat)

    #     div_rho_0 = torch.autograd.grad(
    #         rho_0,
    #         x_hat,
    #         grad_outputs=torch.ones_like(rho_0),
    #         create_graph=True
    #     )[0]

    #     return div_rho_0

    # def compute_residuals_linear_homo_scaled(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
    #     du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
    #     drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
    #     dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0] 

    #     r1_hat, r2_hat, r3_hat = self.objective_func_linear_homo_scaled(dudt_hat=dudt_hat, drhodt_hat=drhodt_hat, div_p_hat=dp_dxhat, div_u_hat=du_dxhat, p_hat=p_hat, rho_hat=rho_hat)

    #     return r1_hat, r2_hat, r3_hat
        
    # def compute_residuals_linear_heter(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
    #     du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
    #     drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
    #     dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]
        
    #     dudt = self.u_scale / self.t_scale * du_dthat
    #     drhodt = self.rho_scale / self.t_scale * drho_dthat
    #     div_p = self.p_scale / self.x_scale * dp_dxhat
    #     div_u = self.u_scale / self.x_scale * du_dxhat

    #     div_rho_0 = 0 # for homogeneous cases

    #     p = p_hat * self.p_scale
    #     rho = rho_hat * self.rho_scale
    #     u = u_hat * self.u_scale
        
    #     r1, r2, r3 = self.objective_func_linear_heter(dudt=dudt, drhodt=drhodt, div_p=div_p, div_u=div_u, p=p, rho=rho, u=u, div_rho_0=div_rho_0, Lrho=Lrho)

    #     return r1, r2, r3

    # def compute_residuals_nonlinear_heter(self, x_hat, t_hat, u_hat, p_hat, rho_hat, batch_size):
    #     du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
    #     drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
    #     dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]

    #     dudt = self.u_scale / self.t_scale * du_dthat
    #     drhodt = self.rho_scale / self.t_scale * drho_dthat
    #     div_p = self.p_scale / self.x_scale * dp_dxhat
    #     div_u = self.u_scale / self.x_scale * du_dxhat

    #     div_rho_0 = self.compute_div_rho_0(x_hat)

    #     p = p_hat * self.p_scale
    #     rho = rho_hat * self.rho_scale
    #     u = u_hat * self.u_scale
        
    #     Lrho = self.compute_Lrho(drhodt)

    #     r1, r2, r3 = self.objective_func_nonlinear_heter(dudt=dudt, drhodt=drhodt, div_p=div_p, div_u=div_u, p=p, rho=rho, u=u, div_rho_0=div_rho_0, Lrho=Lrho)

    #     return r1, r2, r3

    # def objective_func_linear_homo_u_p(self, dudt, dpdt, div_p, div_u): 
    #     # rho = p / self.params.c0**2
    #     # drhodt = dp_dt / self.params.c0**2

    #     # r1 = dudt + (1.0/self.params.rho0) * div_p
    #     # r2 = drhodt + self.params.rho0 * div_u
    #     # r3 = p - self.params.c0**2 * rho 
    #     # ---->
    #     # r1 = dudt + (1.0/self.params.rho0) * div_p
    #     # r2 = (1/self.params.c0**2) * dp_dt + self.params.rho0 * div_u

    #     '''two equations case'''
    #     r1 = dudt + (1.0/self.params.rho0) * div_p
    #     r2 = (1/self.params.c0**2) * dpdt + self.params.rho0 * div_u

    #     return r1, r2

    # def compute_residuals_nonlinear_p_scaled(self, x_hat, t_hat, p_hat):
    #     dp_dt_hat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     dp_dx_hat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]

    #     d2p_dt2_hat = torch.autograd.grad(dp_dt_hat, t_hat, torch.ones_like(dp_dt_hat), create_graph=True)[0]
    #     d2p_dx2_hat = torch.autograd.grad(dp_dx_hat, x_hat, torch.ones_like(dp_dx_hat), create_graph=True)[0]
    #     d3p_dx2dt_hat = torch.autograd.grad(d2p_dx2_hat, t_hat, torch.ones_like(d2p_dx2_hat), create_graph=True)[0]
        
    #     dpdt = self.p_scale / self.t_scale * dp_dt_hat
    #     dpdx = self.p_scale / self.x_scale * dp_dx_hat
    #     d2p_dt2 = self.p_scale / (self.t_scale ** 2) * d2p_dt2_hat
    #     d2p_dx2 = self.p_scale / (self.x_scale ** 2) * d2p_dx2_hat
    #     d3p_dx2dt = self.p_scale / (self.x_scale ** 2 * self.t_scale) * d3p_dx2dt_hat

    #     p = p_hat * self.p_scale

    #     r = self.objective_nonlinear_homo_p(d3p_dx2dt=d3p_dx2dt, d2p_dt2=d2p_dt2, d2p_dx2=d2p_dx2, dpdt=dpdt, dpdx=dpdx, p=p)

    #     return r

    # def compute_residuals_linear_homo_u_p_scaled(self, x_hat, t_hat, u_hat, p_hat):
    #     du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
    #     dp_dthat = torch.autograd.grad(p_hat, t_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]
    #     du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]

    #     dudt = self.u_scale / self.t_scale * du_dthat
    #     dpdt = self.p_scale / self.t_scale * dp_dthat
    #     div_p = self.p_scale / self.x_scale * dp_dxhat
    #     div_u = self.u_scale / self.x_scale * du_dxhat

    #     r1, r2 = self.objective_func_linear_homo_u_p(dudt, dpdt, div_p, div_u)

    #     return r1, r2
    
    # def compute_r1_scaled(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
    #     du_dthat = torch.autograd.grad(u_hat, t_hat, torch.ones_like(u_hat), create_graph=True)[0]
    #     dp_dxhat = torch.autograd.grad(p_hat, x_hat, torch.ones_like(p_hat), create_graph=True)[0]

    #     dudt = self.u_scale / self.t_scale * du_dthat
    #     div_p = self.p_scale / self.x_scale * dp_dxhat

    #     return dudt + (1.0/self.params.rho0) * div_p
    
    # def compute_r2_scaled(self, x_hat, t_hat, u_hat, p_hat, rho_hat):
    #     drho_dthat = torch.autograd.grad(rho_hat, t_hat, torch.ones_like(rho_hat), create_graph=True)[0]
    #     du_dxhat = torch.autograd.grad(u_hat, x_hat, torch.ones_like(u_hat), create_graph=True)[0]
    #     drho_dxhat = torch.autograd.grad(rho_hat, x_hat, torch.ones_like(rho_hat), create_graph=True)[0]

    #     drhodt = self.rho_scale / self.t_scale * drho_dthat
    #     div_u = self.u_scale / self.x_scale * du_dxhat
    #     div_rho = self.rho_scale / self.x_scale * drho_dxhat

    #     u = u_hat * self.u_scale
    #     rho = rho_hat * self.rho_scale

    #     x = x_hat * self.x_scale
    #     t = t_hat * self.t_scale

    #     SM_val = self.S_M(x, t)

    #     return drhodt + (2*rho + self.params.rho0) * div_u + u*div_rho - SM_val

    # def compute_r3_scaled(self, x_hat, t_hat, u_hat, p_hat, rho_hat): 
    #     p = p_hat * self.p_scale
    #     rho = rho_hat * self.rho_scale
    #     return p - self.params.c0**2 * rho

    # def calculate_relative_error(self, x, t, u, p, rho): 
    #     '''calculte the reisudals of the PDE system:
    #         error_r1 = r1 / (|du/dt| + |(1/rho0) * div_p|)
    #         error_r2 = r2 / (|drho/dt| + |(2*rho + rho0) * div_u| + |u * div_rho| - S_M
    #         r3 = p - c0^2 * (rho + d * div_rho + (BonA/2)*(rho^2)/rho0 - L*rho)
    #         L = tau * d/dt(-Delta)^(y/2-1) + eta * (-Delta)^((y+1)/2 - 1)
    #     '''
    #     dudt = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    #     drhodt = torch.autograd.grad(rho, t, torch.ones_like(rho), create_graph=True)[0]

    #     div_p  = torch.autograd.grad(p, x, torch.ones_like(p), create_graph=True)[0]
    #     div_u   = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    #     div_rho = torch.autograd.grad(rho, x, torch.ones_like(rho), create_graph=True)[0]

    #     # x1 = x.squeeze(-1)
    #     # u1 = u.squeeze(-1)

    #     # if self.params.tau != 0.0 or self.params.eta != 0.0:
    #     #     lap_frac_y1  = self._fractional_laplacian_1d(u1, x1, self.params.y/2 - 1)
    #     #     lap_frac_y2 = self._fractional_laplacian_1d(u1, x1, (self.params.y+1)/2 - 1)
    #     #     t1 = t.squeeze(-1)
    #     #     L1 = (self.params.tau * torch.autograd.grad(lap_frac_y1, t1, torch.ones_like(lap_frac_y1), create_graph=True)[0] 
    #     #           + self.params.eta * lap_frac_y2) # need to be fix
    #     #     L = L1.view(-1, 1)
    #     # else:
    #     #     L = torch.zeros_like(u)

    #     # SF_val = self.S_F(x, t)
    #     # SM_val = self.S_M(x, t)

    #     r1 = dudt + (1.0/self.params.rho0) * div_p
    #     r2 = drhodt + (2*rho + self.params.rho0) * div_u + u*div_rho
    #     # r3 = p - self.params.c0**2 * (rho + self.params.d*div_rho + (self.params.BonA/2) * (rho**2)/self.params.rho0 - L*rho)
    #     r3 = p - self.params.c0**2 * rho  # linear case

    #     return r1, r2, r3

    def sample_batch(self, N, device, time_sampling_ratio=0.3):
        ix = np.random.randint(0, self.params.Nx, N)
        it = np.random.randint(0, int(self.params.Nt * time_sampling_ratio), N)

        x_hat, t_hat, u_hat, p_hat, rho_hat = self.scale(x=self.x_fd[ix], t=self.t_fd[it], u=self.u_fd[ix, it], p=self.p_fd[ix, it], rho=self.rho_fd[ix, it])

        X = torch.tensor(np.stack([x_hat, t_hat], axis=1), dtype=torch.float32, device=device)
        Y = torch.tensor(np.stack([u_hat, rho_hat, p_hat], axis=1), dtype=torch.float32, device=device)
        return X, Y
    
    def sample_batch_test(self, N, device, train_times):
        ix = np.random.randint(0, self.params.Nx, N)
        it = np.random.choice(train_times, size=N, replace=True)
        x_hat, t_hat, u_hat, p_hat, rho_hat = self.scale(x=self.x_fd[ix], t=self.t_fd[it], u=self.u_fd[ix, it], p=self.p_fd[ix, it], rho=self.rho_fd[ix, it])

        X = torch.tensor(np.stack([x_hat, t_hat], axis=1), dtype=torch.float32, device=device)
        Y = torch.tensor(np.stack([u_hat, rho_hat, p_hat], axis=1), dtype=torch.float32, device=device)
        return X, Y

    def sample_batch_small_domain(self, N, device, t_range=1000, x_range=100):
        ix = np.random.choice(x_range, size=N, replace=True)
        it = np.random.choice(t_range, size=N, replace=True)
        x_hat, t_hat, u_hat, p_hat, rho_hat = self.scale(x=self.x_fd[ix], t=self.t_fd[it], u=self.u_fd[ix, it], p=self.p_fd[ix, it], rho=self.rho_fd[ix, it])

        X = torch.tensor(np.stack([x_hat, t_hat], axis=1), dtype=torch.float32, device=device)
        Y = torch.tensor(np.stack([u_hat, rho_hat, p_hat], axis=1), dtype=torch.float32, device=device)
        return X, Y
    
    # def compute_amplitude(self, pressure):
    #     signal = pressure.flatten()

    #     N = pressure.shape[0]

    #     fft_vals = torch.fft.rfft(signal)
    #     f = torch.fft.rfftfreq(N, self.params.dt)
    #     amplitude = 2.0 / N * torch.abs(fft_vals)

    #     return f.cpu().numpy(), amplitude.cpu().numpy()

    def compute_mendousse_amplitude(self):
        self.mendousse_f_index, self.mendousse_f_value = self.compute_amplitude(torch.tensor(self.p_mendousse))
    
    def compute_kwave_amplitude(self):
        self.kwave_f_index, self.kwave_f_value = self.compute_amplitude(torch.tensor(self.p_fd[:, self.params.x_px]))

    def plot_pinn_result_at_fixed_x(self, pinn, step, check_x_point=None, max_t_point=20000, save_path=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if check_x_point is None:
            check_x_point = self.params.detector_pos
            check_x = self.params.x_detector
        else:
            check_x = (check_x_point-1) * self.params.dx

        t = torch.linspace(0, (max_t_point-1) * self.params.dt, self.params.Nt, device=device)
        t_plot = t.unsqueeze(1)
        x_plot = torch.full_like(t_plot, check_x, device=device)

        x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
        xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

        with torch.no_grad():
            pred_plot_hat = pinn(xt_plot_hat)
            # u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()
            # rho_pred_t_hat = pred_plot_hat[:, 1].cpu().numpy()
            p_pred_t_hat = pred_plot_hat[:, 2]
            
            p_pred_t = p_pred_t_hat * self.p_scale
            # u_pred_t = u_pred_t_hat * self.u_scale
            # rho_pred_t = rho_pred_t_hat * self.rho_scale
        
        t_np = t.cpu().numpy()
        p_pred_np = p_pred_t.cpu().numpy()

        plot_2d_pinn_local(t_np, p_pred_np, step, check_x_point, save_path=save_path)
    
    def plot_pinn_result_against_kwave_first_order(self, pinn, step, time_sampling_ratio, t_sampling_min=None, t_sampling_max=None, check_x_point=None, two_equations=False, t_mid=True, save_path=None):
        '''x coordinate is fixed'''
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if check_x_point is None:
            check_x_point = self.params.detector_pos
            check_x = self.params.x_detector
        else:
            check_x = (check_x_point-1) * self.params.dx

        t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
        x_plot = torch.full_like(t_plot, check_x, device=device)

        x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
        xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

        with torch.no_grad():
            pred_plot_hat = pinn(xt_plot_hat)
            u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()
            p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()

            p_pred_t = p_pred_t_hat * self.p_scale
            u_pred_t = u_pred_t_hat * self.u_scale

            if two_equations:
                rho_pred_t = p_pred_t / self.params.c0**2
            else: 
                rho_pred_t_hat = pred_plot_hat[:, 1].cpu().numpy()
                rho_pred_t = rho_pred_t_hat * self.rho_scale
            
        p_kwave = self.p_fd[check_x_point-1, :] 
        u_kwave = self.u_fd[check_x_point-1, :] 
        rho_kwave = self.rho_fd[check_x_point-1, :] 
       
        plot_2d_u_rho_p(t_fd=self.t_fd, u_pred_t=u_pred_t, u_kwave=u_kwave, rho_pred_t=rho_pred_t, rho_kwave=rho_kwave, p_pred_t=p_pred_t, p_kwave=p_kwave, i=step, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, check_x_point=check_x_point, t_mid=t_mid, save_path=save_path)
    
    def plot_pinn_results_against_kwave_first_order_3(self, pinn, step, check_x_points, time_sampling_ratio, t_sampling_min=None, t_sampling_max=None, two_equations=False, t_mid=True, save_path=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        data_list = []

        for check_x_point in check_x_points:
            check_x = (check_x_point - 1) * self.params.dx

            t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
            x_plot = torch.full_like(t_plot, check_x, device=device)
            x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)

                u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()
                rho_pred_t_hat = pred_plot_hat[:, 1].cpu().numpy()
                p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()

                p_pred_t = p_pred_t_hat * self.p_scale
                u_pred_t = u_pred_t_hat * self.u_scale
                rho_pred_t = rho_pred_t_hat * self.rho_scale

            p_kwave = self.p_fd[check_x_point - 1, :]
            u_kwave = self.u_fd[check_x_point - 1, :]
            rho_kwave = self.rho_fd[check_x_point - 1, :]

            data_list.append((self.t_fd, u_pred_t, u_kwave, rho_pred_t, rho_kwave, p_pred_t, p_kwave, check_x_point))

        plot_3_x_points(data_list=data_list, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, step=step, save_path=save_path)

    def plot_pinn_results_against_kwave_first_order_6(self, pinn, step, time_sampling_ratio, t_sampling_min, t_sampling_max, check_x_points_1, check_x_points_2, save_path_1=None, save_path_2=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        label_fontsize = 16
        tick_fontsize = 14
        legend_fontsize = 14

        # Collect prediction and k-Wave data for all six spatial points.
        all_data = []

        for check_x_point in check_x_points_1 + check_x_points_2:
            check_x = (check_x_point - 1) * self.params.dx

            t_plot = torch.tensor(
                self.t_fd, dtype=torch.float32, device=device
            ).unsqueeze(1)
            x_plot = torch.full_like(t_plot, check_x)

            x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)

                u_pred_t = pred_plot_hat[:, 0].cpu().numpy() * self.u_scale
                rho_pred_t = pred_plot_hat[:, 1].cpu().numpy() * self.rho_scale
                p_pred_t = pred_plot_hat[:, 2].cpu().numpy() * self.p_scale

            p_kwave = self.p_fd[check_x_point - 1, :]
            u_kwave = self.u_fd[check_x_point - 1, :]
            rho_kwave = self.rho_fd[check_x_point - 1, :]

            all_data.append((
                self.t_fd, u_pred_t, u_kwave,
                rho_pred_t, rho_kwave,
                p_pred_t, p_kwave, check_x_point
            ))

        data_list_1 = all_data[:len(check_x_points_1)]
        data_list_2 = all_data[len(check_x_points_1):]

        def create_figure(data_list):
            fig, axes = plt.subplots(6, 3, figsize=(15, 18), sharex=True)

            for col, data in enumerate(data_list):
                t_fd, u_pred_t, u_kwave, rho_pred_t, rho_kwave, p_pred_t, p_kwave, check_x_point = data

                if t_sampling_max is not None:
                    mask = t_fd <= t_sampling_max
                else:
                    mask = np.ones(len(t_fd), dtype=bool)

                # Velocity
                axes[0, col].plot(t_fd[mask], u_kwave[mask], label="k-Wave reference", color="red", linewidth=0.8)
                axes[0, col].plot(t_fd[mask], u_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
                axes[1, col].plot(t_fd[mask], (u_pred_t - u_kwave)[mask], color="black", linewidth=0.8, label="Error" if col == 2 else None)

                # Density
                axes[2, col].plot(t_fd[mask], rho_kwave[mask], label="k-Wave reference", color="red", linewidth=0.8)
                axes[2, col].plot(t_fd[mask], rho_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
                axes[3, col].plot(t_fd[mask], (rho_pred_t - rho_kwave)[mask], color="black", linewidth=0.8)

                # Pressure
                axes[4, col].plot(t_fd[mask], p_kwave[mask], label="k-Wave reference", color="red", linewidth=0.8)
                axes[4, col].plot(t_fd[mask], p_pred_t[mask], label="PINN prediction", color="blue", linewidth=0.8)
                axes[5, col].plot(t_fd[mask], (p_pred_t - p_kwave)[mask], color="black", linewidth=0.8)

                # Shade the region beyond the supervised-data time range.
                if t_sampling_max is not None:
                    for ax in axes[:, col]:
                        ax.axvspan(t_sampling_max, t_fd[-1], color="grey", alpha=0.3)

                # Shade the PDE sampling region.
                if t_sampling_min is not None and t_sampling_max is not None:
                    for ax in axes[:, col]:
                        ax.axvspan(t_sampling_min, t_sampling_max, color="orange", alpha=0.2)

                axes[0, col].set_title(f"x-grid point {check_x_point}", fontsize=16, pad=10)

            # Axis labels
            axes[0, 0].set_ylabel(r"Velocity $u$ [$\mathrm{m\,s^{-1}}$]", fontsize=label_fontsize)
            axes[1, 0].set_ylabel(r"Velocity error [$\mathrm{m\,s^{-1}}$]", fontsize=label_fontsize)
            axes[2, 0].set_ylabel(r"Density $\rho$ [$\mathrm{kg\,m^{-3}}$]", fontsize=label_fontsize)
            axes[3, 0].set_ylabel(r"Density error [$\mathrm{kg\,m^{-3}}$]", fontsize=label_fontsize)
            axes[4, 0].set_ylabel(r"Pressure $p$ [MPa]", fontsize=label_fontsize)
            axes[5, 0].set_ylabel("Pressure error [MPa]", fontsize=label_fontsize)

            # Zero-error reference lines.
            for row in [1, 3, 5]:
                for col in range(3):
                    axes[row, col].axhline(0, color="gray", linestyle="--", linewidth=0.7)

            for ax in axes.flat:
                ax.tick_params(axis="both", labelsize=tick_fontsize)

            axes[0, 2].legend(fontsize=legend_fontsize, loc="upper right")
            axes[1, 2].legend(fontsize=legend_fontsize, loc="upper right")

            fig.tight_layout()
            return fig, axes

        # Generate both figures.
        fig1, axes1 = create_figure(data_list_1)
        fig2, axes2 = create_figure(data_list_2)

        # Match y-axis limits across all six spatial points within each row.
        for row in range(6):
            y_min = min(
                min(axes1[row, col].get_ylim()[0] for col in range(3)),
                min(axes2[row, col].get_ylim()[0] for col in range(3))
            )
            y_max = max(
                max(axes1[row, col].get_ylim()[1] for col in range(3)),
                max(axes2[row, col].get_ylim()[1] for col in range(3))
            )

            for col in range(3):
                axes1[row, col].set_ylim(y_min, y_max)
                axes2[row, col].set_ylim(y_min, y_max)

        fig1.tight_layout()
        fig2.tight_layout()

        if save_path_1 is not None:
            fig1.savefig(save_path_1, dpi=300, bbox_inches="tight")
            print(f"Saved figure at {save_path_1} successfully.")

        if save_path_2 is not None:
            fig2.savefig(save_path_2, dpi=300, bbox_inches="tight")
            print(f"Saved figure at {save_path_2} successfully.")

        if save_path_1 is None and save_path_2 is None:
            plt.show()

        plt.close(fig1)
        plt.close(fig2)

    def plot_pinn_results_against_kwave_second_order_5(self, pinn, step, check_x_points, time_sampling_ratio, t_sampling_min=None, t_sampling_max=None, two_equations=False, t_mid=True, save_path=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        data_list = []

        for check_x_point in check_x_points:
            check_x = (check_x_point - 1) * self.params.dx

            t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
            x_plot = torch.full_like(t_plot, check_x, device=device)
            x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()
                p_pred_t = p_pred_t_hat * self.p_scale

            p_kwave = self.p_fd[check_x_point - 1, :]

            data_list.append((self.t_fd, p_pred_t, p_kwave, check_x_point))

        plot_5_x_points_p(data_list=data_list, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, step=step, save_path=save_path)

    def plot_pinn_results_against_kwave_second_order_5t(self, pinn, step, check_t_points, time_sampling_ratio, t_sampling_min=None, t_sampling_max=None, two_equations=False, t_mid=True, save_path=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data_list = []

        for check_t_point in check_t_points:
            check_t = (check_t_point - 1) * self.params.dt
            x_plot = torch.tensor(self.x_fd, dtype=torch.float32, device=device).unsqueeze(1)
            t_plot = torch.full_like(x_plot, check_t)

            x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()
                p_pred_t = p_pred_t_hat * self.p_scale

            p_kwave = self.p_fd[:, check_t_point - 1]
            data_list.append((self.x_fd, p_pred_t, p_kwave, check_t_point))

        plot_5_t_points_p(data_list=data_list, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, step=step, save_path=save_path)

    # def plot_pinn_results_against_kwave_first_order_5(self, pinn, step, check_x_points, time_sampling_ratio, t_sampling_min=None, t_sampling_max=None, two_equations=False, t_mid=True, save_path=None):
    #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #     data_list = []

    #     for check_x_point in check_x_points:
    #         check_x = (check_x_point - 1) * self.params.dx

    #         t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
    #         x_plot = torch.full_like(t_plot, check_x, device=device)
    #         x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
    #         xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

    #         with torch.no_grad():
    #             pred_plot_hat = pinn(xt_plot_hat)

    #             u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()
    #             p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()

    #             p_pred_t = p_pred_t_hat * self.p_scale
    #             u_pred_t = u_pred_t_hat * self.u_scale

    #             if two_equations:
    #                 rho_pred_t = p_pred_t / self.params.c0**2
    #             else:
    #                 rho_pred_t_hat = pred_plot_hat[:, 1].cpu().numpy()
    #                 rho_pred_t = rho_pred_t_hat * self.rho_scale

    #         p_kwave = self.p_fd[check_x_point - 1, :]
    #         u_kwave = self.u_fd[check_x_point - 1, :]
    #         rho_kwave = self.rho_fd[check_x_point - 1, :]

    #         data_list.append((self.t_fd, u_pred_t, u_kwave, rho_pred_t, rho_kwave, p_pred_t, p_kwave, check_x_point))

    #     plot_5_x_points(data_list=data_list, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, step=step, save_path=save_path)

    def plot_pinn_result_against_kwave_second_order(self, pinn, step, time_sampling_ratio, t_sampling_min=None, t_sampling_max=None, check_x_point=None, save_path=None):
        '''x coordinate is fixed'''
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if check_x_point is None:
            check_x_point = self.params.detector_pos
            check_x = self.params.x_detector
        else:
            check_x = (check_x_point-1) * self.params.dx

        t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
        x_plot = torch.full_like(t_plot, check_x, device=device)

        x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
        xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

        with torch.no_grad():
            pred_plot_hat = pinn(xt_plot_hat)
            u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()
            p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()

            p_pred_t = p_pred_t_hat * self.p_scale
            
        p_kwave = self.p_fd[check_x_point-1, :] 
       
        plot_2d_p(t_fd=self.t_fd, p_pred_t=p_pred_t, p_kwave=p_kwave, i=step, time_sampling_ratio=time_sampling_ratio, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, check_x_point=check_x_point, save_path=save_path)
    
    def plot_pinn_result_no_data(self, pinn, step, t_sampling_min=None, t_sampling_max=None, check_x_point=None, save_path=None):
        '''x coordinate is fixed'''
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if check_x_point is None:
            check_x_point = self.params.detector_pos
            check_x = self.params.x_detector
        else:
            check_x = (check_x_point-1) * self.params.dx

        t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
        x_plot = torch.full_like(t_plot, check_x, device=device)

        x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
        xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

        with torch.no_grad():
            pred_plot_hat = pinn(xt_plot_hat)
            u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()
            p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()

            p_pred_t = p_pred_t_hat * self.p_scale
                   
        plot_2d_p_no_data(t_fd=self.t_fd, p_pred_t=p_pred_t, i=step, t_sampling_min=t_sampling_min, t_sampling_max=t_sampling_max, check_x_point=check_x_point, save_path=save_path)
    
    def plot_pinn_result_against_kwave_local_fixed_t(self, pinn, step, check_t_point=None, save_path=None):
        '''t coordinate is fixed'''
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if check_t_point is None:
            check_t_point = self.params.Nt
            check_t = self.params.t_end
        else:
            check_t = (check_t_point-1) * self.params.dt

        x_plot = torch.tensor(self.x_fd, dtype=torch.float32, device=device).unsqueeze(1)
        t_plot = torch.full_like(x_plot, check_t, device=device)

        x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
        xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

        with torch.no_grad():
            pred_plot_hat = pinn(xt_plot_hat)
            u_pred_x_hat = pred_plot_hat[:, 0].cpu().numpy()
            rho_pred_x_hat = pred_plot_hat[:, 1].cpu().numpy()
            p_pred_x_hat = pred_plot_hat[:, 2].cpu().numpy()
            
            p_pred_x = p_pred_x_hat * self.p_scale
            u_pred_x = u_pred_x_hat * self.u_scale
            rho_pred_x = rho_pred_x_hat * self.rho_scale

        p_kwave = self.p_fd[:, check_t_point-1] 
        u_kwave = self.u_fd[:, check_t_point-1] 
        rho_kwave = self.rho_fd[:, check_t_point-1] 
       
        plot_2d_u_rho_p_fixed_t(x_fd=self.x_fd, u_pred_x=u_pred_x, u_kwave=u_kwave, rho_pred_x=rho_pred_x, rho_kwave=rho_kwave, p_pred_x=p_pred_x, p_kwave=p_kwave, i=step, check_t_point=check_t_point, save_path=save_path)
    
    def plot_pinn_results_against_kwave_fixed_t_3(self, pinn, step, check_t_points, two_equations=False, save_path=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data_list = []
        x_plot = torch.tensor(self.x_fd, dtype=torch.float32, device=device).unsqueeze(1)

        for check_t_point in check_t_points:
            check_t = (check_t_point - 1) * self.params.dt
            t_plot = torch.full_like(x_plot, check_t, device=device)
            x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                u_pred_x_hat = pred_plot_hat[:, 0].cpu().numpy()
                rho_pred_x_hat = pred_plot_hat[:, 1].cpu().numpy()
                p_pred_x_hat = pred_plot_hat[:, 2].cpu().numpy()

                p_pred_x = p_pred_x_hat * self.p_scale
                u_pred_x = u_pred_x_hat * self.u_scale
                rho_pred_x = rho_pred_x_hat * self.rho_scale

            p_kwave = self.p_fd[:, check_t_point - 1]
            u_kwave = self.u_fd[:, check_t_point - 1]
            rho_kwave = self.rho_fd[:, check_t_point - 1]

            data_list.append((self.x_fd, u_pred_x, u_kwave, rho_pred_x, rho_kwave, p_pred_x, p_kwave, check_t_point))

        plot_3_t_points(data_list=data_list, step=step, save_path=save_path)
        
    # def plot_pinn_result_at_fixed_x_against_kwave(self, pinn, step, check_x_point=None, save_path=None):
    #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #     if check_x_point is None:
    #         check_x_point = self.params.detector_pos
    #         check_x = self.params.x_detector
    #     else:
    #         check_x = (check_x_point-1) * self.params.dx

    #     t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
    #     x_plot = torch.full_like(t_plot, check_x, device=device)

    #     x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
    #     xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

    #     with torch.no_grad():
    #         pred_plot_hat = pinn(xt_plot_hat)
    #         u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()
    #         rho_pred_t_hat = pred_plot_hat[:, 1].cpu().numpy()
    #         p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()
            
    #         p_pred_t = p_pred_t_hat * self.p_scale
    #         u_pred_t = u_pred_t_hat * self.u_scale
    #         rho_pred_t = rho_pred_t_hat * self.rho_scale

    #     p_fd_line = self.p_fd[check_x_point-1, :] 
    #     u_fd_line = self.u_fd[check_x_point-1, :] 
    #     rho_fd_line = self.rho_fd[check_x_point-1, :] 
        
    #     # c0_2rho_pinn = rho_pred_t_hat * (self.params.c0**2) * self.rho_scale
    #     # c0_2rho_kwave = self.rho_fd[check_x_point-1, :] * (self.params.c0**2)

    #     p_mendousse = self.p_mendousse[::2]
    #     p_mendousse = p_mendousse[:10000]
       
    #     plot_2d_all_models(p_mendousse, self.t_fd, p_pred_t, p_fd_line, i=step, check_x_point=check_x_point,  save_path=save_path)
    #     plot_2d_u_rho(self.t_fd, u_pred_t, u_fd_line, rho_pred_t, rho_fd_line, i=step, check_x_point=check_x_point, save_path=save_path)

    def plot_pinn_result_at_fixed_t(self, pinn, step, check_x_point=1510, save=False, save_path=None): 
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        t_plot = torch.tensor(self.t_fd, dtype=torch.float32, device=device).unsqueeze(1)
        x_plot = torch.full_like(t_plot, (check_x_point-1) * self.params.dx, device=device)

        x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
        xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

        with torch.no_grad():
            pred_plot_hat = pinn(xt_plot_hat)
            p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()
            p_pred_t = p_pred_t_hat * self.p_scale

        plot_2d_pinn(self.p_mendousse, self.t_fd, p_pred_t, i=step, check_x_point=check_x_point, save=save, save_path=save_path)

    def plot_pinn_result_at_fixed_x_against_exact_solution(self, pinn, step, check_x_point=1510, check_t_point=20000, plot_options=PlotOptions(), save=False, save_path=None): 
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        t_max = self.params.t_end
        num_points = 2 * check_t_point

        t_plot = torch.linspace(0, t_max, num_points, device=device).unsqueeze(1)
        x_plot = torch.full_like(t_plot, (check_x_point - 1) * self.params.dx, device=device)

        x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
        xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

        pred_plot_hat = pinn(xt_plot_hat)

        if plot_options.p:
            with torch.no_grad():
                p_pred_t_hat = pred_plot_hat[:, 2].cpu().numpy()

            p_pred_t = p_pred_t_hat * self.p_scale
            t_ref = torch.linspace(0, t_max, num_points)

            save_path_p = save_path.replace(".png", "_p.png")
            plot_2d_pinn(self.p_mendousse[0:num_points], t_ref, p_pred_t, i=step, check_x_point=check_x_point, save=save, save_path=save_path_p, label='p')
        
        if plot_options.u:
            with torch.no_grad():
                u_pred_t_hat = pred_plot_hat[:, 0].cpu().numpy()

            u_pred_t = u_pred_t_hat * self.u_scale
            t_ref = torch.linspace(0, t_max, num_points)
            save_path_u = save_path.replace(".png", "_u.png")
            plot_2d_pinn(self.p_mendousse[0:num_points], t_ref, u_pred_t, i=step, check_x_point=check_x_point, save=save, save_path=save_path_u, label='u')
        
        if plot_options.rho:
            with torch.no_grad():
                rho_pred_t_hat = pred_plot_hat[:, 1].cpu().numpy()

            rho_pred_t = rho_pred_t_hat * self.rho_scale
            t_ref = torch.linspace(0, t_max, num_points)
            rho_exact = self.p_mendousse[0:num_points] / (self.params.c0**2)

            save_path_rho = save_path.replace(".png", "_rho.png")
            plot_2d_pinn(rho_exact, t_ref, rho_pred_t, i=step, check_x_point=check_x_point, save=save, save_path=save_path_rho, label='rho')
        
        if plot_options.p and plot_options.rho:
            r3 = p_pred_t - self.params.c0**2 * rho_pred_t

            save_path_r3 = save_path.replace(".png", "_r3.png")
            exact_r3 = np.zeros_like(r3)
            plot_2d_pinn(exact_r3, t_ref, r3, i=step, check_x_point=check_x_point, save=save, save_path=save_path_r3, label='r3')

    def relative_l2_error(self, pred, ref):
        pred = np.asarray(pred)
        ref = np.asarray(ref)
        return np.linalg.norm(pred - ref) / np.linalg.norm(ref)

    def calculate_l2_error_pressure(self, pinn, train_times, val_times):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch_size = 30

        def calculate_for_times(times):
            error_sq_sum = 0.0
            ref_sq_sum = 0.0

            for start in range(0, len(times), batch_size):
                times_batch = times[start:start + batch_size]

                x = torch.tensor(
                    self.x_fd,
                    dtype=torch.float32,
                    device=device
                )

                t = torch.tensor(
                    [(t - 1) * self.params.dt for t in times_batch],
                    dtype=torch.float32,
                    device=device
                )

                x_plot = x.repeat(len(times_batch))
                t_plot = t.repeat_interleave(len(self.x_fd))

                x_plot = x_plot.unsqueeze(1)
                t_plot = t_plot.unsqueeze(1)

                x_plot_hat, t_plot_hat, _, _, _ = self.scale(
                    x=x_plot,
                    t=t_plot
                )

                xt_plot_hat = torch.cat(
                    [x_plot_hat, t_plot_hat],
                    dim=1
                )

                with torch.no_grad():
                    pred_plot_hat = pinn(xt_plot_hat)
                    p_pred = pred_plot_hat[:, 2].cpu().numpy() * self.p_scale

                p_ref = self.p_fd[:, np.asarray(times_batch) - 1].T.reshape(-1)

                error_sq_sum += np.sum((p_pred - p_ref) ** 2)
                ref_sq_sum += np.sum(p_ref ** 2)

                del x_plot, t_plot, x_plot_hat, t_plot_hat
                del xt_plot_hat, pred_plot_hat

            return np.sqrt(error_sq_sum / ref_sq_sum)

        l2_train = calculate_for_times(train_times)
        l2_val = calculate_for_times(val_times)

        print(f"L2 error for pressure (train): {l2_train:.6f}")
        print(f"L2 error for pressure (val): {l2_val:.6f}")

        return l2_train, l2_val
     
    def calculate_l2_error_pressure_time_range(self, pinn, t_start, t_end):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch_size = 30

        times = np.arange(t_start, t_end + 1)
        error_sq_sum = 0.0
        ref_sq_sum = 0.0

        for start in range(0, len(times), batch_size):
            times_batch = times[start:start + batch_size]

            x = torch.tensor(self.x_fd, dtype=torch.float32, device=device)
            t = torch.tensor([(t - 1) * self.params.dt for t in times_batch], dtype=torch.float32, device=device)

            x_plot = x.repeat(len(times_batch)).unsqueeze(1)
            t_plot = t.repeat_interleave(len(self.x_fd)).unsqueeze(1)

            x_plot_hat, t_plot_hat, _, _, _ = self.scale(x=x_plot, t=t_plot)
            xt_plot_hat = torch.cat([x_plot_hat, t_plot_hat], dim=1)

            with torch.no_grad():
                pred_plot_hat = pinn(xt_plot_hat)
                p_pred = pred_plot_hat[:, 2].cpu().numpy() * self.p_scale

            p_ref = self.p_fd[:, times_batch - 1].T.reshape(-1)

            error_sq_sum += np.sum((p_pred - p_ref) ** 2)
            ref_sq_sum += np.sum(p_ref ** 2)

            del x_plot, t_plot, x_plot_hat, t_plot_hat, xt_plot_hat, pred_plot_hat

        l2_error = np.sqrt(error_sq_sum / ref_sq_sum)

        print(f"Relative L2 error for pressure (time grids {t_start}-{t_end}): {l2_error:.6f}")

        return l2_error