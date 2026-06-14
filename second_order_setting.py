from dataclasses import dataclass
from numpy import pi, tan

@dataclass
class test_1: 
    test_name: str = "test_1"
    lambda_r= 1e-10
    t_min_start_point = 4500 
    t_max_start_point = 5000 
    t_min_end_point = 9500 
    t_max_end_point = 10000
    phase_pro = 1

@dataclass
class test_2: 
    test_name: str = "test_2"
    lambda_r= 1e-10
    t_min_start_point = 4500 
    t_max_start_point = 4500 
    t_min_end_point = 4500 
    t_max_end_point = 6500
    phase_pro = 1

@dataclass
class test_3: 
    test_name: str = "test_3"
    lambda_r= 1e-14
    t_min_start_point = 4500 
    t_max_start_point = 4500 
    t_min_end_point = 4500 
    t_max_end_point = 6500
    phase_pro = 1

@dataclass
class test_4: 
    test_name: str = "test_4"
    lambda_r= 1e-14
    t_min_start_point = 5000 
    t_max_start_point = 5000 
    t_min_end_point = 5000 
    t_max_end_point = 10000
    phase_pro = 1

@dataclass
class test_5: 
    test_name: str = "test_5"
    lambda_r= 1e-10
    t_min_start_point = 4500 
    t_max_start_point = 4500 
    t_min_end_point = 4500 
    t_max_end_point = 6500
    phase_pro = 1

@dataclass
class test_6: 
    test_name: str = "test_6"
    steps = 100001
    lambda_r= 1e-10
    t_min_start_point = 4500 
    t_max_start_point = 5000 
    t_min_end_point = 4500
    t_max_end_point = 10000
    phase_pro = 1

@dataclass
class test_7: 
    test_name: str = "test_7"
    steps = 500001
    lambda_r= 1e-10
    t_min_start_point = 4500 
    t_max_start_point = 5000 
    t_min_end_point = 4500
    t_max_end_point = 10000
    phase_pro = 1