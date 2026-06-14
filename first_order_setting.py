from dataclasses import dataclass

@dataclass
class test_1: 
    test_name: str = "test_1"
    steps = 50001
    lambda_r1= 1e-17
    lambda_r2= 1e-16
    lambda_r3= 1e-13
    t_min_start_point = 4500 
    t_max_start_point = 5000 
    t_min_end_point = 4500 
    t_max_end_point = 6500
    phase_pro = 1

class test_2: 
    test_name: str = "test_2"
    steps = 50001
    lambda_r1= 1e-16
    lambda_r2= 1e-15
    lambda_r3= 1e-12
    t_min_start_point = 0 
    t_max_start_point = 5000 
    t_min_end_point = 0 
    t_max_end_point = 6500
    phase_pro = 1

class test_3: 
    test_name: str = "test_3"
    steps = 100001
    lambda_r1= 1e-16
    lambda_r2= 1e-15
    lambda_r3= 1e-12
    t_min_start_point = 0 
    t_max_start_point = 5000 
    t_min_end_point = 0 
    t_max_end_point = 10000
    phase_pro = 1

class test_4: 
    test_name: str = "test_4"
    steps = 50001
    lambda_r1= 1e-16
    lambda_r2= 1e-15
    lambda_r3= 1e-12
    t_min_start_point = 5000 
    t_max_start_point = 5000 
    t_min_end_point = 5000 
    t_max_end_point = 6000
    phase_pro = 1

class test_5: 
    test_name: str = "test_5"
    steps = 100001
    lambda_r1= 1e-15
    lambda_r2= 1e-14
    lambda_r3= 1e-11
    t_min_start_point = 0 
    t_max_start_point = 5000 
    t_min_end_point = 0 
    t_max_end_point = 10000
    phase_pro = 1

class test_6: 
    test_name: str = "test_6"
    steps = 50001
    lambda_r1= 1e-15
    lambda_r2= 1e-14
    lambda_r3= 1e-11
    t_min_start_point = 5000 
    t_max_start_point = 5000 
    t_min_end_point = 5000 
    t_max_end_point = 6000
    phase_pro = 1