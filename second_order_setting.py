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
    steps = 100001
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

@dataclass
class test_8: 
    '''load supervised learning with lr=1e-4 and batch size=4096'''
    test_name: str = "test_8"
    steps = 100001
    lambda_r= 1e-10
    t_min_start_point = 5000 
    t_max_start_point = 5000 
    t_min_end_point = 5000
    t_max_end_point = 6000
    phase_pro = 1

@dataclass
class test_9: 
    '''load supervised learning with lr=1e-4 and batch size=4096'''
    test_name: str = "test_9"
    steps = 100001
    lambda_r= 1e-21
    t_min_start_point = 4500 
    t_max_start_point = 5000 
    t_min_end_point = 4500
    t_max_end_point = 6000
    phase_pro = 1

@dataclass
class test_10: 
    '''
    test for lambda_r
    load lr=1e-4 and batch size=4096, steps=1000000 (local)
    or lr=6e-5 and batch size=4096, steps=1000000 (snellius)
    new_lr = 1e-4
    '''
    test_name: str = "test_10"
    steps = 100001
    lambda_r= 1e-8
    t_min_start_point = 4500 
    t_max_start_point = 4500 
    t_min_end_point = 4500 
    t_max_end_point = 6500
    phase_pro = 1

class test_11: 
    '''
    test for lambda_r
    load lr=1e-4 and batch size=4096, steps=1000000 (local)
    or lr=6e-5 and batch size=4096, steps=1000000 (snellius)
    new_lr = 1e-3
    '''
    test_name: str = "test_11"
    steps = 100001
    lambda_r= 1e-8
    t_min_start_point = 4500 
    t_max_start_point = 4500 
    t_min_end_point = 4500 
    t_max_end_point = 6500
    phase_pro = 1

class test_12: 
    '''
    test for lambda_r
    load lr=1e-4 and batch size=4096, steps=1000000 (local)
    or lr=6e-5 and batch size=4096, steps=1000000 (snellius)
    new_lr = 
    '''
    test_name: str = "test_12"
    steps = 500001
    lambda_r= 1e-8
    t_min_start_point = 4500 
    t_max_start_point = 5620 
    t_min_end_point = 4500 
    t_max_end_point = 6500
    phase_pro = 1

class test_13: 
    '''
    using amsgrad for supervised learning
    test for different training steps
    '''
    test_name: str = "test_13"
    lambda_r= 1e-8
    t_min_start_point = 4500 
    t_max_start_point = 5000 
    t_min_end_point = 4500 
    t_max_end_point = 10000
    phase_pro = 1