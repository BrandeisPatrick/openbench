"""Derived changes in accuracy, in units of 0.01 point for seven tests or
0.001 point for the remaining domain vectors. No benchmark or response text.

SEVEN and ADDITIONAL use Yu Li et al., Tables 12, 4 and 8, respectively.
https://arxiv.org/abs/2507.17512v1 . Benchmark order is MATH500, CountDown,
AIME24, HumanEval, MBPP, KK and Zebra. Use Table 12 where duplicated.

BROAD includes the following differences over the reported initial students.
* Hua et al. https://arxiv.org/abs/2612.32062v1 Tables 4 to 6. Math, code,
  science, instructions, tool and general. The rl and opd rows are routed
  benchmarks, used only as references and never counted as single models.
* Ma et al. https://arxiv.org/abs/2606.30406v1 Table 2. Math, instructions, SWE.
  The rl row is routed. For Wu (Table 1), Sun (Table 1) and Wang (Tables 3
  and 4) see published.py for sources, order, and rounding details.
"""

SEVEN = {
    "M": [1560, 5272, 667, -366, -280, 856, 1815],
    "P": [1120, 976, 0, 858, -80, 7143, 3439],
    "C": [-560, -101, -333, 1037, 260, -401, 3097],
    "MP": [1640, 6530, 0, -4512, 0, 5071, 3072],
    "CP": [420, 2120, 333, 1403, 80, 5714, 3503],
    "MC": [1320, 6102, 0, 1220, 300, 614, 2640],
    "MCP": [1720, 5128, 1333, 854, 380, 5028, 3104],
}

ADDITIONAL = {
    "base_dsr": [1960, -101, 333, 1188, -2560, 885, 2119],
    "base_countdown": [1080, 7556, 333, -4634, -2940, 354, 2084],
    "base_math": [1560, 5272, 667, -366, -280, 857, 1815],
    "instruct_dsr": [360, 1098, -333, -488, -920, 1486, -184],
    "instruct_countdown": [340, 4254, 667, -305, -160, 1415, -214],
    "instruct_math": [560, 4044, 0, -244, -840, 1672, -686],
    "base_kk": [1200, 1831, 1000, -975, -1300, 7643, 3042],
    "base_lpb": [1260, 635, 0, 428, -320, -126, 3433],
    "base_puzzle": [1120, 976, 0, 858, -80, 7143, 3439],
    "instruct_kk": [420, 960, 1000, -854, 0, 8900, -1359],
    "instruct_lpb": [40, -2188, 0, -1223, 100, 386, 470],
    "instruct_puzzle": [340, 595, 1000, -244, -80, 7315, 512],
}

BROAD = {
    "hua4_rl": [32700, 9400, 6300, 8500, 6000, 4000],
    "hua4_opd": [33100, 9400, 6100, 8300, 5800, 3800],
    "hua4_mix": [25100, 6600, 3200, 3800, 3000, 2000],
    "hua4_mopd": [32200, 9700, 3800, 3400, 2500, 2000],
    "hua4_expo": [32600, 11100, 3000, 3000, 2000, 1600],
    "hua4_exopd": [34100, 11100, 4100, 5000, 3400, 2500],
    "hua4_smopd": [30100, 8900, 4600, 6000, 4000, 3000],
    "hua4_open": [33000, 9700, 5900, 7900, 5500, 3600],
    "hua4_gated": [36600, 13100, 7300, 9500, 7000, 5000],
    "hua8_rl": [30100, 10800, 7700, 8300, 6400, 4200],
    "hua8_opd": [30300, 10900, 7500, 7900, 6200, 3900],
    "hua8_mix": [22600, 7800, 4200, 4300, 3500, 2300],
    "hua8_mopd": [27100, 10300, 4800, 3700, 3100, 2400],
    "hua8_expo": [27700, 11300, 3900, 3300, 2700, 1900],
    "hua8_exopd": [31000, 12400, 5400, 5100, 4200, 2900],
    "hua8_smopd": [28300, 10600, 6200, 6200, 5000, 3400],
    "hua8_open": [30000, 10800, 7300, 7500, 5900, 3800],
    "hua8_gated": [33600, 14300, 9200, 9800, 8400, 5700],
    "hua30_rl": [32400, 10000, 7700, 10100, 7100, 3900],
    "hua30_opd": [32600, 10200, 7400, 9800, 6800, 3700],
    "hua30_mix": [25300, 7500, 4600, 5900, 4300, 2400],
    "hua30_mopd": [28500, 9200, 5100, 5100, 3700, 2300],
    "hua30_expo": [29200, 10200, 4200, 4500, 3300, 2000],
    "hua30_exopd": [33000, 11200, 5700, 6900, 5000, 2800],
    "hua30_smopd": [30500, 9800, 6300, 7900, 5700, 3200],
    "hua30_open": [32200, 10100, 7200, 9400, 6500, 3600],
    "hua30_gated": [35400, 13500, 9700, 12600, 9100, 5400],
    "ma_rl": [9270, 23520, 15400],
    "ma_mix": [8280, 21360, 13000],
    "ma_cascade": [5260, 23025, 12000],
    "ma_offline": [7550, 23720, 10000],
    "ma_mean": [3745, 7835, 3800],
    "ma_arithmetic": [6720, 23590, 13000],
    "ma_mopd": [8435, 22435, 14600],
    "wu4_merge_full": [7150, 5050, 7600, 6200, 7900],
    "wu4_merge_lora": [5850, 4050, 8400, 4700, 4700],
    "wu4_mix": [4900, 4750, 5800, 3900, 7400],
    "wu4_mopd": [3250, 4050, 11200, 5100, 8500],
    "wu8_merge_full": [25550, 6700, 7700, 8400, 4900],
    "wu8_merge_lora": [21950, 6050, 8250, 8000, 5200],
    "wu8_mix": [29650, 6450, 6300, 8500, 7000],
    "wu8_mopd": [22250, 6300, 11150, 6200, 3600],
    "wang_mean": [12295, 4355, 3870, 7450, 3120],
    "wang_sce": [24115, 5330, 14585, 13890, 11140],
    "wang_ties": [24275, 5315, 14725, 14900, 11680],
    "wang_ties_dare": [24195, 5250, 14570, 14390, 11000],
    "wang_arithmetic": [24870, 1310, 18400, 11360, 9200],
    "wang_arithmetic_dare": [24965, 3365, 19195, 12880, 8710],
    "wang_opd": [23855, 7125, 17580, 12500, 11320],
    "wang_offline": [24870, 6600, 16025, 6560, 10070],
    "wang_mix": [23625, 5930, 18415, 10940, 10690],
    "sun_mean": [2270, 870, 2200],
    "sun_single_routed": [5560, 4510, 5830],
    "sun_single_uniform": [3120, 2700, 3380],
    "sun_single_random": [3200, 2340, 2960],
    "sun_single_trust": [4890, 4700, 5900],
    "sun_multi_uniform": [3180, 2900, 2220],
    "sun_multi_random": [3220, 2980, 3030],
    "sun_multi_trust": [5900, 4720, 5960],
}
