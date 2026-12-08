原始运行log，设置abs tol=1e-2，rel tol=1e-4
```txt
(mpax_env) qidong@BF-202406301950:~/flowshrink/FlowShrink-PDHG$ python TV-MPAX/main.py --problem '/home/qidong/flowshrink/FlowShrink-PDHG/experiments/abilene_6h/instances/20040301-0000/capacity_p0.1_a0.1-seed=1.npz' --verbose
JAX backend=gpu devices=[CudaDevice(id=0)]
Problem=/home/qidong/flowshrink/FlowShrink-PDHG/experiments/abilene_6h/instances/20040301-0000/capacity_p0.1_a0.1-seed=1.npz protocol=abilene_6h_tv_mcnf_v1 N=12 M=30 Q=9490 H=76 seed=1
MPAX QP: variables=1,489,930 x=1,423,500 X=9,490 y=56,940 balance_rows=683,280 capacity_rows=2,280 nnz=4,336,930
Problem after rescaling (Ruiz iterations = 10, l2_norm_rescaling = False):
There are 1489930 variables, 685560 constraints (including 683280 equalities) and 4336930 nonzero coefficients.
Absolute value of nonzero constraint matrix elements:
largest=0.707107, smallest=0.000000, avg=0.193315
Constraint matrix, infinity norm:
max_col=0.707107, min_col=0.003203, max_row=0.707107, min_row=0.022473
Absolute value of objective matrix elements:  largest=0.994868, smallest=0.000000, avg=0.847482
Absolute value of objective vector elements:
largest=33.462773, smallest=0.000000, avg=0.617057
Absolute value of rhs vector elements:
largest=5.999232, smallest=0.000000, avg=0.003613
Gap between upper and lower bounds:

# finite= 9490 of 1489930, largest= nan, smallest= nan, avg= 8.747139

Preconditioning Time (seconds): 3.44e+00
runtime | residuals                 | solution information      | relative residuals      |
#iter   | pr_norm  du_norm  gap     | pr_obj   pr_norm  du_norm | rel_pr  rel_du  rel_gap |
10 | 4.3e+00  9.8e+00  1.6e+05 | -3.2e+05  6.9e+00  1.9e+01 | 2.5e-02 4.5e-02 3.3e-01 |
74 | 5.4e+00  3.0e+00  1.6e+04 | -4.1e+05  1.7e+01  1.6e+01 | 3.1e-02 1.4e-02 3.8e-02 |
138 | 1.6e+00  1.7e+00  1.4e+03 | -4.1e+05  1.7e+01  1.5e+01 | 9.0e-03 8.0e-03 3.4e-03 |
202 | 1.3e+00  1.1e+00  8.2e+02 | -4.1e+05  1.7e+01  1.5e+01 | 7.7e-03 5.1e-03 2.0e-03 |
266 | 7.7e-01  8.9e-01  1.3e+03 | -4.1e+05  1.8e+01  1.5e+01 | 4.4e-03 4.1e-03 3.3e-03 |
330 | 7.6e-01  4.6e-01  3.9e+02 | -4.1e+05  1.8e+01  1.5e+01 | 4.4e-03 2.1e-03 9.6e-04 |
394 | 5.2e-01  3.5e-01  1.3e+02 | -4.1e+05  1.9e+01  1.5e+01 | 3.0e-03 1.6e-03 3.2e-04 |
458 | 4.4e-01  3.1e-01  2.3e+02 | -4.1e+05  1.9e+01  1.5e+01 | 2.5e-03 1.4e-03 5.7e-04 |
522 | 5.6e-01  2.7e-01  4.1e+02 | -4.1e+05  1.9e+01  1.5e+01 | 3.2e-03 1.2e-03 1.0e-03 |
586 | 5.7e-01  2.2e-01  2.0e+02 | -4.1e+05  1.9e+01  1.5e+01 | 3.3e-03 1.0e-03 4.9e-04 |
650 | 4.3e-01  1.7e-01  1.2e+02 | -4.1e+05  1.9e+01  1.5e+01 | 2.5e-03 7.8e-04 2.9e-04 |
714 | 3.8e-01  1.4e-01  4.7e+01 | -4.1e+05  2.0e+01  1.5e+01 | 2.2e-03 6.3e-04 1.1e-04 |
778 | 3.2e-01  1.2e-01  1.8e+02 | -4.1e+05  2.0e+01  1.5e+01 | 1.8e-03 5.5e-04 4.3e-04 |
842 | 6.6e-01  1.3e-01  3.2e+02 | -4.1e+05  2.0e+01  1.5e+01 | 3.8e-03 6.0e-04 7.9e-04 |
906 | 4.6e-01  9.3e-02  1.1e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.6e-03 4.3e-04 2.7e-05 |
970 | 3.6e-01  8.4e-02  3.0e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.1e-03 3.9e-04 7.3e-05 |
1034 | 3.4e-01  7.0e-02  2.7e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.0e-03 3.2e-04 6.6e-05 |
1098 | 3.1e-01  6.8e-02  2.7e+01 | -4.1e+05  1.9e+01  1.5e+01 | 1.8e-03 3.1e-04 6.6e-05 |
1162 | 2.6e-01  6.7e-02  8.3e+01 | -4.1e+05  1.9e+01  1.5e+01 | 1.5e-03 3.1e-04 2.0e-04 |
1226 | 2.1e-01  6.7e-02  9.7e+01 | -4.1e+05  1.9e+01  1.5e+01 | 1.2e-03 3.1e-04 2.4e-04 |
1290 | 3.9e-01  6.3e-02  5.9e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.2e-03 2.9e-04 1.4e-04 |
1354 | 2.8e-01  6.3e-02  2.4e+01 | -4.1e+05  1.9e+01  1.5e+01 | 1.6e-03 2.9e-04 5.9e-05 |
1418 | 2.2e-01  6.4e-02  1.1e+01 | -4.1e+05  1.9e+01  1.5e+01 | 1.3e-03 2.9e-04 2.6e-05 |
1482 | 1.9e-01  6.3e-02  2.6e+01 | -4.1e+05  1.9e+01  1.5e+01 | 1.1e-03 2.9e-04 6.3e-05 |
1546 | 1.6e-01  5.9e-02  2.6e+01 | -4.1e+05  1.9e+01  1.5e+01 | 9.3e-04 2.7e-04 6.2e-05 |
1610 | 1.3e-01  5.6e-02  2.7e+01 | -4.1e+05  1.9e+01  1.5e+01 | 7.4e-04 2.5e-04 6.5e-05 |
1674 | 1.3e-01  5.3e-02  3.1e+01 | -4.1e+05  1.9e+01  1.5e+01 | 7.3e-04 2.4e-04 7.4e-05 |
1738 | 1.2e-01  5.1e-02  3.6e+01 | -4.1e+05  1.9e+01  1.5e+01 | 7.0e-04 2.3e-04 8.8e-05 |
1802 | 1.1e-01  4.9e-02  3.8e+01 | -4.1e+05  1.9e+01  1.5e+01 | 6.4e-04 2.3e-04 9.3e-05 |
1866 | 1.0e-01  4.7e-02  3.7e+01 | -4.1e+05  1.9e+01  1.5e+01 | 5.9e-04 2.2e-04 8.9e-05 |
1930 | 9.4e-02  4.6e-02  3.3e+01 | -4.1e+05  1.9e+01  1.5e+01 | 5.4e-04 2.1e-04 8.2e-05 |
1994 | 1.9e-01  3.3e-02  5.6e+00 | -4.1e+05  1.9e+01  1.5e+01 | 1.1e-03 1.5e-04 1.4e-05 |
2058 | 1.3e-01  2.7e-02  7.9e+00 | -4.1e+05  1.9e+01  1.5e+01 | 7.6e-04 1.3e-04 1.9e-05 |
2122 | 1.1e-01  2.4e-02  1.2e+01 | -4.1e+05  1.9e+01  1.5e+01 | 6.3e-04 1.1e-04 3.0e-05 |
2186 | 9.3e-02  2.0e-02  2.1e+01 | -4.1e+05  1.9e+01  1.5e+01 | 5.3e-04 9.3e-05 5.2e-05 |
2250 | 7.9e-02  1.8e-02  3.4e+01 | -4.1e+05  1.9e+01  1.5e+01 | 4.6e-04 8.4e-05 8.2e-05 |
2314 | 7.4e-02  1.6e-02  3.8e+01 | -4.1e+05  1.9e+01  1.5e+01 | 4.3e-04 7.2e-05 9.3e-05 |
2378 | 7.0e-02  1.4e-02  3.5e+01 | -4.1e+05  1.9e+01  1.5e+01 | 4.0e-04 6.3e-05 8.5e-05 |
2442 | 6.6e-02  1.2e-02  3.1e+01 | -4.1e+05  1.9e+01  1.5e+01 | 3.8e-04 5.6e-05 7.5e-05 |
2506 | 6.1e-02  1.1e-02  2.9e+01 | -4.1e+05  1.9e+01  1.5e+01 | 3.5e-04 4.9e-05 7.1e-05 |
2570 | 5.6e-02  9.4e-03  2.8e+01 | -4.1e+05  1.9e+01  1.5e+01 | 3.2e-04 4.3e-05 6.9e-05 |
2634 | 5.0e-02  8.2e-03  2.8e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.9e-04 3.8e-05 6.8e-05 |
2698 | 4.6e-02  7.2e-03  2.6e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.6e-04 3.3e-05 6.4e-05 |
2762 | 4.2e-02  6.3e-03  2.5e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.4e-04 2.9e-05 6.0e-05 |
2826 | 3.9e-02  5.5e-03  2.4e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.3e-04 2.5e-05 5.8e-05 |
2890 | 3.7e-02  5.1e-03  2.4e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.1e-04 2.3e-05 5.8e-05 |
2954 | 3.5e-02  4.9e-03  2.4e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.0e-04 2.2e-05 5.8e-05 |
3018 | 3.4e-02  4.8e-03  2.3e+01 | -4.1e+05  1.9e+01  1.5e+01 | 2.0e-04 2.2e-05 5.7e-05 |
3082 | 4.9e-02  1.8e-02  7.8e+00 | -4.1e+05  1.9e+01  1.5e+01 | 2.8e-04 8.4e-05 1.9e-05 |
3146 | 4.0e-02  6.2e-03  4.0e+00 | -4.1e+05  1.9e+01  1.5e+01 | 2.3e-04 2.9e-05 9.8e-06 |
3210 | 4.0e-02  4.1e-03  1.6e+00 | -4.1e+05  1.9e+01  1.5e+01 | 2.3e-04 1.9e-05 3.9e-06 |
3274 | 4.0e-02  3.9e-03  1.0e-01 | -4.1e+05  1.9e+01  1.5e+01 | 2.3e-04 1.8e-05 2.5e-07 |
3338 | 3.9e-02  3.4e-03  5.2e-01 | -4.1e+05  1.9e+01  1.5e+01 | 2.2e-04 1.6e-05 1.3e-06 |
3402 | 3.6e-02  4.1e-03  8.9e-01 | -4.1e+05  1.9e+01  1.5e+01 | 2.0e-04 1.9e-05 2.2e-06 |
3466 | 3.2e-02  4.6e-03  9.5e-01 | -4.1e+05  1.9e+01  1.5e+01 | 1.8e-04 2.1e-05 2.3e-06 |
3530 | 2.9e-02  4.9e-03  6.5e-01 | -4.1e+05  1.9e+01  1.5e+01 | 1.7e-04 2.3e-05 1.6e-06 |
3594 | 2.6e-02  5.2e-03  6.6e-02 | -4.1e+05  1.9e+01  1.5e+01 | 1.5e-04 2.4e-05 1.6e-07 |
3658 | 2.5e-02  5.3e-03  7.8e-01 | -4.1e+05  1.9e+01  1.5e+01 | 1.4e-04 2.4e-05 1.9e-06 |
3722 | 2.4e-02  5.3e-03  1.6e+00 | -4.1e+05  1.9e+01  1.5e+01 | 1.4e-04 2.4e-05 4.0e-06 |
3786 | 2.2e-02  5.2e-03  1.4e+00 | -4.1e+05  1.9e+01  1.5e+01 | 1.3e-04 2.4e-05 3.4e-06 |
3850 | 2.1e-02  4.9e-03  9.7e-01 | -4.1e+05  1.9e+01  1.5e+01 | 1.2e-04 2.2e-05 2.4e-06 |
3914 | 2.0e-02  4.5e-03  4.2e-01 | -4.1e+05  1.9e+01  1.5e+01 | 1.1e-04 2.1e-05 1.0e-06 |
3978 | 1.9e-02  4.1e-03  1.5e-01 | -4.1e+05  1.9e+01  1.5e+01 | 1.1e-04 1.9e-05 3.8e-07 |
4042 | 1.9e-02  3.7e-03  2.6e-02 | -4.1e+05  1.9e+01  1.5e+01 | 1.1e-04 1.7e-05 6.4e-08 |
4106 | 1.8e-02  3.3e-03  7.6e-02 | -4.1e+05  1.9e+01  1.5e+01 | 1.0e-04 1.5e-05 1.9e-07 |
4170 | 1.7e-02  2.9e-03  4.2e-01 | -4.1e+05  1.9e+01  1.5e+01 | 9.8e-05 1.3e-05 1.0e-06 |
primal norms: L1=    168905.5251, L2=    1310.514405, Linf=    45.01392708
dual norms:   L1=    734452.4488, L2=    2201.789431, Linf=    41.68119985
Terminated after 4234 iterations. Termination Status: 2

- Primal objective: -4.1042427884e+05
- Dual objective: -4.1042469930e+05
- Corrected dual objective: -inf
- Abs gap: 4.20457e-01
- Rel gap: 1.02419e-06
- Abs Primal residual: 1.70657e-02
- Abs Dual residual: 2.94309e-03
- Rel primal residual: 9.80807e-05
- Rel dual residual: 1.34966e-05
  Timing Information:
- Preconditioning: 3.4410 seconds
- Iteration loop: 5.1121 seconds
- Feasibility polishing: 0.0000 seconds
  (Using 'jax.jit(optimize)' directly may lead to inaccurate timing due to JAX's tracing and compilation process.)
  MPAX status=OPTIMAL iterations=4233 solver_time_s=11.484894 primal_residual=1.707e-02 dual_residual=2.943e-03
  objective=43619.4939442 delivered=18106.717/19097.375 delivery_rate=0.948126
  Feasibility: balance_max=2.545e-03 capacity_violation_max=1.632e-02 delivery_identity_max=3.226e-02 bounds_violation_max=0.000e+00
  Correctness check: FAIL (tolerance=0.01)
  end_to_end_time_s=16.998290
```

不是“primal 和 dual 绝对残差任意一个低于 EPS_ABS 就停止”。MPAX 对 OPTIMAL 的判断要求 相对 primal residual、相对 dual residual 和相对 optimality gap 都低于 eps_rel，是三者同时满足。判断逻辑见 MPAX 的 termination.py。

eps_abs 不是单独的绝对残差上限。MPAX 用 eps_abs 和 eps_rel 一起归一化残差，等价于对两种残差分别应用近似如下的混合阈值：

primal residual <= eps_abs + eps_rel * primal参考范数
dual residual   <= eps_abs + eps_rel * dual参考范数

这是 MPAX 文档描述的相对残差定义：iteration_stats_utils.py。

你这次运行使用默认值 eps_abs=1e-2、eps_rel=1e-4。终止时：

- rel_pr = 9.80807e-5
- rel_du = 1.34966e-5
- rel_gap = 1.02419e-6

三者都低于 1e-4，所以 MPAX 报告 OPTIMAL。虽然此时 primal 绝对残差是 1.70657e-2，高于 eps_abs=1e-2，但混合阈值中的相对项允许它继续高于 eps_abs。

如果目标是让两个绝对残差都接近或低于 1e-2，可以保留 --eps-abs 1e-2，显著降低 --eps-rel，例如先试：

python TV-MPAX/main.py --problem '...npz' --eps-abs 1e-2 --eps-rel 1e-8 --verbose

但这会同时收紧 primal、dual 和相对 gap 的条件，可能需要更多迭代。MPAX 的内置参数没有独立的“只要求两个绝对残差都小于指定值”的开关；若要精确执行这个停止规则，需要改造它的终止判断，并明确是否还要求 gap 达标。