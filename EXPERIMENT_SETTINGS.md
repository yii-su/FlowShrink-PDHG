# 实验设置
实验采用数据集分为合成数据（synthetic）和真实世界数据（real-world）

## 合成数据范围

测试4种不同求解方式：PDHG cold start，PDHG warm start，MPAX，Gurobi

mK是主导变量x的规模；X=K通常远小于mK，非主导变量。m为边数
| n|k|K|mK|
| --- | --- | --- | --- |
|100|10|50|$5\times 10^4$|
|100|10|100|$1\times 10^5$|
|200|10|100|$2\times 10^5$|
|200|10|200|$4\times 10^5$|
|300|10|150|$4.5\times 10^5$|
|300|10|300|$9\times 10^5$|
|500|20|250|$2.5\times 10^6$|
|500|20|500|$5\times 10^6$|
|1000|20|500|$1\times 10^7$|
|1000|20|1000|$2\times 10^7$|

## 运行方式

### conda环境选择
运行PDHG warm start；PDHG cold start；Gurobi之前，激活pdmcf环境。运行MPAX之前，需要激活jaxnew环境。这是兼容性妥协，pdmcf环境中安装jax，会找不到cuda device，因此新建一个环境运行，

```bash
conda activate pdmcf
```

```bash
conda activate jaxnew
```

### 求解器与device

对于PDHG warm start/cold start、MPAX，均使用cuda:0
Gurobi使用CPU运行
对于较大scale的case，Gurobi运行时间较长，需要在实验脚本中限制其求解时间上限3600s，超时无结果则停止本case的运行，且跳过本case后续round，因为它们也极有可能超时。

### 执行与记录（synthetic）
对于每个规模的合成数据，运行6轮，去掉第一轮warm up round（不记录），记录剩余5轮的运行结果。

**特别地，当warm up round出现超时，则直接跳过后续round，进入下一个case**
分别对3个seed（1，2，3）重复实验，for each seed，test all-scale cases，然后切换下一个seed。
把相同seed的数据放在一起，方便比较。

对于每个case每个round的记录，都要标明当前N k K seed，方便整理

PDHG warm start：运行PDHG/main.py，指定--warm-start true
需要记录：(根据实际log输出字段进行对应)
- init time（warm start本体运行总时间，FlowShrink/shortest_paths_gpu.py中的gpu_timer提供）
- loop time==PDHG total time（PDHG迭代至收敛的时间）
- loops（PDHG迭代数，从verbose获得）
- PDHG objective（目标函数值）

PDHG cold start：运行PDHG/main.py，指定--warm-start false，分别对3个种子求--seed=1/2/3
需要记录：(根据实际log输出字段进行对应)
- loop time==PDHG total time（PDHG迭代至收敛的时间）
- loops（PDHG迭代数，从verbose获得）
- PDHG objective（目标函数值）

MPAX：运行MPAX/main.py
需要记录：(根据实际log输出字段进行对应，MPAX objective与MPAX自身verbose数值不同，因为MPAX自身verbose目标函数计算省略了常数)
- Preconditioning time
- Iteration loop time
- MPAX objective

Gurobi：运行PDHG/gurobi_main.py，作为参考解衡量前述求解器的objective质量
需要记录：
- Gurobi recomputed objective


### 执行与记录（real-world）
同样运行6轮，去掉第一轮warm up round（不记录），记录剩余5轮的运行结果，需要记录的结果同synthetic
real-world数据不涉及seed

在实际运行求解脚本前，首先运行scripts目录下的convert_*.py，确保所有数据已被正确转换为能够读取的npz格式
对于real-world data，脚本运行需指定数据来源path：--data，详见各个脚本的docstring

## 结果输出
### 记录路径
results目录，文件格式txt

### 记录到什么文件
synthetic：求解器与seed拆分
例：PDHG_warm_start-seed=1.txt
MPAX-seed=2.txt
Gurobi-seed=3.txt

real-world：求解器与数据实例拆分：
例：PDHG_cold_start-siouxfalls.txt
MPAX-anaheim.txt
PDHG_warm_start-chicago_sketch.txt
