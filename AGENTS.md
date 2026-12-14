# AGENTS.md

## 项目总览

- 本仓库包含研究静态与时变多商品网络流问题（static and time-varying MCNF）热启动（warm start）方法的代码与文档资产，将共同构成一篇硕士毕业论文的工作
- 热启动的核心目的：采用不依赖历史解的启发式方法，为PDHG迭代提供a good enough starting point，期望保持求解质量的前提下，减少求解的端到端用时，同时减少所需的迭代次数
- 热启动核心思想：MWU-like拥塞感知分批流量路由，通过APSP把demand切分为不同batch注入网络中，构建原始变量；利用节点势能等副产物初始化对偶变量

## 内容导航

### 时变与静态问题共用的目录
- experiments/：静态和时变问题的原始实验资产存放处，不同实验建立自己的子目录，可包含问题数据npz，实验log txt或csv，实验report等内容
- FlowShrink/：热启动的底层依赖GPU APSP算法，分块bellman-ford。静态与时变热启动的底层均依赖MWU-like拥塞惩罚算法，实际运行时将需求分批注入网络运行APSP算法，初始化原始变量和对偶变量
- scripts/：存放求解脚本，有py和sh文件。负责按需调用求解器本身并记录实验原始数据。多次运行时会添加delimiter区分不同round
- MPAX的迭代停止条件与相对残差定义.md：开源GPU求解器MPAX的收敛标准，据此对齐自实现PDHG求解器的行为，期望实现一致的收敛判定标准

### 时变问题：当前工作
- time_varying_data：来自原始数据集sndlib的数据，用于时变问题的problem npz构建，包含静态网络拓扑和动态发出的demand批次
- TV-MCNF-formulation.md：时变问题建模与PDHG形式
- TV-PDHG/时变MCNF热启动设计：时变问题热启动方法设计文档
- TV-PDHG/*实验计划.md：设计实验组合矩阵。具体指导如何从原始数据集构建problem npz，实验重复次数与数据采集方案
- 时变数据集的选择与问题构造方法.md：从sndlib原始数据集中构造TV-MCNF问题数据的总体方法
- TV-MPAX/：时变MPAX求解器，基于ra-PDHG，是GPU baseline之一，用于和自实现PDHG冷启动求解器对比，说明冷启动的性能不弱，热启动对它进行加速是“有意义的”
- TV-PDHG/：时变PDHG冷启动和热启动求解器，同样基于ra-PDHG，MOSEK参考解求解器。Gurobi由于学术许可证不可用已弃用，时变相关实验采用MOSEK的结果作为参考解，以normalized suboptimality衡量其他求解器的正确性与精度（求解质量）

### 静态问题：已完成工作
- data/：sndlib数据集中的静态网络拓扑结构
- static-MCNF/：静态问题相关设计文档、论文latex与图片资产
- MPAX/：静态MPAX求解器
- OSQP/：遗留的开源静态OSQP求解器，不支持float64求解，已弃用
- PDHG/：Gurobi参考解与自实现冷启动、热启动PDHG求解器

## 实验运行注意事项

- GPU使用需要提权运行，否则沙箱中不可见cuda:0
- MPAX求解器需要使用conda环境mpax_env
- 其他求解器需要使用conda环境pdpd
