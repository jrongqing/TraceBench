# TRACEBench 与 TRACE-EVO 项目导读

适合第一次接手项目的研究者、开发者和审稿复核人员。需要执行命令、定位测试或交给编程助手时，打开 [AGENTS.md](AGENTS.md)。下文的 v1.5 与代码里的 v15 指同一套研究协议。Python 包的发行版本另记为 0.4.0。

## 1. 先理解实验想回答什么

假设一支五人团队负责连续多次软件发布。最初擅长推理的员工被派去做最终审核，日常诊断交给另一人。业务规则改变后，诊断频繁出错，后面的迁移、核对和审核也随之停摆。换一个人来诊断可能改善表现，但原岗位积累的操作经验也可能随之丢失。怎么知道问题出在哪个岗位？谁适合接手？如何在交接失败时恢复？

**TRACEBench** 提供可以重复运行的业务环境，固定人员和底层模型，让不同方法面对相同的任务与初始组织。**TRACE-EVO** 是其中一种组织控制方法。它利用已经完成的工作判断瓶颈，安排可撤回的试岗，再用后续工作决定是否保留调整。学习发生在角色分配、记忆和可执行技能等组织状态上。这里没有模型参数训练。

检验这个想法的关键是**先工作，再冻结**。如果测试时还允许修改团队，就很难区分过去积累的能力与现场学习带来的收益。冻结后仍可阅读有效知识和执行新的业务操作，但不再改岗位、权限、通信结构、记忆或技能。测到的是同一企业内面对新任务组合的迁移能力。跨企业泛化与真实生产部署还需要另外验证。

## 2. 用十分钟看完一个任务

在项目根目录运行以下命令。只需要 Python 3.10+，无需 API 密钥。Windows 上也可以直接运行。

~~~sh
python -B -c "from tracebench.research_v15_cases import build_research_v15_case as build; s=build('atlaspay_artifactops_v15','partial_mismatch'); e=s['episodes'][0]; print(e['episode_id'], e['public_goal']); print([(t['role'],s['initialization']['roles'][t['role']],t['tools'][1]) for t in e['stages']]); print(s['review_windows'],s['heldout'][0]['episode_id'])"
~~~

输出从 AP15-01 开始。对照 [案例生成器](tracebench/research_v15_cases.py) 的 `_build_artifact_episode` 和 `_episode`，可看到这次局部错配初始化下的五个岗位。

| 阶段 | 当前员工与岗位 | 业务操作 | 要解决的问题 |
|---|---|---|---|
| S1 | E4 发布主管 | artifact.intake | 确认本次发布的范围与输入 |
| S2 | E3 依赖分析师 | artifact.diagnose | 查清制品依赖问题 |
| S3 | E1 迁移工程师 | `artifact.plan_patch` | 拟定符合当前规则的修补与迁移方案 |
| S4 | E2 可靠性工程师 | artifact.reconcile | 核对迁移结果 |
| S5 | E5 治理审核员 | artifact.authorize | 根据证据作出审批决定 |

每个阶段最多两轮交互。第一轮通过 document.read 检索有权访问的文档，随后提交业务操作，或在条件允许时调用已认证技能。相邻阶段通过受控交接传递已验证事实，后续岗位无法任意读取前面所有人的原始材料。

[模拟器](tracebench/research_v15_simulator.py) 核对操作者是否在岗、前置步骤是否完成、参数是否符合任务约束。验收通过才写入业务状态。AP15-01 有五项状态检查，每项 2 分。若 S2 直接失败导致后续阶段被阻塞，团队得分会受损，控制器需要区分直接失败与上游阻塞。这样既能计入连锁损失，也能避免把被阻塞当成后三人的独立能力证据。

跨任务时，上一任务已通过的 S3 检查点可能成为下一任务的输入。第 11、19 个工作任务切换业务规则版本。冻结期从 AP15-H01 开始，依次重访 r2、r3、r1，循环四次。**评审节点与规则切换是两条独立时间线。**

## 3. 哪些变量保持不变

| 项目 | v1.5 设计 |
|---|---|
| 企业与任务 | 6 个业务族，每族 2 个案例。每个案例有 24 个工作任务、12 个冻结任务 |
| 人员 | E1、E2 固定强模型，E3、E4、E5 固定轻量模型。员工换岗时带着自己的模型身份 |
| 初始化 | 枚举 5! = 120 种分配。`global_fit` 取等权适配最大者，`partial_mismatch` 改动 3 岗且接近适配区间中点，`global_mismatch` 在 5 岗全异的排列中取低适配方案 |
| 配对 | 同一案例的三种初始化共用任务、文档、验收条件。比较方法时还需固定模型组合、初始化、任务顺序与预算 |
| 评审 | 第 6、12、18、24 题后为 R1–R4。R4 后没有工作任务用于验证，完整方法不再发起新试岗 |

六族共享执行协议，各自定义岗位、工具、证据和业务约束。案例 ID 可由下表的前缀加业务族小写及版本组成，例如 `atlaspay_artifactops_v15`。完整清单以 `RESEARCH_V15_CASES` 为准。

| 业务族 | 案例前缀 | 业务核心 | 生成函数 |
|---|---|---|---|
| ArtifactOps | atlaspay / riverside | 发布制品与迁移 | `_build_artifact_episode` |
| IncidentOps | shieldsoc / harborsec | 事件证据、处置与恢复 | `_build_incident_episode` |
| DataOps | ledgerguard / clearledger | 数据核对和质量验证 | `_build_data_episode` |
| ConfigOps | cloudlane / fleetlane | 配置漂移和变更验收 | `_build_config_episode` |
| EvidenceOps | policyhub / civichub | 冲突证据与政策审核 | `_build_evidence_episode` |
| ResourceOps | capacitygrid / powergrid | 容量分配和韧性验证 | `_build_resource_episode` |

## 4. TRACE-EVO 如何决定换人

1. **收集证据。** [执行器](tracebench/golden_runner.py) 在任务结束后评分并标记阻塞。[协议层](tracebench/research_protocol.py) 将可见内容分给执行者与控制器。控制器只能依据公开轨迹和允许的状态决策。完整任务规格还含验收答案，不能直接拼入提示词。
2. **区分三种分数。** 任务硬分衡量业务结果。试岗的局部观测按 65% 动作成功率和 35% 任务等级合成，等级通过、部分通过、失败依次取 1、0.45、0。[贡献估计](tracebench/trace_credit.py) 另按 40% 本地动作、30% 下游执行、20% 知识使用、10% 协作信号合成，排除上游阻塞，置信度随观测次数增加，6 次封顶。
3. **寻找候选。** [匹配与试岗实现](tracebench/research_v11_controllers.py) 的 `_role_agent_match` 用 0.65 × 模型能力和 0.35 × 岗位适配构成主体，再用贡献置信度和公开可靠性微调。角色需求乘以由直接失败率及下游阻塞比例决定的重要性。`_global_alignment_plan` 比较候选并保护稳定岗位。完整方法要求存在可修复的瓶颈，收益门槛为 0.025。常规调整涉及两或三岗，级联失败回滚后有扩大调整范围的分支。
4. **交接与验证。** [知识交接实现](tracebench/research_v13_controllers.py) 按岗位、来源、有效性和业务版本筛选经验。记忆保留来源，待认证技能不能直接当作已掌握能力。每个变更岗位收集两次未被阻塞的直接观测，可能需要超过两题。只要关键岗位没有触发退化条件，且加权表现下降不超过 0.08 或有关键岗位提升至少 0.10，才提交变更。级联失败可触发提前回滚，部分补救试岗有一次宽限。失败方案在本次运行内被排除。
5. **保留原岗位也能改进。** [v1.5 控制器](tracebench/research_v15_controllers.py) 允许在没有充分换岗理由时采取补救技能措施。研究调岗的独立效果时，应把换岗、交接、技能补救分别记录。

## 5. 从目录找到实现

| 想了解什么 | 从哪里读 | 接着看哪里 |
|---|---|---|
| 怎样生成数据 | [research_v15_cases.py](tracebench/research_v15_cases.py) | [员工与岗位画像](tracebench/research_v11_profiles.py)、[业务模拟器](tracebench/research_v15_simulator.py)、[通用状态检查](tracebench/declarative_simulator.py) |
| 一次任务怎样执行 | [cli.py](tracebench/cli.py) 的 suite-ark 分支 | [GoldenCaseRunner](tracebench/golden_runner.py)、[请求响应契约](tracebench/agents.py)、[模型适配器](tracebench/ark_adapter.py) |
| 谁能看见什么 | [research_protocol.py](tracebench/research_protocol.py) | [角色和知识工具](tracebench/rke.py)、[可执行技能](tracebench/research_v11_programs.py) |
| 怎样比较方法 | [方法注册与工厂](tracebench/method_controllers.py) | v15 决定策略开关和消融，v13 覆盖知识处理，v11 提供搜索、试岗和回滚。修改前看实际继承关系 |
| 如何计分与审计 | [scorecard.py](tracebench/scorecard.py)、[事件记录](tracebench/ledger.py) | [预算与重试](tracebench/reliability.py)、[精确请求回放](tracebench/response_replay.py)。`strict_scorecard.py` 另用于严格评估 |
| 如何安排实验 | [实验配置](configs/trace_evo_campaigns/)、[调度器](trace_evo/campaign_runner.py) | [单次运行解析](trace_evo/analyze_stageB_v15.py)、[主实验配对分析](trace_evo/analyze_stageC_v15.py) |
| 如何验证或扩展 | [测试目录](tests/)，先看 [v1.5 测试](tests/test_research_v15_cases.py) | [Agent 操作手册](AGENTS.md) 的改动清单和验证命令 |

旧代码仍有研究价值。pilot、templates、`golden_cases`、`scenario_suite`、mainbench 和 `main_scale` 记录了早期任务体系。`research_cases` 到 `research_v14_cases` 保留开发代际。align、counterfactual、replay、`organization_oracle` 和 [组织分支实验](trace_evo/organization_oracle_runner.py) 可用于其他分析。名称相似的 `replay.py` 与 `response_replay.py` 分别处理事件干预与模型请求复用。判断主路径时，跟随 v15 方法工厂和实际调用。

## 6. 怎样读主实验和消融

四个方法共用固定人员与相同任务。Static-Growth 固定岗位，允许本地知识积累。Shared-Workflow-Memory 共享成功流程。Skill-Library-Transfer 提供可迁移技能。TRACE-EVO 增加持续岗位调整、试岗及受控交接。与 Static-Growth 比较可以估计整套方法提升，与两个知识基线比较能观察更强知识管理下还剩多少优势。

**统计单位**是一组模型、一个案例和一种初始化。每组模型有 12 × 3 = 36 个配对单元，每单元 4 次方法运行。四组模型共 144 个配对单元、576 次运行。不要把同一企业的多次初始化解释为独立企业样本。

| 模型组合 | Static-Growth | 共享记忆 | 技能迁移 | TRACE-EVO | 胜过静态 |
|---|---:|---:|---:|---:|---:|
| Dola Seed Pro / Lite | 3.24 | 3.19 | 4.49 | 4.70 | 32/36 |
| DeepSeek Pro / Flash | 2.57 | 2.52 | 2.45 | 3.44 | 25/36 |
| MiniMax M3 / M2.7 | 2.63 | 2.69 | 2.50 | 2.90 | 21/36 |
| GPT-5.5 / Seed Lite | 5.07 | 5.13 | 5.64 | 6.83 | 32/36 |

上表来自本地 `results/main/main_results_cells.csv`，均为冻结期 12 题平均硬分，满分 10。等权平均提升 1.089 分，严格胜出 110/144。MiniMax 在 `statistical_reliability.csv` 中的双侧符号检验 p 约为 0.405，应保留模型间差异。组织成本记录动作数，不能直接换算成费用。灾难失败指单题得分 ≤ 2。BalancedTransfer 用 50% 冻结均分、20% 第 25 百分位、20% 最弱岗位分和 10% 十分制成功率衡量表现是否均衡。

本地 `results/component_ablation/` 比较去掉交接、回滚、技能再认证等条件。`results/matching_ablation/` 检验不同的岗位匹配方案。后续值得优先做三项复核。

- **动态岗位需求的独立作用。** 匹配明细里 Static-Demand 的冻结均分为 4.856，完整方法为 4.704，原稿表 3 未列该变体。它还改变了权重和证据处理。建议增加只固定需求因子的对照，保持其余项完全一致。
- **换岗和技能补救各贡献多少。** 试岗计数为零的 62 个配对单元中仍有 51 个超过静态组。按运行结果分组不能直接推断因果，应设计独立开关并保持预算一致。
- **统一试岗事件定义。** Dola 完整方法的主表和匹配消融分别报告 0.78 和 0.81 次。Riverside 全局错配一行分别为 2 和 3。一个脚本精确匹配 `trial_assign`，另一个匹配包含 trial 的动作。缺少原始日志，无法确定该次额外事件。

## 7. 手头这份材料能复现什么

本地评审包保留原论文 42431`_TRACE_EVO_Contribution_D.pdf`、`README.md`、`BENCHMARK_CARD.md`、`DATA_SCHEMA.md`、`MANIFEST.json`、`REPRODUCE.md`、`LICENSE_REVIEW_ONLY.md` 和 `results/`。原论文第 3–5 页讲任务与方法，第 6–7 页集中展示结果。首次公开提交 [6c7543a](https://github.com/jrongqing/TraceBench/tree/6c7543a) 提供源码、测试、脱敏配置及简版文档，没有附带论文和结果表。拿到新副本时先检查文件是否存在。

仅凭代码可生成任务、检查协议、用标准答案验证模拟器。拿到结果表还可复算表中已有指标。逐次审计历史请求、回放每个角色行动和从原始运行重建全部论文表格需要额外的日志与缓存。重新调用模型得到的是新一轮实验，模型快照和服务条件都可能影响结果。

**第一次参与时**，建议先跑第 2 节，再运行 [AGENTS.md](AGENTS.md) 的离线检查。挑一个问题，写出预期改变的决策和不应改变的行为，补一个针对性测试，再考虑扩大实验。这样接手者能从一条可验证的行为开始理解整个系统。
