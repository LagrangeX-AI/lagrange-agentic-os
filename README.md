# Lagrange Agentic OS

Lagrange Agentic OS 是面向具身智能系统的 Agent 执行内核，
提供任务执行、行为治理、工具调用、设备交互和运行状态管理能力。

## 核心架构

在物理世界中，指令下发、设备执行与任务完成需要分别确认。
网络波动可能导致设备回执延迟或丢失，设备异常或环境变化也可能使原有的执行计划失效。

Lagrange Agentic OS 将行为治理、执行追踪与异常恢复纳入同一运行时，
为具身智能系统在生产环境中的持续运行提供基础。

![Lagrange Agentic OS 核心架构图，展示 Agent Runtime、Agent Harness 与 World State 的协作关系](assets/architecture.jpg)

**Agent Runtime** 管理任务的完整生命周期，维护执行记录，并为异常核验与任务恢复提供支持。

**Agent Harness** 负责组织 Agent 的决策与执行循环，在动作执行前进行行为治理，并依据任务完成条件评估执行结果。

**World State** 统一描述场景信息、设备状态与可用能力，为 Agent 决策提供环境上下文。

## 核心能力

| 能力 | 说明 |
| --- | --- |
| [Agent 执行循环](lagrange_os/harness/kernel/run_manager.py) | 在多轮决策间保留任务上下文，收到审批或操作结果后可继续执行。 |
| [行为治理](lagrange_os/harness/kernel/governance/) | 在执行前校验动作参数、设备能力和审批要求，拦截不符合策略的动作。 |
| [任务编排](lagrange_os/harness/kernel/execution/engine.py) | 协调工具调用、子任务委派和人工交互，控制同组动作的并发数量。 |
| [设备交互](lagrange_os/device_api/) | 通过统一的设备接口查询状态、下发动作并接收执行结果。 |
| [环境状态管理](lagrange_os/world_state/) | 将场景地图、设备状态和可用能力组织为 Agent 可读取的环境快照。 |
| [执行追踪与异常恢复](lagrange_os/runtime/recovery/) | 保留操作记录和设备回执，支持在恢复任务前核验原动作的实际效果。 |

## 项目说明

本仓库首批公开 Lagrange Agentic OS 的核心源码，
供开发者学习、研究与技术交流。

目前，相关代码、技术文档及示例仍在整理中。
随着项目的持续演进，我们将陆续补充和完善本仓库的内容。

考虑到工业现场的部署安全与客户信息保密要求，当前公开版本暂不包含完整运行依赖及部署工具，
尚不支持独立运行与部署。

## License

Copyright (c) 2026 Lagrange AI. All rights reserved.

代码与文档的使用条件详见 [LICENSE](LICENSE)。
