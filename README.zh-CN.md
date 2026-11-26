<div align="center">

# reBot Cyclops (`rebot-playground`)

**零安装浏览器端 MuJoCo WASM + ONNX ACT 机器人仿真与真机部署平台 —— 从 8 关工业实训到 14 自由度双臂柔性对插，浏览器里调通即导出真机运行。**

[English](README.md) · [简体中文](README.zh-CN.md) · [在线体验](https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![MuJoCo WASM](https://img.shields.io/badge/Physics-MuJoCo%20WASM-0ea5e9.svg)](https://mujoco.org/)
[![ONNX Runtime Web](https://img.shields.io/badge/Policy-ONNX%20Runtime%20Web-22c55e.svg)](https://onnxruntime.ai/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178c6.svg)](https://www.typescriptlang.org/)
[![Three.js](https://img.shields.io/badge/3D-Three.js-000000.svg)](https://threejs.org/)

<img src="docs/images/hero-overview.png" alt="reBot Cyclops 3D 仿真总览" width="100%" />

</div>

---

## 项目简介

**reBot Cyclops** 是一个纯浏览器端运行的 3D 工业机械臂仿真与真机部署配置器，完全基于 **MuJoCo WASM**、**Three.js** 与 **ONNX Runtime Web** 在本地浏览器内运行——无需安装 Python / CUDA，无需后端服务器。

你可以先通过 **8 关递进式实训** 完整体验末端执行器选型、视觉管线配置与闭环 ACT 策略（最高支持 14 自由度双臂柔性线束空中对插），再切换到 **沙盒模式（Sandbox）** 自由配置环境扰动、通过 **17 个 AI Agent RPC** 让编码智能体自动调试流程，并一键导出可直接部署到 [Seeed reBot B601-DM](https://github.com/Seeed-Studio/reBot-DevArm) / [SO-101](https://github.com/huggingface/lerobot) 与 [reCamera](https://github.com/Seeed-Studio/OSHW-reCamera-Series) (`rebot-armd`) 的 **Python 3.8** 真机程序。

---

## 核心特性

- **100% 浏览器本地真物理与真运动学** — 在 Web Worker 中运行 MuJoCo 刚体与多段柔性线缆动力学，并集成与真机 `rebot-armd` 同源的 Rust `armd_core.wasm`（IK、包络工作空间与禁区 Keep-out 安全门禁）。
- **8 关递进式工业场景（L1–L8）** — 覆盖咖啡杯抓取、高速节拍优化、AprilTag PCB 吸取、YOLO 缺陷分拣、顶部视觉伺服、电动拧螺丝、7 自由度曲面壳体 ACT 装配，以及 **14 自由度双臂柔性线束空中对插**。
- **浏览器端 20 Hz ONNX ACT-Lite 视觉伺服** — 直接在 WebAssembly 中运行 MobileNetV3-Small + SpatialSoftmax 动作分块策略，严格对齐真实 **38° 下倾 reCamera v8** 腕部支架外参。
- **全关卡实时腕部相机画中画（PiP）** — L1–L4 / L6 实时叠画 3D→2D 投影 YOLO / AprilTag 检测框与标签，L7 显示 224×224 单腕 ACT 推理帧，L8 显示 `L | R` 双腕同步分屏。
- **开放沙盒与自定义资产导入** — 支持隔板障碍、工位组件、位姿抖动与 NG 混料率动态扰动，并支持 `CustomSandboxAssetV1` JSON 注入自定义障碍物与禁区。
- **AI Agent Page Bridge（17 个 RPC）** — 通过 `window.__REBOT_SANDBOX__` 或 SenseCraft CLI WebSocket 桥接（`sensecraft-page/v1`），让 Claude Code / Codex 直接操控仿真机械臂并批量回归验证。
- **Sim-to-Real 一键真机部署向导** — 导出零外部依赖的 Python 3.8 脚本（`main.py` + `deploy_profile.json`），或直连局域网真机 `rebot-armd`（含操作员 PIN 鉴权与两阶段点位预检）。

---

## 画面预览

| L7：38° 腕部 reCamera · 单臂 ACT 曲面壳体装配 | L8：14 自由度双臂柔性线束空中对插 |
| :---: | :---: |
| <img src="docs/images/l7-act-38deg.png" alt="L7 38度腕部相机单臂ACT" width="100%" /> | <img src="docs/images/l8-dual-cable-act.png" alt="L8 双臂柔性线束空中对插" width="100%" /> |

| 沙盒模式 · 环境扰动、Agent RPC 与真机部署向导 |
| :---: |
| <img src="docs/images/sandbox-agent-deploy.png" alt="沙盒模式与Agent桥接" width="85%" /> |

---

## 8 关实训与沙盒模板一览

| 关卡 | 任务场景 | 机械臂 | 推荐末端 | 感知 / 控制方式 |
| :---: | :--- | :--- | :--- | :--- |
| **L1** | 咖啡胶囊抓取与冲泡 | B601-DM (6-DOF) | 杯环夹爪 / 平行夹爪 | 腕部 reCamera + YOLO |
| **L2** | 高速咖啡出杯节拍 | B601-DM (6-DOF) | 杯环夹爪 | 腕部 reCamera + YOLO |
| **L3** | PCB 真空吸取定位 | B601-DM (6-DOF) | 真空吸盘 | AprilTag + 腕部 reCamera |
| **L4** | OK/NG 视觉质检分拣 | B601-DM (6-DOF) | 真空吸盘 | YOLO + NG 分支逻辑 |
| **L5** | 顶部视觉闭环伺服 | B601-DM (6-DOF) | 平行夹爪 | 64×64 顶部 ONNX 策略 |
| **L6** | 电动精密锁附 | B601-DM (6-DOF) | 电动批头 | 腕部 reCamera + 扭矩控制 |
| **L7** | 曲面壳体卡扣装配 | B601-DM (6-DOF) | 薄壁柔性精密指 | **224² 38° 腕部 ACT-Lite (ONNX)** |
| **L8** | 柔性线束空中对插 | **双臂 B601-DM (14-DOF)** | 双薄壁柔性精密指 | **双腕 224² 38° ACT-Lite (ONNX)** |
| **沙盒** | 咖啡 / PCB / 拧螺丝 / **SO-101** / L7 / L8 | B601-DM / SO-101 | 自由配置 | YOLO / AprilTag / ACT + 17 Agent RPC |

---

## 快速开始

### 1. 在线直接试玩（零安装，CDN 托管）

使用 Chrome / Edge / Safari 直接打开即可运行完整 MuJoCo 物理与 ONNX ACT 策略，无需安装 Python / Docker，无需后端服务：

- **8 关闯关实训模式**：[https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html](https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html)
- **开放沙盒模式**：[https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html?mode=sandbox](https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html?mode=sandbox)

### 2. 本地源码启动

```bash
git clone https://github.com/Seeed-Solution/rebot-playground.git
cd rebot-playground
npm install
npm run dev
```

浏览器访问 `http://localhost:5173`。

### 构建与测试

```bash
npm run build       # TypeScript 类型检查 + Vite 生产构建 (dist/)
npm run test:fast   # 200 项单元与集成测试 (Vitest)
npm run test        # 含 MuJoCo 物理关卡回归在内的全量测试
```

---

## 系统架构

```mermaid
flowchart LR
  UI["Three.js Viewport3D + HUD<br/>(SceneVisuals, PolicyPip, SandboxWorkbench)"]
  Worker["PhysicsEngineWorker (Web Worker)<br/>MuJoCo WASM + armd_core.wasm"]
  ORT["ONNX Runtime Web (WASM)<br/>ACT-Lite 20 Hz 策略"]
  Bridge["SenseCraft CLI 本地代理<br/>(solution-cli · 17 个 Agent RPC)"]
  RealArm["真机后端 (rebot-armd)<br/>B601-DM / SO-101 + reCamera"]

  UI <-->|"状态快照与 38° 腕部图像"| Worker
  Worker <-->|"224×224 RGB + 关节本体状态"| ORT
  Bridge <-->|"自动配对 Page Bridge / WS"| UI
  UI -->|"导出 Python 3.8 / 真机 WS"| RealArm
```

---

## 一键代理操控与真机后端部署

仿真器默认 100% 纯前端运行；当你需要 **AI Agent 自动化操控** 或 **连接实体机械臂后端** 时，有两种接入方式可选：

### 方式一（推荐）：通过 SenseCraft CLI 一键代理（免配复杂环境）

无需克隆代码、无需自己搭本地后端或折腾浏览器跨域/局域网权限。**SenseCraft CLI（`@seeed-studio/solution-cli`）** 内置本地代理与 Page Bridge 网关（`sensecraft-page/v1`），一条命令自动打开在线 CDN 页面、完成配对并暴露全部 **17 个类型化 RPC**（`getState`、`applyPatch`、`moveTo`、`moveJoints`、`gripper`、`detect`、`captureCamera`、`executeSteps`、`runTest`、`runBatch`、`importCustomAsset`、`exportArtifact` 等），开箱即可一键操控：

```bash
# 安装 SenseCraft CLI（内置本地代理与 Page Bridge 网关）
npx @seeed-studio/solution-cli install

# 一条命令打开在线 CDN 沙盒并自动完成配对
solution-cli page open "https://sensecraft-statics.seeed.cc/solution-app/rebot-cyclops/index.html?mode=sandbox" --wait
```

### 方式二（不装 CLI 的备选方案）：自建本地前端 + `rebot-armd` 后端

如果不想安装 `solution-cli`，也可以自行在本机部署前端和后端环境（需手动安装 Node.js 及 `rebot-armd`）：

1. **本地起前端开发服**（通过 `http://localhost:5173` 访问，避免 HTTPS 页面直连局域网 HTTP 控制器被浏览器拦截）：
   ```bash
   npm install && npm run dev
   ```
2. **启动 `rebot-armd` 后端**：在 Seeed reCamera / Jetson / Linux 主机上运行 `rebot-armd`（默认监听 `http://192.168.42.1:8765`；无真机时也可在 PC 上运行 `armd --follower mock` 做无硬件联调）。
3. **直连或导出脚本运行**：
   - **浏览器直连**：在沙盒模式点击「部署到真机」，填入 `rebot-armd` 地址（及开启 PIN 时的操作员 PIN），按向导完成 `≤ 0.30×` 低速**两阶段点位预检**后即可直接下发。
   - **导出独立 Python 3.8 脚本**：点击「查看 / 导出 Python」获取零外部依赖的 `main.py` 与 `deploy_profile.json`，直接在 PC 或设备端运行：
     ```bash
     REBOT_HOST=192.168.42.1 python3 main.py
     ```

---

## 目录结构

```text
rebot-playground/
├── public/
│   ├── bundles/          # 关卡与沙盒 MJCF 场景包 + 浏览器端 ONNX 策略
│   ├── models/           # B601-DM 与 SO-101 URDF 及轻量化 3D 模型
│   └── wasm/             # mujoco_wasm、armd_core.wasm、onnxruntime-web
├── src/
│   ├── adapters/         # StaticWasmAdapter、ArmdLiveAdapter、PageBridge、toolDigest
│   ├── engine/           # physics.worker.ts、关卡配置、真机部署与安全门禁
│   ├── exporter/         # 独立 Python 3.8 脚本与 deploy_profile.json 导出器
│   └── ui/               # Viewport3D、SceneVisuals、RobotVisual、PolicyPip、SandboxWorkbench
├── tests/                # Vitest 单元测试、契约测试与物理回归测试
└── scripts/              # 资产同步、模型构建与静态 Gzip 发布脚本
```

---

## 致谢

- [MuJoCo](https://mujoco.org/) 物理引擎及 WebAssembly 移植
- [ONNX Runtime Web](https://onnxruntime.ai/) 浏览器端策略推理
- [Three.js](https://threejs.org/) 实时 3D 渲染与腕部相机合成
- [Seeed Studio reBot-DevArm](https://github.com/Seeed-Studio/reBot-DevArm)、[reCamera](https://github.com/Seeed-Studio/OSHW-reCamera-Series) 与 [LeRobot / SO-101](https://github.com/huggingface/lerobot)

## 开源协议

基于 [MIT License](LICENSE) 开源。
