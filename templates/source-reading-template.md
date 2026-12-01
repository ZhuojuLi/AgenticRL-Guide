# 源码精读：<Framework> · <Module Name>

- **仓库与版本**：`<org/repo>` @ `<commit-or-tag>`
- **核心文件**：`path/to/file.py`
- **整理日期**：`YYYY-MM-DD`

---

## 1. 模块职责与在整个 RL 循环中的位置

用一小段文字或 Mermaid 图说明该模块上下游调用关系。

## 2. 关键数据流与张量形状变化

- 输入张量 / 协议字段（如 `DataProto` / `batch`）
- 核心计算与通信原语（`AllGather` / `ReduceScatter` / `Broadcast` / `sleep-wakeup`）
- 易错细节（mask 位置、detach/stop-grad、dtype 与数值稳定性）

## 3. 关键配置开关对照表

| 配置项 | 默认值 | 行为差异 | 实战建议 |
|---|---|---|---|
| `param` | `default` | — | — |

## 4. 待验证的问题（同步记入 `BACKLOG.md`）

- [ ] 待在实机上 profile 或消融确认的具体问题
