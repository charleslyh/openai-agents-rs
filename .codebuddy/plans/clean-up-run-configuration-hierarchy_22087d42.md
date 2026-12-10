---
name: clean-up-run-configuration-hierarchy
overview: 对 opai-agents-core 中 Agent / RunOptions / RunConfig（及其子分组 ModelOptions/TracingOptions/SessionOptions/HandoffOptions/ToolOptions）/ ModelSettings 这套配置体系做一次深入结构分析，定位职责边界模糊、命名冲突、心智负担过重的具体问题，并设计一套以降低 SDK 使用者认知负担为首要目标的结构性重组方案（允许合并/拆分/移动字段所属的 struct，允许破坏性重命名）。
todos:
  - id: build-field-inventory
    content: 梳理 Agent/RunOptions/RunConfig/五个 Options 分组/ModelSettings 的完整字段清单与职责边界，核查 TracingOptions/ToolOptions 是否存在同类遗漏问题
    status: completed
  - id: catalog-confusion-points
    content: 汇总已确认的五类命名/层级冲突问题（session 同名、双路径设置、ModelOptions 与 ModelSettings 命名冲突、input_filter 挂载链路过长、构造器不对称），逐条附代码出处
    status: completed
    dependencies:
      - build-field-inventory
  - id: design-restructure-proposal
    content: 设计允许重命名/合并/拆分/移动字段归属的重组方案，给出扁平捷径 vs 分组对象的取舍结论，以用户心智负担最小为首要目标
    status: completed
    dependencies:
      - catalog-confusion-points
  - id: assess-examples-impact
    content: 核查 examples/src/*.rs 对现有配置类型的真实使用模式，评估重组方案对 55 个示例的影响面与改动量级分类
    status: completed
    dependencies:
      - design-restructure-proposal
  - id: draft-docs-alignment
    content: 参照 DEVIATIONS.md 现有条目格式（如 X-032）起草新条目要点，说明与 COMPAT.md、STABILITY.md 的对接方式
    status: completed
    dependencies:
      - design-restructure-proposal
  - id: assemble-analysis-document
    content: 将以上内容整合为 docs/config-hierarchy-analysis.md，交叉核对各部分与已验证代码事实的一致性
    status: completed
    dependencies:
      - assess-examples-impact
      - draft-docs-alignment
---

## 用户需求

用户认为 `opai-agents-core` 当前的运行时配置体系（`Agent` / `RunOptions` / `RunConfig` 及其五个分组子类型 `ModelOptions`/`TracingOptions`/`SessionOptions`/`HandoffOptions`/`ToolOptions` / `ModelSettings`）层级混乱、职责边界不清，即使是 SDK 开发者本人也难以快速理清各类型之间的关系。该感受直接来自近期对 `examples/src/50_context_reducers.rs` 的多轮迭代：仅仅"给一次调用挂一个 input filter"，就需要依次构造 `ModelOptions::new()`、手工赋值 `.input_filter` 字段、包进 `RunConfig::default().with_model(model)`、再传入 `RunOptions::new().config(...)`，涉及四层类型。

用户要求先做一次深入的探索分析，并进一步明确了三点澄清：

1. **交付物**：产出结构梳理文档，说明各类型职责边界与关系；
2. **改动范围**：若报告内含方案设计，允许"结构性重排"——不仅是重命名冲突字段，还可以合并/拆分/移动字段所属的 struct（影响面可以是最大的一档）；
3. **聚焦对象**：面向 SDK **使用者**——优先让普通用户写代码时心智负担最小，即使内部实现因此稍微绕一点也可以接受。

三项澄清组合起来说明：用户要的不是停留在现状梳理的报告，而是"深入分析 + 一套具体的、允许结构性重排的重组方案设计"。本轮**不要求、不应该**落地任何代码修改——交付物是分析与设计文档。

## 产品概述

一份面向 SDK 维护者/贡献者的技术分析文档，系统梳理当前运行时配置体系的完整字段清单、职责边界与相互引用关系，明确指出已确认的命名冲突与层级冗余问题（如 `RunOptions.session` 与 `RunConfig.session` 同名不同义、扁平捷径方法与分组对象并存、`ModelOptions` 与 `ModelSettings` 命名相近但层级不同、挂载 `input_filter` 需跨四层构造等），并在此基础上设计一套以降低使用者心智负担为首要目标的重组方案，同时评估该方案对现有 55 个示例的影响面，给出与项目既有稳定性/偏离记录文档的对接方式。

## 核心内容

- **结构梳理**：`Agent`/`RunOptions`/`RunConfig`/五个分组子类型/`ModelSettings` 的完整字段清单、职责边界、覆盖与引用关系，附带已确认及补充发现的歧义点清单。
- **重组方案设计**：允许重命名、合并、拆分、移动字段归属的具体新类型/新结构提案，并对"扁平捷径 vs 分组对象"两条并存路径给出取舍结论。
- **影响面评估**：方案对 `examples/src/*.rs`（55 个示例）及 facade crate 的改动量级评估，本轮不实际改动这些文件。
- **文档对接**：说明该方案与 `docs/DEVIATIONS.md`（新增条目）、`docs/COMPAT.md`、`docs/STABILITY.md` 三份既有文档的衔接方式。

## 技术栈

纯 Rust 代码库分析与 Markdown 技术文档产出，不涉及新增运行时依赖；分析对象集中在 `crates/core/src/{agent,run,model_settings}.rs` 相关模块。

## 实现方案

### 总体策略

不直接对代码动刀，而是先用一份结构化分析文档把"问题"和"方案"都钉死成可审阅的文字，让用户（以及未来真正执行重构的人）先对齐认知，再决定是否推进代码落地——这与仓库里 `docs/DEVIATIONS.md`/`docs/STABILITY.md` 一贯"先文档化决策、再代码跟进"的做法一致（如 `DEVIATIONS.md` 的 X-032 条目就是"合并两个字段为一个"类设计决策的先例记录格式，可直接作为本次新增条目的写法参照）。

### 关键技术决策

1. **以代码事实为唯一依据，不臆测**：所有"职责边界""冲突点"的描述必须有具体文件路径+行号支撑（已确认的五类问题见下），探索阶段若发现新的类似问题（如 `TracingOptions`/`ToolOptions` 内部是否也存在扁平捷径与分组字段重复暴露的情况）需要同样给出代码出处。
2. **正面回应已有架构决策，而非忽视它**：`crates/core/src/run/options.rs` 文件头注释明确说明"Python 的 `RunConfig` 是扁平 dataclass，Rust 版故意按主题分组"，这是已落地并记录在案的设计决策。重组方案需要明确是在这个决策基础上微调，还是提出替代方案并说明理由，不能假装这个决策不存在。
3. **优先用户心智负担，接受内部实现复杂度上升的代价**：这是用户的明确取舍（问题 q2 的回答），方案设计中遇到"用户好用 vs 内部实现简洁"的冲突时，默认倾向前者，但需要在文档中显式记录每一处这样的取舍，而不是悄悄做掉。
4. **允许结构性重排，但要给出破坏性变更的落地路径**：`docs/STABILITY.md` 显示 `opai-agents-core` 当前是 `Unstable` 级别，允许任意破坏性修改，不受 deprecation 流程束缚；但方案仍需要给出与 `docs/DEVIATIONS.md`、`docs/COMPAT.md` 的对接方式，为未来真正执行改动的人铺好记录路径。

### 已确认的核心问题清单（作为分析文档的实证基础，均为代码事实）

| 问题 | 代码出处 | 现象 |
| --- | --- | --- |
| 同名不同义 | `run/config.rs:304`（`RunOptions.session: Option<Arc<dyn Session>>`）vs `run/options.rs:221`（`RunConfig.session: SessionOptions`） | 两个完全不同的概念（会话对象本身 vs 读取会话的设置）共用 `session` 这个名字 |
| 双路径设置同一个值 | `RunOptions` 上的扁平捷径方法（如 `.temperature()`/`.max_tokens()`/`.workflow_name()`）背后写入 `run_config.model.settings.*` / `run_config.tracing.*` | 捷径方法与直接操作 `RunConfig` 分组字段两条路径并存，用户不知道该用哪条 |
| 命名相近但层级不同 | `run/options.rs:63`（`ModelOptions`，嵌在 `RunConfig` 里，含路由/过滤/中间件）vs `model_settings.rs:276`（`ModelSettings`，可挂在 `Agent` 上也可被 `ModelOptions.settings` 覆盖） | 名字相似度高，但从属关系和覆盖规则未体现在类型名上 |
| 挂载单个 filter 链路过长 | `examples/src/50_context_reducers.rs` 的 `per_call_filter_in_a_real_run`/`compaction_and_filter_together` | 需要 `ModelOptions::new()` → 赋值字段 → 包进 `RunConfig` → 传入 `RunOptions` 共四层构造 |
| `input_filter` 构造器不对称 | `run/options.rs` 的 `ModelOptions::input_filter(closure)` 只接受裸闭包，`reducer_filter(..)` 返回已包装的 `CallModelInputFilter` 类型别名，无法通过该构造器传入，只能绕过走裸字段赋值 | 同一字段有两种赋值形态，使用体验不一致 |


### 实施要点

- 分析阶段需要进一步核查 `TracingOptions`（`run/options.rs:143`）、`ToolOptions`（`run/options.rs:301`）是否存在与上述五类问题同构的遗漏点，不能只覆盈已确认的部分。
- 影响面评估需要实际过一遍 `examples/src/*.rs` 对 `RunOptions`/`RunConfig`/`ModelOptions`/`ModelSettings` 的真实使用模式（构造方式、常用字段组合），给出受影响示例的大致数量和改动量级分类（如"仅字段改名/需要重新组织构造链路"），而不是空泛估计。
- 文档对接部分需要对照 `docs/DEVIATIONS.md` 现有条目（如 X-032）的写法格式，给出新条目草稿要点（不要求真正写入 `DEVIATIONS.md`，草稿内容放在本次产出的分析文档里，供后续真正执行时直接使用）。

## 目录结构

本次改动只新增一份分析文档，不修改任何现有代码文件。

```
docs/
└── config-hierarchy-analysis.md   # [NEW] 核心产出文档。包含：①完整字段清单与职责边界表格（Agent/RunOptions/RunConfig/ModelOptions/TracingOptions/SessionOptions/HandoffOptions/ToolOptions/ModelSettings）；②已确认+补充发现的冲突点清单（含代码出处）；③重组方案设计（新类型名/字段归属/合并拆分决策/扁平捷径与分组对象的取舍结论）；④对 55 个示例的影响面评估表；⑤与 docs/DEVIATIONS.md、docs/COMPAT.md、docs/STABILITY.md 的对接方式（含新增 DEVIATIONS 条目草稿）。
```