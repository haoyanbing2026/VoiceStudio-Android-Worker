# A2.33 第五终端：重新生成候选与正式采用强制发布验收

**状态：强制发布门禁；未完成真实混合批次验收不得发布。**  
**事故编号：** P3-ANDROID-2026-12-03-CANDIDATE-DISPATCH-ADOPTION-MISMATCH  
**关联前次事故：** P3-ANDROID-2026-12-03-RESULT-SAMPLING-MISMATCH

## 1. 本次事故记录

### 事故经过
2026-12-03，第 028 期重新生成第 14、32 段：
- 第 14 段由 android-worker-01 执行；
- 第 32 段由 windows-host 执行；
- Manager 将两段均标记为 completed，两份 WAV 已回传且 SHA-256 校验通过；
- 试听页反复报 CandidateDispatchError: distributed candidate sampling or seed mismatch，两段均未登记到试听队列。

### 根因与影响
候选服务漏传 Manager 确认的 Android 生产模式；候选导入调用共享校验器时也漏传原任务文本。第 14 段因此触发底层错误 Android execution mode is disabled，外层仅显示采样或种子不匹配。异常中止了整批登记，导致回执合格的 Windows 第 32 段也被阻断。

进一步发现：
- 正式采用入口后端白名单缺少 android_gguf；
- 候选登记没有保存正式采用所需的完整 Android 原生回执。

因此，单独修复候选登记并不足够：即使候选进入试听队列，试听通过后仍可能在正式采用阶段失败。

### 修复与隔离验证（尚未生产部署）
按本次事故记录，候选服务改为从 Manager 获取 Android 生产模式，按原任务文本复核回执，并保存正式采用所需的原生证据；采样回执校验失败改为按段隔离，日志保留具体原因，同批合格候选继续登记。

第 14、32 段原始回执和 WAV 在隔离项目中验证：
- 两段均可登记；
- 重复登记能够去重；
- 人工审核通过后能够正式采用；
- 关闭 Android 生产模式、种子错误或诊断回执时，Android 段被拒绝；
- Android 段失败不阻止 Windows 段继续登记。

**状态边界：** 本修复尚未部署生产。隔离项目验证不等于生产验收完成。

## 2. 四个入口必须逐一审查

每次新增后端、修改共享回执校验器、修改采样 profile 或调整正式采用流程，都必须检查以下四个入口，不能只验证一键生成：

| 入口 | 强制检查 |
|---|---|
| Manager 接收 | 接收并确认真实 Worker 回执；明确记录 Android 生产模式、原任务文本、语言、种子、采样参数、WAV 哈希和回执身份 |
| 一键生成导入 | 使用 Manager 确认的生产模式和完整任务计划；与引擎导入校验语义一致 |
| 重新生成候选登记 | 从 Manager 获取生产模式；向共享校验器传入原任务文本、语言、种子、采样参数和 WAV 身份；逐段处理错误；保存完整 Android 原生回执 |
| 人工审核后正式采用 | 后端白名单必须包含 android_gguf；重新校验候选身份和采样回执；必须有人工审核通过记录；采用结果保留原始回执、WAV 和任务来源 |

四个入口必须记录所调用共享校验器的版本/哈希和实际参数清单。缺少参数、版本不一致或部署包漏文件时，禁止发布。

部署包清单至少要包含所有实际变更的 Manager、候选服务、共享校验器、正式采用服务及 Windows/Android 调度调用方。不能用开发目录存在文件或 Git 提交成功替代部署包内容核验。

## 3. 强制混合批次端到端验收

必须使用同一批次中的真实 Android 和 Windows 回执，完成：

**重新生成所选段落 → 候选登记 → 试听队列 → 人工审核通过 → 正式采用 → 最终产物生成。**

至少包含：
- 一个真实 Android 生产回执（backend android_gguf，示例为第 14 段）；
- 一个真实 Windows 回执（backend windows_host，示例为第 32 段）；
- 两段各自对应的真实 WAV；
- Manager 接收记录、候选 ID、试听队列记录、去重记录、人工审核事件；
- 正式采用后的段落文件、哈希和来源记录；
- 最终 voiceover.wav 的哈希及逐段来源映射。

不能用模拟回执、诊断回执或手工拼造的候选记录代替真实混合批次。

### 必须证明的身份连续性

对每一段，以下身份必须从 Manager 接收一直保持到候选登记、试听队列、人工审核、正式采用和最终产物：

- segment_no、task_id、attempt_id；
- 原任务文本 SHA-256；
- backend、Worker 节点；
- language、实际选用 seed、采样参数 SHA-256；
- Worker WAV SHA-256；
- Worker 原始回执 SHA-256。

Android 段还必须保留完整原生回执文件，并在候选登记和正式采用记录中保留同一原生回执哈希。只保存抽取后的部分字段不算完整回执留存。

## 4. 必须覆盖的反向与隔离用例

| 用例 | 预期结果 |
|---|---|
| Android 生产模式关闭 | 拒绝该 Android 段，记录底层原因 |
| Android 重试种子不匹配 | 拒绝该 Android 段，记录实际 seed 与计划不一致 |
| Android 诊断回执 | 拒绝该 Android 段，不得进入正式候选队列 |
| Android 段回执校验失败、同批 Windows 段合格 | Android 段单独失败；Windows 段仍登记并进入试听队列 |
| 同一候选重复登记 | 幂等去重，试听队列只保留一个候选 |
| 未经人工审核通过就正式采用 | 必须拒绝 |
| android_gguf 不在正式采用白名单 | 发布检查失败，不得把该后端静默排除 |

**关键要求：** 候选校验必须逐段隔离。单段失败不得中止同批其他合格候选的登记。反向测试必须明确证明第 14 段 Android 失败时，第 32 段 Windows 仍进入试听队列，而不是只证明整个批次报错。

## 5. 日志要求

每次候选登记或正式采用失败，至少记录：
- 失败段号 segment_no；
- task_id、attempt_id、candidate_id（若已生成）；
- backend、Worker 节点；
- 失败阶段（Manager receive / candidate dispatch / sampling validation / audition queue / human review / formal adoption）；
- 稳定 error_code 和底层 error_message；
- 原文哈希、采样参数哈希、语言、seed、WAV 哈希及回执哈希。

用户界面可以显示简短错误，但日志必须保留底层原因。不得只显示笼统的 distributed candidate sampling or seed mismatch。日志不得包含访问令牌或其他凭据。

## 6. 自动化证据校验器

本仓库新增：

    python .\tools\p3_candidate_adoption_release_gate.py .\p3-candidate-adoption-evidence.json

证据 schema：

    voicestudio.p3.android.candidate-adoption-e2e.v1

校验器会检查：
- 四个入口是否审查、是否引用同一共享校验器哈希、是否具备完整参数；
- android_gguf 与 windows_host 是否都在后端白名单；
- 同一混合批次是否同时有 Android 和 Windows 真实回执及对应 WAV；
- WAV、Worker 回执、Android 原生回执的 SHA-256；
- 候选登记、试听队列、重复登记去重、人工审核和正式采用的身份连续性；
- Android 原生回执是否保留到候选与正式采用阶段；
- 最终 voiceover.wav 是否可读、哈希正确、来源段落映射完整；
- Android 生产模式关闭、种子错误、诊断回执必须按段拒绝；
- Android 段失败时 Windows 候选仍进入试听队列；
- 失败证据必须包含段号、task_id、阶段和具体错误原因。

运行通过只代表所提交证据满足结构和文件完整性规则。生产发布仍要求证据来自真实 Android/Windows Worker、真实 Manager 和真实 Windows 引擎工作流。

## 7. A2.33 最终发布门禁

A2.33 第五终端发布必须同时通过：

1. 《生产回执到 Windows 合并强制发布门禁》：Manager 接收 → 一键生成导入 → Windows 合并；
2. 本文件：重新生成候选登记 → 试听队列 → 人工审核 → 正式采用；
3. 两个门禁各自的自动化单元测试；
4. Windows 集成环境的真实混合批次端到端验收；
5. 实际安装包文件清单、文件哈希和版本核验。

任何一个入口未覆盖、任何一份必要原生回执丢失、任何单段失败导致其他合格段被阻断，或最终来源记录不完整，发布状态都必须保持 **NOT QUALIFIED / BLOCKED**。
