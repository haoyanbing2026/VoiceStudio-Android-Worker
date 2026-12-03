# Android 第五终端：生产回执到 Windows 合并的强制发布门禁

**状态：强制回归与发布验收要求。**  
**事故编号：** P3-ANDROID-2026-12-03-RESULT-SAMPLING-MISMATCH  
**适用范围：** Android Worker、P3 Manager、调度器、共享采样校验器、Windows 引擎导入桥接及部署包。

## 1. 事故记录（永久回归基线）

### 经过
- 2026-12-02 23:54 部署 A2.33 第五终端生产接入包。
- 2026-12-03 实测中，android-worker-01 完成三个子任务，Manager 均标记为 completed。
- Windows 引擎导入阶段报 P3PlanError: Result sampling mismatch，整批配音未完成合并。

### 根因
A2.33 更新了 Manager、调度器和共享采样校验，但部署清单漏掉：
- p3_engine_bridge.py
- voicestudio_engine.py

Manager 按 Android 生产模式接收回执时传入了所需信息；Windows 引擎旧导入链路没有传入 android_production 和任务原文，也没有补齐默认语言 Chinese。生产模式按默认关闭处理，底层原因是 Android execution mode is disabled，外层只显示笼统的采样不匹配。

后续 Android 节点启用补丁沿用同一共享校验逻辑，节点恢复领单后，本批任务暴露了导入端遗漏。

### 修复与已有验证
按事故记录，修复使调度器把 Manager 确认的生产模式传给 Windows 引擎，并由导入桥接按任务计划传入原文、语言和种子。使用本批三个原始 WAV 在隔离环境重放，校验通过并合并为 **42.18 秒**，没有重新合成。反向测试确认关闭生产模式、诊断回执、异常终止、种子/语言错误和 WAV 哈希错误会被拒绝。

**状态边界：** 修复包已生成但尚未部署到生产。隔离重放通过不等于生产部署完成，也不等于本发布门禁已通过。

## 2. 发布成功的定义

Manager 的 completed 只代表 Manager 接收并接受 Worker 回执，不代表 Windows 生产引擎已经成功导入。

只有以下链路全部完成，才允许将端到端生产验收标记为通过：

1. Manager 向 Android Worker 分配任务并确认任务租约/身份。
2. Android Worker 按生产模式合成，提交真实 WAV 和生产回执。
3. Manager 校验并接收回执，任务状态变为 completed。
4. Windows 调度器把 Manager 确认的 android_production 模式传给引擎。
5. p3_engine_bridge.py 按任务计划向导入端传入原文、语言（缺省时为 Chinese）、重试种子及回执信息。
6. Windows 引擎使用同一共享采样校验器完成导入校验；任务身份、原文、采样配置、语言、种子、终止状态和 WAV 哈希必须一致。
7. 全部预期子任务导入成功，完成合并，生成 voiceover.wav。
8. 保存合并文件哈希、时长和有序来源 task_id，能够追溯到每个 Android 回执及 WAV。

任一步失败，整批不得宣称生产成功；不能用 Manager 的 completed 替代引擎导入和合并结果。

## 3. 修改共享采样协议时的必查调用链

每次修改共享校验器、采样 profile、回执字段、任务计划或生产模式开关，都必须逐一审查并测试：

| 层级 | 必须核对的内容 |
|---|---|
| Manager 接收端 | Android 生产模式、任务原文/文本身份、语言、采样 profile、种子、终止状态、WAV 哈希是否传入 |
| 调度器 | Manager 已确认的生产模式和完整任务计划是否传给 Windows 引擎；不得静默回落到默认关闭 |
| 引擎导入端 | android_production、原文、语言、重试种子和回执是否传给共享校验器 |
| 共享校验器 | 三个调用端使用同一协议语义；缺失参数不得被误报成笼统采样不匹配 |
| 部署清单 | 必须包含全部改动文件；至少核对 p3_engine_bridge.py、voicestudio_engine.py 及实际改动的 Manager/调度器/校验器文件 |
| 部署预检 | 对源文件哈希、目标文件哈希、版本和清单逐一核对；漏文件时禁止部署 |

发布检查必须检查实际部署包内容，不能只检查开发目录或提交记录。

## 4. 强制端到端回归

至少使用 **一份真实 Android 生产回执及其对应 WAV**，走真实 Manager 接收路径和 Windows 引擎导入/合并路径。诊断回执或手工拼造回执不能代替真实生产回执。

验收证据必须包括：
- Worker 节点、执行契约、生产资格和 Manager 生产模式；
- task_id、attempt_id、attempt_no、原文 SHA-256；
- 采样 profile、参数 SHA-256、attempt seed 列表及本次实际使用的 seed；
- 请求语言和最终解析语言；
- Android WAV 文件、SHA-256、采样率和帧数；
- Manager 接收状态；
- Windows 引擎导入状态、采样校验结果及对应 task_id；
- 最终 voiceover.wav 文件、SHA-256、时长和有序来源 task_id 列表。

建议先在隔离生产配置中完成验收，再安排生产部署；但必须使用真实 Android Worker 生产模式生成的回执和对应 WAV，不能把模拟数据称为真实回执。

## 5. 必须覆盖的正向与反向场景

### 正向
- **默认中文：** 任务未显式提供语言时，Manager、调度器和 Windows 引擎导入端最终都解析为 Chinese。
- **显式语言：** 例如显式 English，不得被默认中文覆盖或丢失。
- **重试种子：** attempt_no 必须选中 attempt_seeds[attempt_no - 1]；Manager、Android 回执、Windows 引擎三处记录一致。
- **完整生产路径：** 至少一份真实生产回执及 WAV 经过 Manager 接收、Windows 引擎导入和 voiceover.wav 合并。多子任务还要核对来源完整、顺序正确。

### 反向（必须拒绝）
- Manager/调度器关闭 Android 生产模式；
- 诊断回执冒充生产回执；
- 非 EOS 或异常终止；
- 重试种子与任务计划不一致；
- 语言缺失处理错误或显式语言不一致；
- WAV 哈希、音频身份或文件内容不一致。

反向测试不仅要断言失败，还要验证失败发生在正确层级，不能被包装成无信息量的 Result sampling mismatch。

## 6. 导入失败日志要求

每条导入失败至少记录：
- task_id、attempt_id；
- 失败阶段（Manager receive / scheduler handoff / engine import / sampling validation / WAV integrity / merge）；
- 稳定错误代码和可读的具体原因；
- 关键身份字段（文本哈希、采样参数哈希、语言、种子、WAV 哈希）。

不得记录 Bearer Token 或其他凭据。UI 可以显示简短摘要，但日志必须保留底层原因，便于区分配置传递、采样参数和音频完整性问题。

## 7. 机器可检查的发布证据

本仓库提供证据校验器。Windows 集成环境在保存证据 JSON 和 WAV 后执行：

    python .\tools\p3_production_e2e_release_gate.py .\p3-android-e2e-evidence.json

证据 JSON 使用 schema voicestudio.p3.android.production-e2e.v1。WAV 路径可以是绝对路径，也可以相对于 JSON 文件所在目录。校验器会实际读取并计算 Android WAV 与最终 voiceover.wav 的 SHA-256，检查 WAV 可读性、Manager/引擎身份、合并来源和协议正反向场景。

最小字段包括：
- receipt_origin=android-worker、Worker 生产资格、Manager android_production_enabled；
- tasks[]：task/attempt ID、attempt seed 历史和实际 seed、原文哈希、请求/解析语言、采样参数哈希、真实 WAV 路径和哈希；
- windows_engine_import：相同 task_id、原文哈希、语言、seed、采样哈希、WAV 哈希及 sampling_validation=passed；
- merged_output：status=merged、最终 voiceover.wav 路径/哈希及有序 source_task_ids；
- 九项 protocol_cases：默认中文、显式语言、重试种子、诊断回执隔离，以及生产模式关闭、异常终止、种子错误、语言错误、WAV 哈希错误。每项都要有 task_id；拒绝项还必须有 stage、error_code 和 error_message。

示例 ID、哈希和模拟 WAV 不能用作真实发布证据。

## 8. CI 与发布边界

Android CI 运行证据校验器的离线单元测试，验证证据完整性规则和拒绝条件。该 CI 测试只证明校验器本身工作正常，**不证明 Windows 引擎已经完成真实端到端测试**。

每次生产发布前，必须在 Windows 集成环境使用真实 Android Worker 回执和 WAV 运行上述命令，并归档通过的证据 JSON、原始 WAV、最终 voiceover.wav 及日志。没有这组真实证据，发布状态必须保持 **NOT QUALIFIED / BLOCKED**。


## 9. A2.33 第二道强制门禁：候选登记与正式采用

本门禁只覆盖 Manager 接收后的一键生成导入路径；它不能替代重新生成候选登记和人工审核后正式采用的独立验收。A2.33 发布必须同时通过新增的《A2.33 第五终端：重新生成候选与正式采用强制发布验收》及其自动化校验器：

    python .\\tools\\p3_candidate_adoption_release_gate.py .\\p3-candidate-adoption-evidence.json

第二道门禁必须用同一混合批次的真实 Android（android_gguf）与 Windows（windows_host）回执，完成重新生成、试听队列、人工审核、正式采用和最终来源记录；并验证 Android 单段失败不会阻断 Windows 合格候选。两道门禁缺一不可。
