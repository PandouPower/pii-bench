# pii-bench

**一个可复现的中文 PII 脱敏评测集和指标脚本：用合成数据量化 [pii-gateway](https://github.com/PandouPower/pii-gateway) 的漏检与误伤。**

作者：PandouPower · License: [MIT](LICENSE)

---

## 为什么做它

[pii-gateway](https://github.com/PandouPower/pii-gateway) 是一个面向中文 LLM 应用的脱敏网关，支持 5 个正则规则（手机号、邮箱、身份证、银行卡、车牌，其中身份证走 GB 11643 校验位、银行卡走 Luhn）和 3 个基于 jieba 词性标注的 NER 规则（人名 `nr`、机构 `nt`、地名 `ns`）。

"能脱敏"不等于"脱得准"。没有量化指标时，很容易陷入两种自说自话：

- 只演示几条漂亮样例，看不出漏了什么；
- 把 NER 召回说得很高，却不统计它把多少正常文字也打成了 `[PERSON_1]`。

pii-bench 用一份**固定 seed、可逐字节复现**的中文合成评测集，同时统计**漏检（FN）**和**误打码（FP）**，把"脱敏率"和"误伤率"放在同一张表里。数据集先定稿、再跑指标，不根据结果回头改数据。

## 数据集

> **声明**：`data/dataset.jsonl` 全部是脚本生成的**合成数据**，不代表真实业务分布；所有手机号、身份证号、银行卡号、车牌、邮箱均为虚构，仅格式/校验位合法。

- 位置：`data/dataset.jsonl`（UTF-8 JSONL，每行 `{"id", "text", "entities"}`）
- 规模：**162 条**样本，**220 个** gold 实体
- 正样本 109 条（每条 1–5 个实体，其中 57 条含 2 个及以上实体）；**负样本/边界样本 53 条（32.7%）**，`entities` 为空数组
- 生成脚本：`data/generate_dataset.py`，`SEED = 20261222`，重复运行输出逐字节一致
- 当前数据集 v1 sha256：`0ae70a9c20a085030495e8161374c975c84d409d5afac1d5309e2f9ca32fa952`

### 实体类型分布

| 类型 | 规则来源 | 实体数 | 含该类型的样本数 |
| --- | --- | ---: | ---: |
| phone_cn | 正则 | 45 | 43 |
| email | 正则 | 24 | 24 |
| id_card_cn | 正则 + GB 11643 校验位 | 16 | 15 |
| bank_card | 正则 + Luhn | 15 | 15 |
| license_plate | 正则（普通 7 位 / 新能源 8 位） | 13 | 12 |
| person_name | jieba `nr` | 58 | 53 |
| organization | jieba `nt` | 17 | 17 |
| location | jieba `ns` | 32 | 26 |
| **合计** | | **220** | |

每条正样本的实体个数分布：1 个 52 条、2 个 15 条、3 个 31 条、4 个 10 条、5 个 1 条。场景覆盖客服工单、聊天记录、简历片段、合同片段、快递/停车/理赔/入职登记等。

### 负样本与边界情况（53 条）

| 类别 | 条数 | 例子 |
| --- | ---: | --- |
| 普通业务/技术/生活句子（不含 PII） | 20 | "这个版本预计周五上线，测试报告已经发到群里了。" |
| 非手机号的数字串 | 8 | 订单号 `20231215001`、物流单号 `12345678901`、10 位/12 位/13 位数字、型号 `A13812345678B` |
| 非法邮箱格式 | 2 | `zhangsan#example.com`、`test@localhost` |
| 日期/金额/版本/IP/URL/体温/汇率 | 8 | `2023-12-15 14:30`、`¥12,800.00`、`192.168.1.100`、`v2.3.1` |
| 格式不合法的车牌 | 5 | `京A1234`（少一位）、`京I12345`（含 I）、`京A1234567`（超长）、`沪O12345`、`A12345` |
| 校验位错误的假身份证 | 5 | 18 位但校验位错、17 位、15 位旧号、非法月份 `199013`、应为 X 却写 0 |
| Luhn 错误的假银行卡 | 5 | 16 位但 Luhn 错、15 位旧卡、错误前缀、20 位超长、Luhn 正确但前缀不符 |

其中 `A13812345678B` 和"发送至`lina.dev87@example.com`"是故意保留的真实边界：前者含 11 位手机号形子串，后者邮箱紧贴中文。它们暴露的是规则本身的边界缺陷，而不是标注错误（v1 评测曾据此发现缺陷，当前 masker 已修复）。

### 难例

- **邮箱紧贴中文**（3 条）：`发送至{email}，`、`发到{email}谢谢`、`邮箱{email}更新`，曾暴露正则 `\b` 在中文语境下的边界问题（当前已改为前后 lookaround 边界）。
- **实体紧邻/无空格**：`林峰15303918097`（s069）、`{name}{phone}` 直接拼接。
- **同一实体重复出现**：s102（邮箱出现两次）、s110（人名和手机号各出现两次），要求所有出现都被替换才算命中。
- **真实但 jieba 不识别的机构/地名**（4 条）：`工商银行`、`平安银行`、`字节跳动`、`石家庄`（`石家庄` 被 jieba 标成 `nr`，会被打成 `[PERSON_x]`）。
- **占位符相邻标点**：`【{name}】`、`（{phone}）`、`联系人：{name}；电话：{phone}；...`。

### 数据校验

`src/pii_bench/dataset.py` 在加载后会校验每条样本：id 唯一、实体 `value` 必须出现在 `text` 中、类型合法、手机号 `1[3-9]\d{9}`、身份证 18 位且校验位正确、银行卡 16–19 位且通过 Luhn、车牌 7/8 位格式、同一样本内 gold value 不重复且互不包含（避免 value 级匹配产生歧义）。评测脚本在跑指标前会先执行这套校验，校验失败直接退出。

## 指标口径

每条样本使用**全新 session**（`bench-{id}`）调用 `Masker.mask(text, session_id)`，评测结束后 `clear_session`。评测对象只通过 `PYTHONPATH` 导入，pii-bench 不修改 pii-gateway 任何代码。

| 判定 | 定义 |
| --- | --- |
| **命中（TP）** | gold 实体的 `value` 在脱敏文本中**不再出现**（子串匹配）。同一 value 在原文出现多次时，必须全部被替换才算命中；value 被包含在更大的脱敏片段里也算命中。 |
| **漏检（FN）** | gold 实体的 `value` 仍出现在脱敏文本中。 |
| **误报（FP / over_masked）** | 用占位符正则（`pii_gateway.masker.PLACEHOLDER_RE`）找出脱敏文本里实际出现的**不同**占位符（同一样本内重复出现的同一占位符只算一次），用 `Masker.restore(占位符, session_id)` 还原出被打码的原值；若原值**不在**该样本 gold 实体 value 集合中，记 1 个 FP。 |

- **整体指标（micro）**：`TP = Σ 各类 TP`，`FN = Σ 各类 FN`，`FP = 所有 over_masked 占位符`；`Precision = TP/(TP+FP)`，`Recall = TP/(TP+FN)`，`F1 = 2PR/(P+R)`。分母为 0 时记为未定义（表格中显示 `—`）。
- **分类型指标**：gold 命中/漏检按 gold 的类型归属；FP 没有 gold 类型，按占位符前缀对应的规则归因（`[PERSON_x]` → `person_name`，`[LOCATION_x]` → `location` 等），因此分类型表里的 `FP` 是"**该规则产生的误打码数**"，`Precision` 是"该规则预测出的占位符里有多少对应 gold 实体"。
- **over_masked** 是全部 FP 的统称，整体 FP 数等于各类型 FP 之和。

口径带来的三个已知盲区（结果分析里会具体举例）：

1. **gold 只标 value 不标 span**：无法单独识别"部分打码"。例如旧版 masker 曾把 `lina.dev87@example.com` 部分匹配成 `lina[EMAIL_1]`：完整原值不再出现 → 该 gold 记 TP，同时 `.dev87@example.com` 记 1 个 FP；但 `lina` 实际仍以明文残留（当前规则已修复该案例，但口径本身仍无法识别此类部分打码）。
2. **不校验占位符类型**：若 gold 是 `location`（如 `石家庄`）却被 jieba 打成 `[PERSON_1]`，值消失且还原值在 gold 集合内 → 记 location TP，没有类型错配惩罚。
3. **合并打码**：若一个占位符把 gold 值和相邻字符合并（如 s074 把"和雷军"整体打成 `[PERSON_2]`），gold `雷军` 记 TP，同时"和雷军"因不在 gold 集合中记 1 个 FP。

## 快速开始

目录约定：`pii-bench` 与 `pii-gateway` 位于同一级目录（评测脚本默认从 `../pii-gateway/src` 导入 `Masker`）。

```bash
# 依赖：评测对象 pii-gateway 需要 jieba；pii-bench 自身只用标准库
pip install jieba
pip install -e ".[dev]"        # 可选：pytest / ruff

# 在 pii-bench 根目录运行单次评测
PYTHONPATH=../pii-gateway/src python evaluate.py --rules all
PYTHONPATH=../pii-gateway/src python evaluate.py --rules regex --show-errors 5
PYTHONPATH=../pii-gateway/src python evaluate.py --rules phone_cn,email --output results/custom.json

# 一键跑 regex 与 all，保存 results/*.json 并打印对比表（脚本会自行设置 PYTHONPATH）
./run_benchmark.sh
# Windows Git Bash 下若没有 python 命令，可显式指定解释器：
PYTHON=/path/to/python.exe ./run_benchmark.sh

# 测试与代码检查
PYTHONPATH=../pii-gateway/src python -m pytest -q
python -m ruff check .

# 重新生成数据集（固定 seed，输出逐字节一致）
python data/generate_dataset.py
```

`evaluate.py` 参数：

| 参数 | 说明 | 默认 |
| --- | --- | --- |
| `--dataset PATH` | 评测集 JSONL 路径 | `data/dataset.jsonl` |
| `--rules SPEC` | `regex`（5 个正则规则）/ `all`（全部 8 个）/ 逗号分隔的规则名 | `all` |
| `--output PATH` | 把完整结果（汇总、分类型、全部漏检/误报样例）写入 JSON | 不写 |
| `--show-errors N` | 在终端打印前 N 条漏检和误报样例 | `0` |

也可以 `PYTHONPATH=src:../pii-gateway/src python -m pii_bench --rules all`。未设置 `PYTHONPATH` 时，依赖真实 `Masker` 的集成测试会自动跳过，其余测试仍可运行。

## 当前结果

**运行环境与版本**

- 运行日期：2026-12-23（结果 JSON 中 `generated_at` 为 `2026-12-23T12:04Z` 左右）
- 评测对象：`pii-gateway` 本地 `main` 分支工作区（2026-12-22 20:49 +08:00 的快照，commit `bc36341`），`src/pii_gateway/masker.py` sha256 `7add804b5ffa00e4149854ad358d399f1d7ee68a9892021968251668fd96ca92`
- 数据集：v1，162 条（负样本 53 条，gold 实体 220 个），sha256 `0ae70a9c20a085030495e8161374c975c84d409d5afac1d5309e2f9ca32fa952`
- Python 3.13.14，jieba 0.42.1

> pii-gateway 仍在开发中，`masker.py` 可能继续变化；下表只对应上面的文件哈希。重跑 `./run_benchmark.sh` 可得到当前代码的结果。

### 配置对比（整体 micro）

| Config | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| regex（5 个正则） | 113 | 0 | 107 | 1.0000 | 0.5136 | 0.6787 |
| all（正则 + jieba NER） | 215 | 4 | 5 | 0.9817 | 0.9773 | 0.9795 |

`regex` 的 107 个 FN 全部是 3 类 NER 实体（person_name 58 + organization 17 + location 32），5 个正则规则召回均为 100% 且没有误报。开启 NER 后多找回 102 个实体（NER 类 TP 56 + 14 + 32），同时 FP 从 0 增加到 4（新增 4 个 NER 误打码）。

### regex 配置明细

整体：Gold 220 / TP 113 / FP 0 / FN 107 / Precision 1.0000 / Recall 0.5136 / F1 0.6787

| Type | Gold | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| phone_cn | 45 | 45 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| email | 24 | 24 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| id_card_cn | 16 | 16 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| bank_card | 15 | 15 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| license_plate | 13 | 13 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| person_name | 58 | 0 | 0 | 58 | — | 0.0000 | — |
| organization | 17 | 0 | 0 | 17 | — | 0.0000 | — |
| location | 32 | 0 | 0 | 32 | — | 0.0000 | — |

over_masked：0。

### all 配置明细

整体：Gold 220 / TP 215 / FP 4 / FN 5 / Precision 0.9817 / Recall 0.9773 / F1 0.9795

| Type | Gold | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| phone_cn | 45 | 45 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| email | 24 | 24 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| id_card_cn | 16 | 16 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| bank_card | 15 | 15 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| license_plate | 13 | 13 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| person_name | 58 | 56 | 3 | 2 | 0.9492 | 0.9655 | 0.9573 |
| organization | 17 | 14 | 0 | 3 | 1.0000 | 0.8235 | 0.9032 |
| location | 32 | 32 | 1 | 0 | 0.9697 | 1.0000 | 0.9846 |

over_masked：4（person_name=3，location=1），分布在 4 条不同样本中（s066、s074、s098、s150）。

完整明细（含全部漏检/误报样例与原文/脱敏文本）见 `results/regex.json` 与 `results/all.json`。

## 错误样例分析

### 1. 正则规则（本轮已修复）

上一轮评测发现的正则缺陷已在 commit `bc36341` 修复，`regex` 与 `all` 配置下均生效：

- **邮箱紧贴中文**：邮箱正则不再用 `\b`，改为前后 lookaround `(?<![A-Za-z0-9._%+-])...(?![A-Za-z0-9-])`。s027（`发送至chenchen@qq.com，`）、s128（`发到liuyang.work@qq.com谢谢`）、s149（`邮箱zhaopin96@163.com更新`）现在都被完整脱敏；s122（`发送至lina.dev87@example.com。`）现在整体替换为 `...发送至[EMAIL_1]。`，不再残留 `lina` 明文。
- **型号中的手机号误报**：手机号正则边界从 `(?<!\d)`/`(?!\d)` 改为 `(?<![0-9A-Za-z])`/`(?![0-9A-Za-z])`。s025 `产品型号 A13812345678B，已停产。` 不再被误打码。

因此当前 `regex` 配置里正则规则本身没有漏检（107 个 FN 全部是 NER 类型）也没有误报，5 类正则实体的 Precision / Recall 均为 1.0000。

**表现好的部分**

- 5 条错校验位身份证、5 条 Luhn 错误银行卡、5 条非法车牌、8 条非手机号数字串（订单号、物流单号、10/12/13 位数字等）以及型号 `A13812345678B` **全部没有误报**；身份证校验位和 Luhn 校验有效挡住了格式合法但校验失败的假证件。
- 手机号、邮箱、身份证、银行卡、车牌在正样本上召回均为 100%。

### 2. NER 规则（all 配置新增）

**漏检 5 个实体（全部为 NER 类型）**

| 样本 | gold | 原文片段 | jieba 切词 | 原因 |
| --- | --- | --- | --- | --- |
| s155 | organization `工商银行` | 工资卡是工商银行发的 | `工商银行/j` | 词性不是 `nt`（而完整名"中国工商银行"会被标 `nt`，数据集中该写法已正确脱敏） |
| s036 | organization `平安银行` | 他在平安银行办理了贷款 | `平安/a + 银行/n` | 被切开，两段都不是 `nt` |
| s082 | organization `字节跳动` | 我投了字节跳动的简历 | `字节/n + 跳动/vn` | 同上 |
| s060 | person_name `张三` | 和车主张三的联系电话 | `车/n + 主张/n + 三/m` | 上下文把"张三"切没了（"主张"成词） |
| s099 | person_name `胡歌` | 都是胡歌名下的 | `胡/nr + 歌名/n + 下/f` | 被切成单字 `胡`，`len(word) < 2` 被跳过 |

**误报 4 个占位符，全部来自 NER**

| 规则 | 被误打码的原值（次数） | 样本与典型原文片段 | 说明 |
| --- | --- | --- | --- |
| person_name | 张卡（2） | s066 "这张卡的卡号是..."、s098 "退款请打到这张卡：..." | 上下文把"这张卡"切出 `nr` 词"张卡" |
| person_name | 和雷军（1） | s074 "林晓东（...）和雷军（...）" | 跨括号把"和雷军"整体标成 `nr`；gold `雷军` 仍记 TP，但整体多打码了"和" |
| location | 新仓（1） | s150 "临时租用新仓" | 被标成 `ns`；同句 gold `辽宁省` 正常脱敏 |

本轮把 `NER_STOPWORDS` 从 2 个（`银行卡`、`支付宝`）扩到 10 个，基于评测结果新增了 8 个通用词：`谢谢`、`长度`、`城市`、`满意度`、`籍贯`、`盖章`、`财务部`、`今天下午`。这 8 个词消除了上一轮 11 个误报占位符（`谢谢`×4、`今天下午`、`盖章`、`籍贯`、`长度`、`满意度`、`城市`、`财务部`），使 NER 误报从 15 降到 4。

需要如实说明：**这是评测驱动的第一轮修复，不是通用解法**。剩余 4 个误报里，"张卡"来自上下文切分歧义、"和雷军"来自跨词合并，都不是单独一个停用词能覆盖的；因此本轮之后不再逐个往停用词表里补词，剩余误报交给白名单、NER 边界规则或更可靠的 NER 模型处理。

**负样本上的表现**

53 条负样本中 **53 条全部未被误打码**（0 FP）。上一轮的 5 个负样本误报已全部消除：s008"长度"、s011"财务部"、s018"满意度"由新增停用词消除，s148"谢谢"由新增停用词消除，s025 由手机号边界修复消除。

**小结**：在这份数据上，正则规则已无漏检和误报；jieba NER 的漏检主要来自未登录机构名和上下文切分歧义，剩余误报来自上下文切分和跨词合并。停用词表能低成本消除高频通用词误报，但无法覆盖所有上下文相关误报。

## 已知局限

- **合成数据，不代表真实分布**：162 条样本由模板 + 固定值池生成，句式、长度、领域覆盖有限；数字类实体全部满足校验规则，真实业务中错填、变形、全角字符、分隔符等情况更多。
- **NER 词表偏乐观**：人名/机构/地名池刻意选择了 jieba 0.42.1 能稳定识别的常见词（只有 4 条难例使用 jieba 不识别的常见机构/地名），因此 `all` 配置的 NER 召回对开放域文本偏乐观；换 jieba 版本、词典或停用词表，结果都会变化。
- **样本量小**：220 个实体下，1 个 FP 约影响整体 precision 0.4 个百分点；license_plate 仅 13 个实体，分类型指标的波动更大，不宜据此做细粒度显著性结论。
- **value 级口径的盲区**：如"指标口径"所述，gold 只标 value 不标 span，无法识别部分打码（旧版 masker 的 s122 `lina` 明文残留曾被判 TP，现规则已修复，但口径盲区仍在）、不校验占位符类型是否与 gold 一致（s100 石家庄被标 `[PERSON_1]` 仍记 location TP），合并打码会同时产生 TP 和 FP（s074）。
- **结果绑定评测对象快照**：pii-bench 不 pin pii-gateway 版本，只通过 `PYTHONPATH` 导入；结果只对 README 中记录的 `masker.py` sha256 负责，pii-gateway 更新后需要重跑 `./run_benchmark.sh`。
- **单次确定性运行**：Masker 无随机性，因此没有重复采样或置信区间；数据集生成是确定性的。
- **未覆盖的范围**：英文/中英混合 PII、详细地址（省市区街道门牌）、护照/港澳通行证、座机、IP、多轮会话中的占位符复用与还原、流式输出、自定义正则与白名单、性能指标。

## 项目结构

```text
pii-bench/
├── data/
│   ├── dataset.jsonl          # 162 条合成评测集（v1）
│   └── generate_dataset.py    # 固定 seed 生成脚本，逐字节可复现
├── results/
│   ├── regex.json             # regex 配置完整结果
│   └── all.json               # all 配置完整结果
├── src/pii_bench/
│   ├── __init__.py
│   ├── __main__.py            # python -m pii_bench
│   ├── cli.py                 # 命令行入口、markdown 表格与 JSON 输出
│   ├── dataset.py             # 数据集加载、格式校验（含校验位/Luhn）
│   └── evaluate.py            # TP/FP/FN 计算、指标汇总、规则解析
├── tests/
│   ├── test_dataset.py        # 数据集校验、可复现性、真实 Masker 集成
│   └── test_evaluate.py       # 指标逻辑、边界口径、规则解析、CLI
├── evaluate.py                # 根目录 CLI 入口
├── run_benchmark.sh           # 一键跑 regex + all 并打印对比表
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

[MIT](LICENSE) © 2026 Jiale Dou
