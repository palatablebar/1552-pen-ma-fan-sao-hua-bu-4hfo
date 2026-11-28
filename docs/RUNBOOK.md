# RE-READ CANVAS运行手册

更换班次或复算派单时使用。先确认 `/health` 返回 `ok`，再检查以下入口和凭证中的 `run_id`。

| 文档或路由 | 用途 |
|---|---|
| `sample_data/coder_lot_print_sample.json` | 同时提供拟合、校准、回放和当班的样例 |
| `GET /api/datecode/overview` | 默认额度和样例处置 |
| `POST /api/datecode/run` | 用 `capacity` 和 `strategy` 调整派单，也可同时提供 `records` 与 `as_of` |
| `GET /api/datecode/stages/<环节>` | 样例的分环节核对，可传相同额度、策略 |
| `POST /api/datecode/recall` | 撤回历史实绩并复算已签班次，返回每张签单是否可执行及依据 |

撤回接口在 `/run` 参数之外增加 `withdraw`（撤回实绩单号，必填）与 `started`（已开工单号）。回放实绩撤回只重算评估；校准实绩撤回保留原预测，关联签单等新校准齐备；训练实绩撤回使缺陷预测与配套校准失效重算，齐备才恢复签发。已开工签单保留原凭证与工位占用，补算失败可重试且不另占工位。

导入 JSON 对象时 `records` 为 1–2500 条单据，`as_of` 为整数工日；默认第 96 日。额度接受 1–60，策略接受 `balanced` 或 `focus`。入站异常保留于第一环节。整批缺少成熟窗口时响应 422 并给出原因。

```sh
docker compose exec -T app python -m datecode.entry evaluate --input sample_data/coder_lot_print_sample.json --capacity 9
```

在网页筛选单号、作业区或原因，点击结果中的单号查看完整字段与处置证据。下载 JSON 可检视结果、对照原始资料摘要和模型特征版本。
