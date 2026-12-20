# A2 · 注册证据索引

每个位置以下均是公开的检索键或内容指纹，不是公网下载链接。拥有原工作台权限的人可使用现有 MemoryVLA MCP 查询，连接器会校验注册身份。录像与采样原回执仅保留在原工作台/有权限的证据包。

## 批次及完整权重 SHA-256

| 批次 | Job | Checkpoint SHA-256 |
|---|---|---|
| V0.0 Train012 Eval013 · 20k | `ec168d65ad9f` | `b51351fcfb0f247407dc63be9d8b3c94d20e35924a16d0f3c5b8f4ef6b5fac4a` |
| V0.2 Train001 Eval013 · 20k | `af8d9ad4d78f` | `7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6` |
| V0.4 Train002 Eval011 · 20k | `5493ba11dccf` | `82d2ddc23d8da2e085100fc58dbd6c69b1726f73e6db66cd913da98153c20684` |
| V0.4 Train003 Eval004 · 20k | `eceab59b1ee5` | `b43523b3af6b47c4548f4b410af2587e68c620c796f93b44536e0daf9f4e12e7` |
| V0.4 Train002 Eval001 · 20k | `550de0f385d7` | `82d2ddc23d8da2e085100fc58dbd6c69b1726f73e6db66cd913da98153c20684` |
| V0.2 Train001 历史批次 · 20k | `59a639f4388d` | `7777a58325eeef635a97789f8814c5739b97720eb772d699f9198f066b0558e6` |

## 精确调用

`get_results(view="diagnostics", job_id="<job>", section="task40_flow")`：原生任务事件和有序阶段。
`get_results(view="diagnostics", job_id="<job>", episode_key="<key>", section="failure_timeline")`：已注册的回合事件、失败证据和覆盖。
`get_results(view="diagnostics", job_id="<job>", episode_key="<key>", section="media", field="{\"mode\":\"metadata\"}")`：实际注册录像及独立的播放时间轴。播放秒不能直接换算为控制步。

## 原生回合指纹

| Job | Episode key | 原结果 SHA-256 | 原运动记录 SHA-256 |
|---|---|---|---|
| `550de0f385d7` | `native:env01/json/make_microwave_popcorn_303_1.json` | `868eddb3cdc536d894c55e5f3796170a999a3892d579bb91a6282dcb73e012b3` | `826968af30eae4554d75c340fc3a5971f9b6588c57c1c5f4b21281c5a7c82637` |
| `ec168d65ad9f` | `native:env01/json/make_microwave_popcorn_303_1.json` | `2176018a907ee0c9cef0a93d4d37d59f2ef12d066956cdece2494732571abcc9` | `e565da6ab2245245f6d5beb0a8c9f6c8e4f45cc97cc95955391120ed785963db` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_301_0.json` | `367a85090dec64d46f75d8121d92915d039434ac98aa23c1454cf141f932d4c3` | `43e330433c5e2ae7973af39626e2af335a7f009130120f0a5d6cc96ac5374285` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_303_1.json` | `06897729785ebec05dfa85943650ad6f92a17367316d305d29a403c2acc7bc11` | `33e8a1240648056bf7b983b61c52ae8f470e38739359f01aba20aa9f238baf6a` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_305_2.json` | `880fc5accc5cfae362f47070fee038b41100c6619840aa662d97272f201cf7f7` | `8313ac49297843f9536d750dd60a45f1c1efe7d144e12936c307a7057182fcf9` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_309_4.json` | `8a407684e7960d58b181d76a1e55ad4a4fe173f844837c32c972bfce61d24124` | `451cdb37651b66e75ac1aed93a029a3790405a39ad364b72803567cff3243523` |

## 抽查重放画面（原注册视频）

| Job | Episode key | 显示帧 | 显示秒 | 导出帧 SHA-256 |
|---|---|---:|---:|---|
| `550de0f385d7` | `native:env01/json/make_microwave_popcorn_303_1.json` | 138 | 6.90 | `c2c8cb8b47d54a60fd8beda5312c0f2f16be47a165de04c9c9bdf7172e8cac00` |
| `550de0f385d7` | `native:env01/json/make_microwave_popcorn_303_1.json` | 170 | 8.50 | `d735d9745d49e5c2a5cbc0704b44bbd621c8090b921a32c5699bd73abd31fbe1` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_301_0.json` | 28 | 1.40 | `44c1b2525d4cd866fe6d86f0303a2679aca22e4b78bb7c6f6e1e5f5bb2780b15` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_303_1.json` | 116 | 5.80 | `a824b7b70ece1beff0e38c4c2e1c6fd90eaaedf7092ef7eed23a64098faa0cb3` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_303_1.json` | 117 | 5.85 | `68ff4a088fa82c4ddc030e0ba196bb214257e3d2ca5273069667f4031604c0f7` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_303_1.json` | 122 | 6.10 | `bb9d455106a3a4ccd7c9604aac12db6be70446911e1e9ec99071af0ed072aed2` |
| `eceab59b1ee5` | `native:env01/json/make_microwave_popcorn_309_4.json` | 165 | 8.25 | `1c656cc3d4fa3ceea4d468f872a4db1b42605e9e127654000f30e2737b4f25fc` |

历史 303 的进展记录 SHA-256：`3dbf17153f98a453edac5adfa79e24f69999817a0b7663d382c2ce7d0d7e0d61`。工作台显示曲线只提供降采样点，逐步原始轨迹未导出；编码后的图像 SHA 指向当时的导出帧，不代表视频全文件。第三列为 MP4 播放时钟。
