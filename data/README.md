# 数据目录

`training.f32` 不提交到 Git。通过环境变量指定源文件并导入校验：

```bash
DENOISE_SOURCE_DATA=path/to/training.f32 make import-data
```

每一帧固定包含 65 个连续的 little-endian `float32`：42 维输入特征、22 维目标频带增益和 1 维 VAD 标签。
