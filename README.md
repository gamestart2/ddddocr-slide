# ddddocr-slide

一个基于 [ddddocr](https://github.com/sml2h3/ddddocr) 的通用验证码识别 HTTP 服务，提供滑块、文字、点选、算式等识别接口。镜像已发布到 GHCR，支持 amd64 / arm64，开箱即用。

## 一键拉取并运行（推荐）

镜像地址：

```
ghcr.io/gamestart2/ddddocr-slide:latest
```

直接运行（映射端口 7778）：

```bash
docker pull ghcr.io/gamestart2/ddddocr-slide:latest
docker run -d -p 7778:7778 --restart=always --name ddddocr-slide ghcr.io/gamestart2/ddddocr-slide:latest
```

或用 `docker-compose.yml`：

```bash
docker compose up -d
```

启动后浏览器打开 `http://<服务器IP>:7778/`，看到 `API运行成功！` 即表示服务正常。容器带健康检查，约 90 秒后转为 healthy。

> 若目标机器无法访问 ghcr.io，可在任意能联网的机器上 `docker pull` 后 `docker save` 导出，再 `docker load` 到目标机器。

## 接口

所有业务接口均为 `POST`，请求体为 JSON。图片字段 `image` / `backImage` / `slidingImage` 支持 **http(s) URL**、**base64 字符串** 两种形式。

| 接口 | 功能 | 请求字段 | 返回 |
| --- | --- | --- | --- |
| `/capcode` | 滑块缺口识别（混合策略） | `backImage`（背景图）、`slidingImage`（滑块图） | `{"result": 缺口x坐标}`，失败为 `-1` |
| `/slide` | 滑块缺口识别（同上，别名） | 同上 | `{"target_x": x}` |
| `/slideComparison` | 滑块对比（纯 ddddocr） | 同上 | `{"result": x}` |
| `/classification` | 文字 OCR | `image`；可选 `ranges=1`（仅大小写字母和数字） | `{"status": true, "data": {"result": "识别文本"}}` |
| `/calculate` | 算式识别并计算 | `image`，或直接传 `expression` | `{"status": true, "result": 值, "expression": 算式, "confidence": 置信度}` |
| `/detection` | 目标检测（返回所有文字/图标坐标） | `image` | `{"result": [[x1,y1,x2,y2], ...]}` |
| `/crop` | 图片按 y 坐标切成上下两半 | `image`、`y_coordinate` | `{"slidingImage": base64, "backImage": base64}` |
| `/select` | 点选识别（检测+逐框 OCR） | `image` | `{"result": [{"文字": [x1,y1,x2,y2]}, ...]}` |

`get_image_bytes` 统一处理 URL 与 base64；`/capcode`、`/slide`、`/slideComparison` 同时兼容 `slide_image` / `bg_image` 两种字段名。

## 来源与致谢

- **核心识别引擎参照** [sml2h3/ddddocr](https://github.com/sml2h3/ddddocr)：官方项目介绍原文——「DdddOcr 是一个通用验证码离线本地识别SDK，由 sml2h3 与 kerlomz 共同开发完成……可以识别各种类型的验证码，包括常见的数字字母组合验证码、中文验证码、滑块验证码、各种特殊字符验证码。项目设计理念是『最简依赖』」。其技术栈为「基于 dddd_trainer 训练所得，训练底层框架为 PyTorch，推理底层依赖于 onnxruntime」。本服务的文字识别、目标检测、滑块匹配能力均由该项目提供，采用 **MIT 许可证**，在此按其许可证要求保留署名（sml2h3、kerlomz）与 LICENSE 原文，详见 [LICENSE](LICENSE)。
- **接口设计参照** [xzxxn777/ddddocr](https://github.com/xzxxn777/ddddocr)：`/capcode`、`/classification`、`/detection`、`/calculate`、`/slideComparison`、`/crop`、`/select` 这套接口路径与入参约定沿用了该项目（原版端口 7777）。

## 相对参照版本做的修改与增强

本仓库不是原样复制，主要改动如下（均在 `app.py`）：

- **端口改为 7778**，并加入 `HEALTHCHECK` 健康检查。
- **滑块识别改为 OpenCV + ddddocr 混合策略**：先用带 mask 的 `matchTemplate`（TM_CCORR_NORMED / TM_CCOEFF_NORMED）与 Canny 边缘匹配求出多个候选 x，再用 ddddocr `slide_match` 兜底，最后取候选的**中位数**；并加入 `MIN_X=30` 过滤贴边误匹配。相比原版单一算法，对噪声/纹理背景更稳。
- **算式识别加固**：`safe_eval` 使用 AST 白名单求值，**不用 `eval`**，杜绝任意代码执行；`extract_expression` 对 ddddocr 常见字母/数字混淆做容错映射（z→2、s→5、o→0、d→减号 等）；`d/D` 采用双候选（既可能是 0 也可能是被读错的减号）；纯数字算式判为低置信并拒绝，返回 `confidence` 与 `expression_candidates` 供调用方判断。
- **限定字符集引擎**：额外维护一个 `set_ranges('0-9A-Z')` 的 OCR 实例，`/classification` 传 `ranges=1` 时启用，消除「幽/照/记/六」这类汉字噪声。
- **版本自检**：启动时打印 ddddocr 版本并与期望值 `1.6.1` 比对，版本漂移时显式告警，避免模型变化导致识别突然失效。
- **依赖版本锁定**：`requirements.txt` 固定为盒子（Python 3.10 / aarch64）实测可用组合，避免上游无版本锁导致的行为漂移。
- **多架构镜像自动发布**：`.github/workflows/docker-publish.yml` 在 push 到 main 时用 Buildx 构建 `linux/amd64` + `linux/arm64` 镜像并推送到 GHCR，自动打 `latest` / `sha-*` 标签。

## 依赖版本

与盒子 2026-12-13 实测一致：

- ddddocr 1.6.1
- flask 3.1.3
- pillow 12.3.0
- onnxruntime 1.23.2
- numpy 2.2.6
- opencv-python-headless 5.0.0.93（无对应 wheel 的平台可放宽为 `>=5`）

## 自行构建

```bash
docker build -t ddddocr-slide:local .
docker run -d -p 7778:7778 --name ddddocr-slide ddddocr-slide:local
```

git push 到 `main` 会触发 GitHub Actions 自动构建并发布镜像到 GHCR（需仓库开启 Packages 写权限）。
