# 贡献指南

## 开发环境

```bash
git clone git@github.com:w0odst0ck/Rag-Toolkit.git
cd Rag-Toolkit
uv sync --all-extras      # dev 组 + 全部可选依赖
```

自建 model server（可选）：`uv sync --all-extras --group model-server`。

## 提交前检查

```bash
ruff check .              # lint 必须干净
pytest                    # 全部测试必须通过
uv build                  # 能正常出包
```

Milvus Lite 相关测试在无 wheel 平台（Windows）会自动 SKIP。

## 分支与提交

- 主分支 `master`，直接小步提交；大改动开分支
- 提交信息一句话说清动作（feat/fix/chore/docs）
- 版本号变更同步更新 `CHANGELOG.md`（Keep a Changelog 格式）与 `pyproject.toml`

## 发布流程（维护者）

```bash
# 1. 更新 CHANGELOG.md 的 [Unreleased] → 版本号
# 2. 更新 pyproject.toml 的 version
uv lock && uv build
uv publish dist/*          # token 在 ~/.config/pypi/token
```
