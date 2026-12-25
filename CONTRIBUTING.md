# Guga 开发与发布

主目录保持在 main，GugaPet 独立维护。基于最新 origin/main 创建短期功能分支和独立 worktree。叠加开发时在 PR 中注明依赖与合入顺序。按可独立验证的功能提交，提交前检查暂存差异，不混入无关文件。

## 合入检查

使用 Python 3.12，在干净的环境运行以下命令。constraints-py312.txt 固定了本次 Windows 验证的直接依赖，传递依赖仍由 pip 解析。

```powershell
python -m pip install -r requirements.txt -c constraints-py312.txt
python -m pip check
$env:GUGA_RUN_LIVE_API_TESTS='0'
$env:HF_HUB_OFFLINE='1'
python -B -m unittest discover -s test
```

向 main 提交 PR，检查测试、数据兼容性和回退步骤。只在独立环境显式启用联网测试。模型缓存和真实会话不进入仓库。正式文档放在 docs/architecture、docs/adr、docs/development 或 docs/releases。草稿放在 .local。

本地 Qwen 验证可设置 Guga_CACHE_DIR 后运行 python src/run_local_full_flow.py。该脚本使用单独的临时记忆目录，关闭小模型的 LLM 记忆整理，不等同于完整线上验证。

## 数据与发布

时间记忆使用左闭右开区间。旧版画像和归档的事件来源在读取时转换。升级前备份整个记忆目录并在副本上验证。未验证过的旧身份清单和特殊数据格式须另行迁移。

发布使用经验证的 main 提交和带说明的语义化版本标签，记录依赖、测试、升级与回滚步骤。回滚时先停写并保留升级后的数据副本，用上一版本程序和对应的升级前数据副本恢复，核对升级期间新增记录。不得覆盖唯一数据副本。

合并后核实远端提交和提交可达性。归档本地改动与忽略文件后再清理工作区。禁止强推共享历史。
