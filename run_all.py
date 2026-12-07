# -*- coding: utf-8 -*-
"""
按顺序运行因子研究流水线的四个步骤（项目根目录下执行）：
    .venv\\Scripts\\python.exe run_all.py

    第 1 步 src/step1_build_factors.py   因子构造 -> factors/*.parquet（PIN/GPIN/DPIN 中间结果缓存在 cache/）
    第 2 步 src/step2_correlation.py     因子截面相关系数 -> output/factor_correlation.csv
    第 3 步 src/step3_factor_analysis.py IC / RankIC / 五分组回测 / 换手率（t+1 开盘买入、t+2 开盘卖出）-> output/factor_analysis/*.parquet
    第 4 步 src/step4_report.py          汇总统计与 HTML 报告 -> output/factor_report.html

额外参数会原样传给第 1 步，例如：run_all.py --force-pin --workers 32（另有 --force-gpin、--force-dpin、--force-pin-dt、--force-vpin）
依赖：pandas、numpy、scipy、matplotlib、pyarrow。
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["step1_build_factors.py", "step2_correlation.py", "step3_factor_analysis.py", "step4_report.py"]


def main() -> None:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for i, s in enumerate(STEPS, 1):
        extra = sys.argv[1:] if i == 1 else []
        print(f"\n===== 第 {i} 步：{s} =====", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "src" / s), *extra], cwd=ROOT, env=env)
        if r.returncode != 0:
            sys.exit(f"第 {i} 步失败（返回码 {r.returncode}）")
        print(f"===== 第 {i} 步完成，用时 {time.time() - t0:.0f}s =====", flush=True)


if __name__ == "__main__":
    main()
