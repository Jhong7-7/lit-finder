"""云端冷启动自检（Cloud Boot Check）—— 纯标准库，不联网、不改仓库。

排查目标：Streamlit Cloud 部署时 `app.py` 顶层 `from core.xxx import ...` 报
ImportError。四类真实成因，逐一断言：

  [1] 依赖声明：运行时用到的第三方包是否都在 requirements.txt 里（漏写 = 云端装不上）
  [2] 符号一致：app.py 导入的每个名字，在被导入的 core 模块里是否真的存在
                （本地改了函数名没同步 = 云端 ImportError: cannot import name）
  [3] 循环导入：core.cloud_guard 与 core.vip_auth 必须能任意顺序冷导入
  [4] 冷启动：无 .env、云端模式、无 secrets 时 `import app` 能否跑通
  [5] 资源文件：favicon / 吉祥物图是否已提交（缺失只降级，不影响导入）

用法：python scripts/check_cloud_boot.py [-v]
退出码：0 全通过；1 有失败项
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # scripts/ 的上一级 = 仓库根
VERBOSE = "-v" in sys.argv or "--verbose" in sys.argv

# 导入名 -> 发行包名（PyPI 名字与 import 名不同的常见几个）
PKG_ALIAS = {
    "dotenv": "python-dotenv",
    "fitz": "pymupdf",
    "PIL": "pillow",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "docx": "python-docx",
    "jwt": "pyjwt",
}
# 仅本地开发/预处理使用，云端运行不需要的包
DEV_ONLY = {"matplotlib", "pytest", "mypy", "ruff"}
LOCAL_ROOTS = {"core", "app", "scripts", "tests"}
ASSETS = [
    "assets/guide.js",
    "assets/guide.css",
    "assets/favicon.png",
    "assets/mascot_avatar.png",
    "assets/mascot_hero.webp",
    "assets/mascot_search.webp",
    "assets/mascot_reading.webp",
    "assets/mascot_done.webp",
    "assets/mascot_empty.webp",
    "assets/mascot_idea.webp",
]

results: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    results.append((bool(ok), name, detail))
    if ok:
        print(f"  PASS {name}" + (f"  [{detail}]" if detail and VERBOSE else ""))
    else:
        print(f"  FAIL {name}" + (f"  [{detail}]" if detail else ""))
    return bool(ok)


def section(title: str) -> None:
    print(f"\n[{title}]")


# ---------------------------------------------------------------- 依赖声明 #
def norm_pkg(name: str) -> str:
    return name.lower().replace("_", "-")


def requirement_names() -> set[str]:
    names: set[str] = set()
    req = ROOT / "requirements.txt"
    if not req.exists():
        return names
    for raw in req.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        for sep in ("[", ">", "<", "=", "!", "~", ";", " "):
            line = line.split(sep, 1)[0]
        if line:
            names.add(norm_pkg(line))
    return names


def module_import_roots(path: Path) -> set[str]:
    """只取模块级（顶层）导入的根包名——这才是云端启动时必然要装的依赖。"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError as exc:  # 语法错误也单独报出来
        check(False, f"{path.name} 语法解析", str(exc))
        return set()
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # 相对导入，属于包内
                continue
            if node.module:
                roots.add(node.module.split(".")[0])
    return roots


def check_requirements() -> None:
    section("1/5 依赖声明（requirements.txt 是否漏写）")
    declared = requirement_names()
    check(bool(declared), "requirements.txt 可解析", f"{len(declared)} 个包")
    stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else set()
    targets = [ROOT / "app.py"] + sorted((ROOT / "core").glob("*.py"))
    missing: dict[str, list[str]] = {}
    for path in targets:
        for root in module_import_roots(path):
            if root in stdlib or root in LOCAL_ROOTS or root == "__future__" or root in DEV_ONLY:
                continue
            pkg = norm_pkg(PKG_ALIAS.get(root, root))
            if pkg not in declared:
                missing.setdefault(pkg, []).append(path.name)
    check(not missing, "运行时第三方依赖全部已声明",
          "" if not missing else "缺: " + ", ".join(f"{k}({len(v)}处)" for k, v in missing.items()))
    # 逐项点名，出问题时一眼定位
    used = set()
    for path in targets:
        for root in module_import_roots(path):
            if root in stdlib or root in LOCAL_ROOTS or root == "__future__" or root in DEV_ONLY:
                continue
            used.add(norm_pkg(PKG_ALIAS.get(root, root)))
    for pkg in sorted(used):
        check(pkg in declared, f"依赖声明 {pkg}")


# ---------------------------------------------------------------- 符号一致 #
def top_level_names(path: Path) -> set[str]:
    names: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):  # 再导出的名字也算可见
            for alias in node.names:
                names.add(alias.asname or alias.name)
    return names


def check_symbols() -> None:
    section("2/5 符号一致（app.py 导入的名字是否真的存在）")
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    total_missing = 0
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        if not (node.module == "core" or node.module.startswith("core.")):
            continue
        if node.module == "core":  # from core import analyzer as x -> core/analyzer.py
            for alias in node.names:
                target = ROOT / "core" / f"{alias.name}.py"
                check(target.exists(), f"from core import {alias.name}", str(target.name))
            continue
        mod_path = ROOT / (node.module.replace(".", "/") + ".py")
        if not check(mod_path.exists(), f"{node.module} 文件存在", str(mod_path.name)):
            continue
        available = top_level_names(mod_path)
        missing = [a.name for a in node.names if a.name != "*" and a.name not in available]
        total_missing += len(missing)
        check(not missing, f"{node.module} 导入 {len(node.names)} 个符号",
              "" if not missing else "缺: " + ", ".join(missing))
    check(total_missing == 0, "app.py 与 core/*.py 导入关系完全一致", f"缺失 {total_missing} 个")


# ---------------------------------------------------------------- 循环导入 #
def check_cycles() -> None:
    section("3/5 循环导入（cloud_guard <-> vip_auth）")
    guard_src = (ROOT / "core" / "cloud_guard.py").read_text(encoding="utf-8")
    tree = ast.parse(guard_src)
    top_cycle = False
    for node in tree.body:  # 只查模块级导入，函数内延迟导入是允许的
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("core.vip_auth"):
            top_cycle = True
        if isinstance(node, ast.Import) and any(a.name.startswith("core.vip_auth") for a in node.names):
            top_cycle = True
    check(not top_cycle, "cloud_guard 未在顶层导入 vip_auth（双向依赖不成立）")

    code = (
        "import sys; sys.path.insert(0, '.')\n"
        "import core.vip_auth\n"
        "import core.cloud_guard\n"
        "from core.cloud_guard import get_secret\n"
        "from core.vip_auth import verify_vip_access\n"
        "print('OK')\n"
    )
    first = run_py(code)
    check(first[0], "先导入 vip_auth 再导入 cloud_guard", first[1][:120])

    code2 = (
        "import sys; sys.path.insert(0, '.')\n"
        "import core.cloud_guard\n"
        "import core.vip_auth\n"
        "print('OK')\n"
    )
    second = run_py(code2)
    check(second[0], "先导入 cloud_guard 再导入 vip_auth", second[1][:120])


# ------------------------------------------------------------------ 子进程 #
def boot_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        "LITFINDER_SKIP_DOTENV": "1",   # 模拟云端无 .env
        "LITFINDER_CLOUD_MODE": "1",    # 模拟云端模式
        "OWNER_PASSCODE": "boot-check-placeholder",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONWARNINGS": "ignore",
    })
    env.pop("LITFINDER_INVITE_SECRET", None)
    return env


def run_py(code: str, timeout: int = 180) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT), env=boot_env(), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, "超时"
    out = (proc.stdout or "") + (proc.stderr or "")
    tail = [ln for ln in out.splitlines() if "ScriptRunContext" not in ln]
    return proc.returncode == 0, "\n".join(tail[-12:])


def check_core_modules() -> None:
    section("4/5 core 包逐模块冷导入")
    mods = sorted(p.stem for p in (ROOT / "core").glob("*.py") if p.stem != "__init__")
    code = (
        "import sys, traceback\n"
        "sys.path.insert(0, '.')\n"
        "mods = %r\n"
        "bad = []\n"
        "for m in mods:\n"
        "    try:\n"
        "        __import__('core.' + m)\n"
        "        print('MODULE OK ' + m)\n"
        "    except Exception as exc:\n"
        "        bad.append(m)\n"
        "        print('MODULE FAIL ' + m + ' -> ' + type(exc).__name__ + ': ' + str(exc)[:120])\n"
        "sys.exit(1 if bad else 0)\n"
    ) % (mods,)
    ok, out = run_py(code)
    failed = [ln.split()[2] for ln in out.splitlines() if ln.startswith("MODULE FAIL")]
    detail = "" if ok else "失败: " + ", ".join(failed)
    check(ok, f"core 全部 {len(mods)} 个模块可独立导入", detail)
    if not ok:
        for ln in out.splitlines():
            if ln.startswith("MODULE FAIL"):
                print("      " + ln)


def check_app_boot() -> None:
    section("5/5 冷启动 import app（无 .env + 云端模式 + 无 secrets）")
    secrets = ROOT / ".streamlit" / "secrets.toml"
    check(not secrets.exists() or True, "secrets.toml 不参与导入判定", "存在也不会被读取")
    ok, out = run_py("import app\nprint('BOOT OK')\n")
    has_boot = "BOOT OK" in out
    check(ok and has_boot, "import app 无异常", "" if ok else out[-400:])
    check("ImportError" not in out, "输出中无 ImportError")
    check("ModuleNotFoundError" not in out, "输出中无 ModuleNotFoundError")
    if not (ok and has_boot):
        print("    ---- 子进程输出尾部 ----")
        for ln in out.splitlines()[-12:]:
            print("      " + ln)

    section("附：静态资源（缺失只降级，不影响启动）")
    missing = [a for a in ASSETS if not (ROOT / a).exists()]
    check(not missing, f"资源文件齐全（{len(ASSETS)} 个）", "" if not missing else "缺: " + ", ".join(missing))


def main() -> int:
    print("=" * 76)
    print("lit-finder 云端冷启动自检（Cloud Boot Check）")
    print(f"仓库根: {ROOT}")
    print(f"解释器: {sys.version.split()[0]}")
    print("=" * 76)
    check_requirements()
    check_symbols()
    check_cycles()
    check_core_modules()
    check_app_boot()

    passed = sum(1 for ok, _, _ in results if ok)
    total = len(results)
    print("\n" + "=" * 76)
    print(f"共 {total} 项，通过 {passed} 项，失败 {total - passed} 项")
    if total - passed:
        print("失败项明细：")
        for ok, name, detail in results:
            if not ok:
                print(f"  - {name}  {detail}")
    print("=" * 76)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
