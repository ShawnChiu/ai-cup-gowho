"""B171 S0(2)：不改原模組，用執行期攔截來記錄／改寫 eval165（與其依賴模組）讀的檔案路徑。

    python runs/b171/pathmap.py trace <輸出.tsv> <腳本.py> [腳本參數...]
        原路徑照跑，把讀到的每個檔（路徑、模式、呼叫者）記下來。用來列出要對照的模型相關檔。
    python runs/b171/pathmap.py map <map.json> <腳本.py> [腳本參數...]
        依 map.json 的 {"prefix": {原前綴: 新前綴}, "allow": [不改寫的前綴...], "keep": [不改寫的完整路徑，比 prefix 優先]} 改寫路徑。
        專案 runs/ 底下的檔，沒被任何前綴改寫、也不在 allow 裡，一律報錯（避免無 OGS 版偷讀到有 OGS 的中間產物）。
        寫入的檔（mode 含 w/a/x）不檢查。

攔截：builtins.open／io.open（np.load、torch.load、pandas、Path.open 都走這裡）、pd.read_parquet、
pyarrow.parquet.read_table、os.path.exists／isfile／isdir、os.listdir、glob.glob。
"""
import builtins
import glob as _glob
import io
import json
import os
import runpy
import sys

ROOT = "d:/project/ai-cup-gowho/"
SKIP_EXT = (".py", ".pyc", ".pyd", ".dll", ".so", ".pth", ".typed")


def norm(p):
    return os.path.abspath(os.fspath(p)).replace("\\", "/")


class Hook:
    def __init__(self, mode, arg):
        self.mode = mode
        self.rows = {}
        self.out = arg if mode == "trace" else None
        if mode == "map":
            with builtins.open(arg, encoding="utf-8") as f:
                m = json.load(f)
            self.prefix = sorted(((norm(k), norm(v)) for k, v in m["prefix"].items()), key=lambda kv: -len(kv[0]))
            self.allow = [norm(a) for a in m.get("allow", [])]
            # keep：完整檔案路徑，比 prefix 優先、不改寫（例如只做結構檢查、不進分數的 pub2 檔）
            self.keep = {norm(a).lower() for a in m.get("keep", [])}

    def caller(self):
        fr = sys._getframe(2)  # 不用 inspect.stack：它會讀原始檔，又走回 open
        for _ in range(15):
            if fr is None:
                break
            fn = fr.f_code.co_filename.replace("\\", "/")
            if not ("site-packages" in fn or "/Lib/" in fn or fn.endswith("pathmap.py") or fn.startswith("<")):
                return f"{os.path.basename(fn)}:{fr.f_lineno}"
            fr = fr.f_back
        return "?"

    def __call__(self, p, kind):
        try:
            s = norm(p)
        except TypeError:
            return p
        low = s.lower()
        if low.endswith(SKIP_EXT) or "site-packages" in low or "/miniforge3/" in low:
            return p
        if self.mode == "trace":
            key = (s, kind)
            if key not in self.rows:
                self.rows[key] = self.caller()
            return p
        if low in self.keep:
            return p
        for a, b in self.prefix:
            if low.startswith(a.lower()):
                return b + s[len(a):]
        write = kind.startswith("open:") and any(c in kind for c in "wax+")
        if write or not low.startswith(ROOT + "runs/") or any(low.startswith(a.lower()) for a in self.allow):
            return p
        raise RuntimeError(f"pathmap：{s} 不在對照表也不在 allow（{kind}，{self.caller()}）")

    def dump(self):
        if self.mode != "trace":
            return
        with builtins.open(self.out, "w", encoding="utf-8") as f:
            for (s, kind), c in sorted(self.rows.items()):
                f.write(f"{s}\t{kind}\t{c}\n")
        print(f"pathmap：記錄 {len(self.rows)} 筆 → {self.out}", file=sys.stderr)


def install(h):
    _open = builtins.open

    def open_(file, mode="r", *a, **k):
        if isinstance(file, int):
            return _open(file, mode, *a, **k)
        return _open(h(file, f"open:{mode}"), mode, *a, **k)

    builtins.open = open_
    io.open = open_

    def wrap(mod, name, kind):
        f = getattr(mod, name)

        def g(p, *a, **k):
            return f(h(p, kind) if isinstance(p, (str, os.PathLike)) else p, *a, **k)

        setattr(mod, name, g)

    for name in ("exists", "isfile", "isdir"):
        wrap(os.path, name, name)
    wrap(os, "listdir", "listdir")
    wrap(_glob, "glob", "glob")
    import pandas as pd

    wrap(pd, "read_parquet", "parquet")
    try:
        import pyarrow.parquet as pq

        wrap(pq, "read_table", "parquet")
    except ImportError:
        pass


def main():
    mode, arg, script, *rest = sys.argv[1:]
    assert mode in ("trace", "map"), mode
    h = Hook(mode, arg)
    install(h)
    sys.argv = [script, *rest]
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        h.dump()


if __name__ == "__main__":
    main()
